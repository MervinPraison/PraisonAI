"""Transcript redaction for safe session sharing (Issue #3426).

``praisonai session export`` produces a verbatim transcript. When a developer
wants to share a session — for a bug report, a repro, or an audit trail — a raw
export leaks secrets, absolute file paths, the working directory, and file
contents embedded in tool I/O. This module provides an opt-in, deterministic
redactor invoked only when ``--sanitise`` is passed; the default export is
left byte-for-byte unchanged.

Design (deliberately lightweight — stdlib only, no new dependencies):

* ``redact_transcript(payload, level="standard")`` walks the resolved
  ``{session_id, ..., chat_history, metadata}`` payload and replaces sensitive
  spans with *stable* opaque placeholders (``[redacted:secret:<n>]``,
  ``[redacted:path:<n>]``), so the same underlying value maps to the same
  placeholder within one export — preserving the readability of the flow.
* Order matters: process-registered secrets first (most sensitive), then any
  detected key/token patterns, then absolute paths and the cwd, so a path that
  is part of a secret is not half-masked.
* ``level="standard"`` redacts secrets and absolute paths in every string. This
  includes any ``key: value`` / ``key = value`` pair whose key *contains* a
  secret word (``api_key``, ``secret``, ``token``, ``password``, ``private_key``) or
  ends in ``auth``,
  so shapes like ``AWS_SECRET_ACCESS_KEY=…`` and ``STRIPE_SECRET_KEY=…`` are
  caught, not only keys that end in one. The key may be quoted, as in JSON text.
  In a mapping, text and long numbers under such a key are masked and the key is kept,
  also in a list or mapping below it, and in ``{"name": "password", "value": "x"}``.
  Usage numbers such as ``total_tokens`` stay as they are.
  ``level="strict"`` additionally masks values that look like credentials in a
  broader set of shapes (bearer tokens, PEM private-key blocks) — trading a
  little readability for a stronger guarantee when sharing widely.
"""

from __future__ import annotations

import copy
import json
import os
import re
from bisect import bisect_left
from itertools import accumulate
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

__all__ = ["redact_transcript", "REDACT_LEVELS"]

REDACT_LEVELS: Tuple[str, ...] = ("standard", "strict")

# A name that contains a secret word. It is taken whole from its first character,
# so a long token that is not a name is read once.
_SECRET_KEY = (
    r"(?<![A-Za-z0-9_.\-])(?=[A-Za-z0-9_.\-]*(?:api[_-]?key|secret|token|password|access[_-]?key"
    r"|passwd|passphrase|authorization|(?:private|signing|encryption|account|master|auth)[_-]?key"
    r"|auth(?![A-Za-z0-9_.\-])))"
    r"[A-Za-z0-9_.\-]+"
)

# Token/secret shapes worth masking even when never registered as a resolved
# secret. Kept intentionally small and high-signal to avoid over-redaction.
_SECRET_PATTERNS: Tuple[re.Pattern, ...] = (
    # Stripe live/test keys (sk_live_/sk_test_) and OpenAI-style sk- keys. The
    # underscore form must precede the hyphen form so it is matched whole.
    re.compile(r"sk_(?:live|test)_[A-Za-z0-9]{16,}"),  # Stripe secret keys
    re.compile(r"sk-[A-Za-z0-9_-]{16,}"),           # OpenAI-style keys
    re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}"),    # Slack tokens
    re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"),      # GitHub tokens
    re.compile(r"AKIA[0-9A-Z]{16}"),                # AWS access key id
    re.compile(r"AIza[0-9A-Za-z_-]{30,}"),          # Google API key
    re.compile(r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"),  # JWT
)

# key=value / key: value where the key *contains* a secret word anywhere
# (e.g. AWS_SECRET_ACCESS_KEY, STRIPE_SECRET_KEY), not only ends in one.
_PAIR = re.compile(
    rf"(?i){_SECRET_KEY}\s*[:=]\s*"
    # A quoted value is taken up to its closing quote, spaces included. A quote
    # right after "=" or ":" opens the next value, so it closes nothing.
    r"(?P<value>(?P<q>['\"])(?:\\.|[:=](?!\s*(?P=q))|(?!(?P=q))[^\r\n\\:=]){8,}\\?(?P=q)"
    r"|['\"]?[^\s'\"]{8,})"
)

# The same pairs up to the value, where the name may also be quoted, as in JSON
# text, with escaped quotes too. ``_name_spans`` finds where the value ends.
_QUOTE = r"\\{0,3}['\"]"
_NAME = re.compile(
    rf"(?i)(?:(?P<k>{_QUOTE}){_SECRET_KEY}(?P=k)|{_SECRET_KEY}(?:{_QUOTE})?)\s*[:=]\s*"
)
_FIELD = re.compile(rf"(?i){_SECRET_KEY}\s*\Z")
# Names of usage numbers, as in ``total_tokens`` and ``promptTokenCount``.
_COUNT = re.compile(r"(?i)\A(?!.*(?:key|secret|password)).*(?:tokens|token[_-]?(?:count|usage|limit|budget))", re.DOTALL)
_OPENER = re.compile(_QUOTE)
_WORD = re.compile(r"[^\s'\"]*")
# A line break in a value, not after an open bracket or signs that the value follows,
# and not the first one of a YAML block, as in ``token: |-``.
_LINE_END = re.compile(
    r"(?:(?<=[^\s'\"\\(\[{:=,`])|(?<=[^\s'\"\\(\[{:=,`][{:=,`])|(?<=[^\s'\"\\(\[{:=,`]==))[\r\n]"
)
_BLOCK = re.compile(r"(?:[|>][\d+-]{0,2}|-)[\r\n]|[\s\S]")
# Code that tests for a name, as in ``if key == "token":``, and the statement under it.
_TEST = re.compile(r"(?:\b(?:if|elif|while|case)\b(?:(?!\belse\b)[^\r\n:{])*|[=!]=[ \t]*['\"])\Z")
_STATEMENT = re.compile(
    r"(?:continue|fallthrough|debugger)(?=[\s;}]|\Z)"
    r"|[$\w](?:[\w.$<>?!]|::|->)*"
    r"(?:\(|\[|(?:\+\+|--)(?=[\s;]|\Z)|(?:,[ \t]*[\w.$]+)*(?::?[ \t]+[\w.$]+)?[ \t]+[-+*/%|&^:]?=[ \t])"
)
# A value in double quotes. As in JSON it may hold line breaks.
_LINES_VALUE = re.compile(rf'(?i){_SECRET_KEY}\s*[:=]\s*"(?P<value>(?:\\.|[^"\\])*)"', re.DOTALL)
_PLACEHOLDER = re.compile(rf"({_QUOTE})\[redacted:(?:secret|path):\d+\]\1")
# Each quote with the backslashes before it, or the end of the line.
_QUOTES = {q: re.compile(rf"(?<!\\)(\\*){q}|[\r\n]") for q in "'\""}
# What may follow a closing quote, and what may stand before an opening one.
_SEPARATOR = re.compile(r"[\s,;:)\]}>|&`'\"\\]|\.(?:\s|\Z)|\Z")
_BEFORE_OPENER = re.compile(r"[\s,(\[{<]")
_REST = re.compile(r"[^\r\n]*")
_LAST_LINE = re.compile(r'\\.|"')
# A quote that may open a phrase inside a value, as in ``split(" ")``, and one that
# opens a value or a word after it, as in ``name="x"`` or ``and "x"``.
_INNER = re.compile(r'(?:(?<=[(\[{<,=:+])|(?<=\S[ ]))"')
_NEXT = re.compile(r'(?<=[=:])"|"(?=[\w"/$])')
_MIN_VALUE = 8

# Extra high-signal shapes only masked under ``strict`` — broader by design, so
# kept out of the default path to avoid over-redacting ordinary transcripts.
_STRICT_SECRET_PATTERNS: Tuple[re.Pattern, ...] = (
    # Authorization: Bearer <token> / bare bearer credentials.
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._\-]{8,}"),
    # PEM private-key blocks (any label), masked as a single opaque span.
    re.compile(
        r"-----BEGIN[^-]*PRIVATE KEY-----.*?-----END[^-]*PRIVATE KEY-----",
        re.DOTALL,
    ),
)

# Absolute POSIX (incl. single-segment like /tmp), drive-letter Windows, and
# UNC (\\server\share\...) paths. Matched last, so a path stops where
# a secret starts. Ordered longest-shape-first inside the alternation.
_PATH_PATTERN = re.compile(
    r"\\\\[^\s\"'`]+"                # UNC: \\server\share\...
    r"|[A-Za-z]:[\\/][^\s\"'`]+"      # Windows drive: C:\... or C:/...
    r"|/[A-Za-z0-9._\-]+(?:/[^\s\"'`:]*)*"  # POSIX incl. single segment /tmp
)
# In rendered JSON each backslash is doubled, so ``dir\\file`` reads like a UNC path.
_JSON_PATH_PATTERN = re.compile(_PATH_PATTERN.pattern + r"|\\[^\s\"'`]+")


class _PlaceholderMap:
    """Assigns stable, monotonic placeholders per redaction category.

    The same source value always maps to the same placeholder for the life of
    one redaction pass, so a reader can still follow which value recurs where
    without ever seeing the value itself.
    """

    def __init__(self) -> None:
        self._maps: Dict[str, Dict[str, str]] = {}

    def get(self, category: str, value: str) -> str:
        bucket = self._maps.setdefault(category, {})
        if value not in bucket:
            bucket[value] = f"[redacted:{category}:{len(bucket) + 1}]"
        return bucket[value]


def _collect_registered_secrets() -> List[str]:
    """Return process-registered secret values, longest first (best-effort)."""
    try:
        from praisonaiagents.secrets import _redaction_values, _redaction_lock

        with _redaction_lock:
            values = [v for v in _redaction_values if isinstance(v, str) and v]
    except Exception:
        return []
    return sorted(values, key=len, reverse=True)


def _credential_rules() -> Tuple[Callable, Callable]:
    """``credential_items`` and ``credential_pair`` of the core package, or stand-ins that find nothing."""
    try:
        from praisonaiagents.secrets import credential_items, credential_pair
    except ImportError:  # an older core package
        return lambda text, is_name: [], lambda mapping: (None, "")
    return credential_items, credential_pair


def _is_secret_name(name: Any) -> bool:
    return isinstance(name, str) and _may_hold_name(name) and bool(_FIELD.search(name))


def _may_hold_name(text: str) -> bool:
    """Whether ``_SECRET_KEY`` can match in ``text``; a quick look before the patterns."""
    lower = text.lower()
    return not text.isascii() or any(word in lower for word in ("key", "secret", "token", "pass", "auth"))


def _quoted_end(text: str, start: int, opener: str) -> Optional[Tuple[int, int]]:
    """Return where the value after ``opener`` ends, without and with its closing quote.

    The closing quote is the first one with the same escaping as ``opener``. If that
    one opens the value of a next pair, this value is not closed.
    """
    level = len(opener) - 1  # backslashes before a quote of this value's own text
    escaped = None
    last = start
    for match in _QUOTES[opener[-1]].finditer(text, start):
        if match.group(1) is None:
            break
        slashes = len(match.group(1))
        if slashes < level:  # the text that holds this value ends here
            return match.start(), match.start()
        span = (match.end() - len(opener), match.end())
        after_name = text[last:span[0]].rstrip("\\ \t").endswith(("=", ":"))
        last = match.end()
        if slashes % (2 * level + 2) != level:  # an escaped quote inside the value
            if not after_name:
                escaped = span  # closes the value if no other quote does, as in 'C:\\dir\\'
        elif after_name and (text.startswith(opener, last) or not _SEPARATOR.match(text, last)):
            break
        else:
            return span
    return escaped


def _is_between(text: str, start: int, end: int, after: int, closed: Set[int]) -> bool:
    """Whether ``text[start:end]`` stands between two quoted values, and is not one.

    In ``password='my token=' and 'x'`` the quote before "and" closes a value and the
    quote after it opens one, although "token=" stands before the first.
    """
    return (
        start in closed and _BEFORE_OPENER.match(text, end - 1) is not None
        and not _SEPARATOR.match(text, after)
    )


def _is_code(text: str, name: re.Match) -> bool:
    """Whether the quoted ``name`` ends a line of code and a statement follows on the next."""
    if not re.search(r"['\"]\s*:[ \t]*[\r\n]\s*[ \t]\Z", name.group()):
        return False
    before = text[max(0, name.start() - 200):name.start() + 1]
    return bool(_STATEMENT.match(text, name.end()) and _TEST.search(before))


def _name_spans(text: str) -> Tuple[List[Tuple[int, int, str]], Set[int], bool]:
    """Return the pairs that start at each ``_NAME``, where closing quotes end, and if any name is there.

    Every name is looked at, also inside the value of another pair, so spans may
    overlap. A value ends at the latest at the next quote like its own, so the
    text is read a fixed number of times.
    """
    spans: List[Tuple[int, int, str]] = []
    closed: Set[int] = set()
    pos = word_end = 0
    while match := _NAME.search(text, pos):
        pos = match.end()
        if _PLACEHOLDER.match(text, pos):
            continue
        opener = _OPENER.match(text, pos)
        start = opener.end() if opener else pos
        found = _quoted_end(text, start, opener.group()) if opener else None
        if found:
            if found[0] - start < _MIN_VALUE or _is_between(text, start, *found, closed):
                continue
            if found[1] > found[0]:
                closed.add(found[1])
            spans.append((match.start(), found[1], "secret"))
        elif start >= word_end:  # else it is part of a word that was read before
            word_end = _WORD.match(text, start).end()
            if word_end - start >= _MIN_VALUE and not _is_code(text, match):
                spans.append((match.start(), word_end, "secret"))
    return spans, closed, pos > 0


def _pattern_spans(
    text: str, closed: Set[int], patterns: Sequence[re.Pattern], shown: Optional[str] = None
) -> List[Tuple[int, int, str]]:
    """Return what ``patterns`` match in ``text``, each in what the ones before it left.

    With ``shown`` the patterns read that instead, which is ``text`` as it looks inside
    a JSON string; the spans are still those of ``text``.
    """
    offsets: List[int] = []
    spans: List[Tuple[int, int, str]] = []

    def _at(index: int) -> int:
        if shown is None:
            return index
        if not offsets:
            sizes = {c: len(json.dumps(c)) - 2 for c in set(text)}
            offsets.extend(accumulate(map(sizes.__getitem__, text), initial=0))
        return bisect_left(offsets, index)

    def _note(match: re.Match) -> str:
        start, end = map(_at, match.span())
        if match.re is _PAIR:
            value = _at(match.start("value"))
            if value + 1 in closed and text[value + 1:value + 2] in ("\r", "\n"):
                return match.group()  # the quote ends a value and its line
            if not match.group("q"):  # not closed, so it ends with its line
                line_end = _LINE_END.search(text, _BLOCK.match(text, value).end(), end)
                end = line_end.start() if line_end else end
            elif _PLACEHOLDER.match(text, value) or _is_between(text, value + 1, end - 1, end, closed):
                return match.group()
        category = "path" if match.re in (_PATH_PATTERN, _JSON_PATH_PATTERN) else "secret"
        spans.append((start, end, category))
        return ":" * len(match.group())  # like a placeholder, this ends a path or a token

    rest = text if shown is None else shown
    for pattern in patterns:
        rest = pattern.sub(_note, rest)
    return spans


def _opens_phrase(text: str, quotes: List[int], i: int) -> bool:
    """Whether the quote that ends at ``quotes[i]`` opens a phrase that the next one closes."""
    if i + 1 == len(quotes):
        return False
    start, end = quotes[i] - 1, quotes[i + 1] - 1
    return end == start + 1 or bool(_INNER.match(text, start) and not _NEXT.match(text, end))


def _lines_spans(text: str) -> List[Tuple[int, int, str]]:
    """Return the pairs with a value in double quotes that goes over more than one line."""
    spans: List[Tuple[int, int, str]] = []
    pos = line = 0
    while match := _LINES_VALUE.search(text, pos):
        pos = match.start("value")
        value = match["value"]
        if len(value) < _MIN_VALUE or not ("\n" in value or "\r" in value):
            continue
        # In ``input("Password: ")`` the quote after the name closes a text.
        line = max(line, *(text.rfind(c, line, match.start()) + 1 for c in "\r\n"))
        if text.count('"', line, match.start()) % 2:
            continue
        # A quote before a word opens a pair inside the value, as in ``a "b" c"``.
        rest = _REST.match(text, match.end()).end()
        quotes = [match.end(), *(m.end() for m in _LAST_LINE.finditer(text, match.end(), rest) if m[0] == '"')]
        ends = [i for i in range(0, len(quotes), 2) if _SEPARATOR.match(text, quotes[i])]
        if not ends:
            continue
        i = ends[0]
        # In ``name=" x"`` the quote opens a value of its own, unless the next one does.
        after = quotes[i + 1:]
        if len(after) % 2 and text[quotes[i] - 2] in "=:" and text[after[0] - 2] not in "=:":
            continue
        pos = quotes[i]
        # A quote that opens a phrase inside the value is its end only if no later one is.
        i = next((i for i in ends if not _opens_phrase(text, quotes, i)), i)
        spans.append((match.start(), quotes[i], "secret"))
    return spans


def _mask_spans(text: str, get: Callable[[str, str], str], strict: bool, as_json: bool) -> str:
    """Mask everything that ``_pattern_spans`` or ``_name_spans`` finds in ``text``.

    Both read the same text and the result is their union, so what one finds never
    hides a value from the other. ``as_json`` also reads the text as it looks inside
    a JSON string, where a value may hold escaped line breaks.
    """
    others = _STRICT_SECRET_PATTERNS if strict else ()
    signs = ":" in text or "=" in text  # no pair without one of them
    # Where ``_NAME`` finds nothing, the other pair rules find nothing either.
    spans, closed, named = _name_spans(text) if signs and _may_hold_name(text) else ([], set(), False)
    secrets = [_PAIR, *others] if named else others
    spans += _pattern_spans(text, closed, [*secrets, _JSON_PATH_PATTERN if as_json else _PATH_PATTERN])
    if as_json:
        shown = json.dumps(text)[1:-1]
        if shown != text:
            spans += _pattern_spans(text, closed, [_PAIR, *others] if signs and _may_hold_name(shown) else others, shown)
        if named and '"' in text and ("\n" in text or "\r" in text):
            spans += _lines_spans(text)
    if signs and _may_hold_name(text):  # the values below or beside a name keep their quotes
        for start, end, name in _credential_rules()[0](text, _is_secret_name):
            quote = re.match(r"\w*(\\{0,3}['\"])", text[start:end])
            if quote:
                start, end = start + quote.end(), end - len(quote[1]) * text.endswith(quote[1], start + quote.end(), end)
            if end - start >= _MIN_VALUE and (quote or not _COUNT.search(name)):
                spans.append((start, end, "secret"))
    merged: List[Tuple[int, int, str]] = []
    for start, end, category in sorted(spans):
        if merged and start < merged[-1][1]:
            first, last, other = merged.pop()
            start, end, category = first, max(end, last), category if category == other else "secret"
        merged.append((start, end, category))
    out: List[str] = []
    done = 0
    for start, end, category in merged:
        out += (text[done:start], get(category, text[start:end]))
        done = end
    return "".join(out) + text[done:]


def _is_secret_field(name: Any, value: Any) -> bool:
    """Whether a mapping entry holds a value to mask, by the name rule used for text."""
    if not _is_secret_name(name):
        return False
    if isinstance(value, str):
        return len(value) >= _MIN_VALUE and not _PLACEHOLDER.fullmatch(f'"{value}"')
    return (
        isinstance(value, (int, float))
        and sum(map(str.isdigit, str(value))) >= _MIN_VALUE
        and not _COUNT.search(name)
    )


def _redact_string(
    text: str,
    mapper: _PlaceholderMap,
    secrets: List[str],
    paths: List[str],
    strict: bool,
    as_json: bool,
) -> str:
    if not text or not isinstance(text, str):
        return text

    # Registered/known path literals first, as a stable ``path`` category, so a
    # cwd prefix is never half-masked as a ``secret`` leaving its suffix exposed.
    for path in paths:
        if path and path in text:
            text = text.replace(path, mapper.get("path", path))

    for secret in secrets:
        if secret and secret in text:
            text = text.replace(secret, mapper.get("secret", secret))

    def _sub_secret(match: re.Match) -> str:
        return mapper.get("secret", match.group(0))

    for pattern in _SECRET_PATTERNS:
        text = pattern.sub(_sub_secret, text)
    return _mask_spans(text, mapper.get, strict, as_json)


def _redact_value(
    value: Any,
    mapper: _PlaceholderMap,
    secrets: List[str],
    paths: List[str],
    strict: bool,
    as_json: bool,
    name: Any = None,
) -> Any:
    """``name`` is the secret field that ``value`` belongs to, if any."""
    args = (mapper, secrets, paths, strict, as_json)
    if _is_secret_field(name, value):
        return mapper.get("secret", str(value))
    if isinstance(value, str):
        return _redact_string(value, *args)
    if isinstance(value, dict):
        out: Dict[Any, Any] = {}
        counts: Dict[Any, int] = {}
        field, pair_name = _credential_rules()[1](value)
        for key, item in value.items():
            shown = base = _redact_string(key, *args)
            while shown != key and (shown in value or shown in out):  # keep every entry
                counts[base] = counts.get(base, 1) + 1
                shown = f"{base} ({counts[base]})"
            own = pair_name if key == field and _is_secret_name(pair_name) else key
            out[shown] = _redact_value(item, *args, own if _is_secret_name(own) else name)
        return out
    if isinstance(value, list):
        return [_redact_value(v, *args, name) for v in value]
    if isinstance(value, tuple):
        return tuple(_redact_value(v, *args, name) for v in value)
    if isinstance(value, (int, float)) and any(s in str(value) for s in secrets):
        return _redact_string(str(value), *args)
    return value


def redact_transcript(
    payload: Dict[str, Any],
    level: str = "standard",
    extra_secrets: Optional[List[str]] = None,
    as_json: bool = False,
) -> Dict[str, Any]:
    """Return a redacted copy of a resolved session ``payload``.

    Replaces detected secrets, absolute paths, and the current working
    directory with stable ``[redacted:<category>:<n>]`` placeholders across
    every string in the ``{info, messages, parts}`` structure (here the
    resolved ``chat_history``/``metadata`` view). The input is never mutated.

    Args:
        payload: The resolved session dict (as produced by ``to_dict()``).
        level: ``"standard"`` or ``"strict"``. ``standard`` masks registered
            secrets, detected key/token shapes, and absolute paths. ``strict``
            additionally masks bearer tokens and PEM private-key blocks. Any
            other value raises ``ValueError``.
        extra_secrets: Additional literal values to mask (e.g. seeded in tests).
        as_json: Also mask the pairs that are found once the text is rendered as
            JSON, where a line break is ``\\n`` and does not end a value.

    Raises:
        ValueError: If ``level`` is not one of :data:`REDACT_LEVELS`.
    """
    if level not in REDACT_LEVELS:
        raise ValueError(
            f"Unknown redact level {level!r}; expected one of {', '.join(REDACT_LEVELS)}"
        )
    if not isinstance(payload, dict):
        return payload

    mapper = _PlaceholderMap()
    strict = level == "strict"

    def _ordered(values: List[str]) -> List[str]:
        # De-dupe while preserving longest-first ordering so a value that is a
        # substring of another is masked as the longer match first.
        seen: set = set()
        out: List[str] = []
        for v in sorted(values, key=len, reverse=True):
            if v and v not in seen:
                seen.add(v)
                out.append(v)
        return out

    secrets = _ordered(list(extra_secrets or []) + _collect_registered_secrets())

    # Mask the workspace/cwd explicitly, as a ``path`` placeholder, so a
    # single-segment or otherwise short cwd is still caught and never left with
    # a dangling suffix (e.g. ``[redacted:secret:1]/config.yaml``).
    path_literals: List[str] = []
    try:
        cwd = os.getcwd()
        if cwd and len(cwd) > 1:
            path_literals.append(cwd)
    except Exception:
        pass
    paths = _ordered(path_literals)

    redacted = copy.deepcopy(payload)
    return _redact_value(redacted, mapper, secrets, paths, strict, as_json)
