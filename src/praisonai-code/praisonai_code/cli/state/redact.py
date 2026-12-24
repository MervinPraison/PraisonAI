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
  secret word (``api_key``, ``secret``, ``token``, ``password``, ``access_key``),
  so shapes like ``AWS_SECRET_ACCESS_KEY=…`` and ``STRIPE_SECRET_KEY=…`` are
  caught, not only keys that end in one. The key may be quoted, as in JSON text.
  In a mapping, the text under such a key is masked and the key is kept.
  ``level="strict"`` additionally masks values that look like credentials in a
  broader set of shapes (bearer tokens, PEM private-key blocks) — trading a
  little readability for a stronger guarantee when sharing widely.
"""

from __future__ import annotations

import copy
import os
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

__all__ = ["redact_transcript", "REDACT_LEVELS"]

REDACT_LEVELS: Tuple[str, ...] = ("standard", "strict")

# A name that contains a secret word. It is taken whole from its first character,
# so a long token that is not a name is read once.
_SECRET_KEY = (
    r"(?<![A-Za-z0-9_.\-])(?=[A-Za-z0-9_.\-]*(?:api[_-]?key|secret|token|password|access[_-]?key))"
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

# ``name: value`` / ``name=value`` up to the value, where the name contains a secret
# word. The name may be quoted, as in JSON text, also with escaped quotes.
_QUOTE = r"\\{0,3}['\"]"
_NAME = re.compile(
    rf"(?i)(?:(?P<k>{_QUOTE}){_SECRET_KEY}(?P=k)|{_SECRET_KEY}(?:{_QUOTE})?)\s*[:=]\s*"
)
_NAME_LAST = re.compile(rf"(?i){_SECRET_KEY}(?:{_QUOTE})?\s*[:=]\Z")
_FIELD = re.compile(rf"(?i){_SECRET_KEY}")
_OPENER = re.compile(_QUOTE)
_WORD = re.compile(r"[^\s'\"]{8,}")
_PLACEHOLDER = re.compile(rf"({_QUOTE})\[redacted:\w+:\d+\]\1")
# Each quote with the backslashes before it, or the end of the line.
_QUOTES = {q: re.compile(rf"(?<!\\)(\\*){q}|[\r\n]") for q in "'\""}
# What may follow a closing quote.
_SEPARATOR = re.compile(r"[\s,;:)\]}>|&`'\"\\]|\.(?:\s|\Z)|\Z")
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
# UNC (\\server\share\...) paths. Matched last so secrets embedded in a path
# are already masked. Ordered longest-shape-first inside the alternation.
_PATH_PATTERN = re.compile(
    r"\\\\[^\s\"'`]+"                # UNC: \\server\share\...
    r"|[A-Za-z]:[\\/][^\s\"'`]+"      # Windows drive: C:\... or C:/...
    r"|/[A-Za-z0-9._\-]+(?:/[^\s\"'`:]*)*"  # POSIX incl. single segment /tmp
)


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


def _closing_quote(text: str, start: int, opener: str) -> Optional[Tuple[int, int]]:
    """Return the span of the quote that closes the value after ``opener``, if any.

    A quote after "=" or ":" may close the value or open the next one. It opens the
    next one if no separator follows. After a secret name it may be either, so the
    value then runs on to the next closing quote, if there is one.
    """
    level = len(opener) - 1  # backslashes before a quote of this value's own text
    found = escaped = None
    part = last = start
    for match in _QUOTES[opener[-1]].finditer(text, start):
        slashes = match.end() - match.start() - 1
        if match.group(1) is None:
            break
        if slashes < level:  # the text that holds this value ends here
            return found or (match.start(), match.start())
        span = (match.end() - len(opener), match.end())
        if slashes % (2 * level + 2) != level:  # an escaped quote inside the value
            if not text[last:match.start()].rstrip().endswith(("=", ":")):
                escaped = span  # closes the value if no other quote does, as in 'C:\\dir\\'
            last = match.end()
            continue
        if found and span[0] - part < _MIN_VALUE:
            break
        before = text[part:span[0]].rstrip()
        if before.endswith(("=", ":")):
            if text.startswith(opener, span[1]) or not _SEPARATOR.match(text, span[1]):
                break
            if _NAME_LAST.search(before):
                found, part = span, span[1]
                continue
        return span
    return found or escaped


def _value_end(text: str, start: int) -> int:
    """Return where the value at ``start`` ends, or ``start`` if there is none to mask."""
    if _PLACEHOLDER.match(text, start):
        return start
    opener = _OPENER.match(text, start)
    inner = opener.end() if opener else start
    closing = _closing_quote(text, inner, opener.group()) if opener else None
    if closing:
        return closing[1] if closing[0] - inner >= _MIN_VALUE else start
    # Not quoted, or the quote is not closed: one word.
    word = _WORD.match(text, inner)
    return word.end() if word else start


def _mask_pairs(text: str, mask: Callable[[str], str]) -> str:
    """Mask each ``name: value`` pair whose name contains a secret word."""
    out: List[str] = []
    done = pos = 0
    while match := _NAME.search(text, pos):
        pos = _value_end(text, match.end())
        if pos > match.end():
            out += (text[done:match.start()], mask(text[match.start():pos]))
            done = pos
    return "".join(out) + text[done:]


def _is_secret_field(name: Any, value: Any) -> bool:
    """Whether a mapping entry is a pair that ``_mask_pairs`` would mask as text."""
    return (
        isinstance(name, str) and isinstance(value, str) and len(value) >= _MIN_VALUE
        and _FIELD.fullmatch(name) is not None and not _PLACEHOLDER.fullmatch(f'"{value}"')
    )


def _redact_string(
    text: str,
    mapper: _PlaceholderMap,
    secrets: List[str],
    paths: List[str],
    strict: bool,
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
    text = _mask_pairs(text, lambda pair: mapper.get("secret", pair))

    if strict:
        for pattern in _STRICT_SECRET_PATTERNS:
            text = pattern.sub(_sub_secret, text)

    def _sub_path(match: re.Match) -> str:
        return mapper.get("path", match.group(0))

    text = _PATH_PATTERN.sub(_sub_path, text)
    return text


def _redact_value(
    value: Any,
    mapper: _PlaceholderMap,
    secrets: List[str],
    paths: List[str],
    strict: bool,
) -> Any:
    if isinstance(value, str):
        return _redact_string(value, mapper, secrets, paths, strict)
    if isinstance(value, dict):
        return {
            _redact_string(k, mapper, secrets, paths, strict): (
                mapper.get("secret", v) if _is_secret_field(k, v)
                else _redact_value(v, mapper, secrets, paths, strict)
            )
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_redact_value(v, mapper, secrets, paths, strict) for v in value]
    if isinstance(value, tuple):
        return tuple(_redact_value(v, mapper, secrets, paths, strict) for v in value)
    return value


def redact_transcript(
    payload: Dict[str, Any],
    level: str = "standard",
    extra_secrets: Optional[List[str]] = None,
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
    return _redact_value(redacted, mapper, secrets, paths, strict)
