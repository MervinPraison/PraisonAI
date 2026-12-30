"""
First-class secret references for credential fields (Issue #3102).

Provides a lightweight, protocol-first contract so that any credential field
(bot token, Slack app token, WhatsApp verify token, API keys) can be sourced
from an environment variable, a mounted secret file, or a command / secret
manager — instead of being committed as plaintext or exposed as a process-wide
environment variable.

Design goals (kept deliberately lightweight — stdlib only, no heavy imports):

* ``SecretRef`` — a typed, immutable reference describing *where* a secret lives.
* ``SecretInput`` — ``str | SecretRef | dict`` so plaintext and ``${ENV}`` stay
  fully backward compatible; the reference form is purely additive.
* ``SecretResolver`` — a pluggable protocol; the built-in resolver handles the
  ``env`` / ``file`` / ``exec`` sources with the stdlib alone.
* ``register_secret_for_redaction`` / ``redact_secrets`` — a process-wide
  registry so resolved secret values can be scrubbed from logs and errors.

The wrapper (``praisonai``) and channel adapters may register additional
resolvers (e.g. a Vault / AWS / GCP secret-manager resolver) without importing
anything heavy into core.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Optional, Protocol, Union, runtime_checkable
import logging
import os
import threading

__all__ = [
    "SecretRef",
    "SecretInput",
    "SecretResolution",
    "SecretResolver",
    "SecretResolverProtocol",
    "DefaultSecretResolver",
    "resolve_secret",
    "register_resolver",
    "register_secret_for_redaction",
    "redact_secrets",
    "redact_outbound",
    "OutboundRedactor",
    "OutboundRedactorProtocol",
    "is_secret_ref",
    "sentinelize",
    "desentinelize",
    "has_sentinel",
    "EgressGuardProtocol",
]

logger = logging.getLogger(__name__)

# Valid built-in secret sources. ``exec`` runs a command whose stdout is the
# secret (e.g. a secret-manager CLI); it is opt-in and never runs for plaintext.
_VALID_SOURCES = ("env", "file", "exec")

# Availability states reported by a resolver / ``gateway doctor``.
AVAILABLE = "available"
UNAVAILABLE = "configured-but-unavailable"
MISSING = "missing"


@dataclass(frozen=True)
class SecretRef:
    """An immutable reference to a secret held outside the config file.

    Args:
        source: One of ``env`` (environment variable), ``file`` (a mounted
            secret file, e.g. ``/run/secrets/token``), or ``exec`` (a command
            whose stdout is the secret).
        id: The env var name, file path, or command line — interpreted per
            ``source``.
        provider: Optional free-form hint for custom resolvers (e.g. ``vault``).
    """

    source: str
    id: str
    provider: Optional[str] = None

    def __post_init__(self) -> None:
        if self.source not in _VALID_SOURCES:
            raise ValueError(
                f"Invalid secret source '{self.source}'. "
                f"Must be one of: {', '.join(_VALID_SOURCES)}"
            )
        if not self.id:
            raise ValueError("SecretRef.id must be a non-empty string")

    def __repr__(self) -> str:  # never leak the resolved value; id is a locator
        return f"SecretRef(source={self.source!r}, id={self.id!r})"


# A credential field accepts a plain string (plaintext or ``${ENV}``), a
# ``SecretRef``, or its dict form (``{"source": ..., "id": ...}``) from YAML.
SecretInput = Union[str, SecretRef, Dict[str, str]]


@dataclass(frozen=True)
class SecretResolution:
    """Outcome of resolving a :class:`SecretRef`.

    ``value`` is only populated when ``status == "available"``.
    """

    status: str
    value: Optional[str] = None
    detail: Optional[str] = None

    @property
    def available(self) -> bool:
        return self.status == AVAILABLE


@runtime_checkable
class SecretResolver(Protocol):
    """Pluggable resolver contract. Implementations must not raise on a merely
    unavailable secret — they return a :class:`SecretResolution` instead."""

    def resolve(self, ref: SecretRef) -> SecretResolution: ...


class DefaultSecretResolver:
    """Stdlib-only resolver for the ``env`` / ``file`` / ``exec`` sources."""

    def resolve(self, ref: SecretRef) -> SecretResolution:
        if ref.source == "env":
            return self._resolve_env(ref)
        if ref.source == "file":
            return self._resolve_file(ref)
        if ref.source == "exec":
            return self._resolve_exec(ref)
        return SecretResolution(MISSING, detail=f"unknown source {ref.source!r}")

    @staticmethod
    def _resolve_env(ref: SecretRef) -> SecretResolution:
        raw = os.environ.get(ref.id)
        if raw is None:
            return SecretResolution(MISSING, detail=f"env var {ref.id!r} not set")
        raw = raw.strip()
        if not raw:
            return SecretResolution(UNAVAILABLE, detail=f"env var {ref.id!r} empty")
        return SecretResolution(AVAILABLE, value=raw)

    @staticmethod
    def _resolve_file(ref: SecretRef) -> SecretResolution:
        if not os.path.exists(ref.id):
            return SecretResolution(MISSING, detail=f"file {ref.id!r} not found")
        try:
            with open(ref.id, "r", encoding="utf-8") as fh:
                raw = fh.read().strip()
        except OSError as exc:
            return SecretResolution(UNAVAILABLE, detail=f"cannot read {ref.id!r}: {exc}")
        if not raw:
            return SecretResolution(UNAVAILABLE, detail=f"file {ref.id!r} empty")
        return SecretResolution(AVAILABLE, value=raw)

    @staticmethod
    def _resolve_exec(ref: SecretRef) -> SecretResolution:
        import shlex
        import subprocess

        try:
            argv = shlex.split(ref.id)
        except ValueError as exc:
            return SecretResolution(UNAVAILABLE, detail=f"bad command {ref.id!r}: {exc}")
        if not argv:
            return SecretResolution(MISSING, detail="empty command")
        try:
            proc = subprocess.run(
                argv,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return SecretResolution(UNAVAILABLE, detail=f"command failed: {exc}")
        if proc.returncode != 0:
            return SecretResolution(
                UNAVAILABLE,
                detail=f"command exited {proc.returncode}",
            )
        raw = (proc.stdout or "").strip()
        if not raw:
            return SecretResolution(UNAVAILABLE, detail="command produced no output")
        return SecretResolution(AVAILABLE, value=raw)


# ────────────────────────────────────────────────────────────────────────────
# Resolver registry — wrapper / adapters register extra sources by name.
# ────────────────────────────────────────────────────────────────────────────

_default_resolver = DefaultSecretResolver()
_resolvers: Dict[str, SecretResolver] = {}
_resolvers_lock = threading.Lock()


def register_resolver(source: str, resolver: SecretResolver) -> None:
    """Register a custom resolver for a source name (e.g. ``vault``).

    Custom sources extend :data:`SecretRef` beyond the built-in three; the
    ``SecretRef`` validation still applies, so use this together with a
    ``provider`` hint or by resolving ``exec``-style commands.
    """
    with _resolvers_lock:
        _resolvers[source] = resolver


def _pick_resolver(ref: SecretRef) -> SecretResolver:
    with _resolvers_lock:
        resolver = _resolvers.get(ref.provider or "") or _resolvers.get(ref.source)
    return resolver or _default_resolver


def resolve_secret(
    value: SecretInput,
    *,
    resolver: Optional[SecretResolver] = None,
    redact: bool = True,
) -> SecretResolution:
    """Resolve a credential input to a :class:`SecretResolution`.

    Backward compatible: a plain string is returned verbatim (with the existing
    ``${ENV}`` convention honoured), so plaintext configs keep working. A
    :class:`SecretRef` (or its ``{"source", "id"}`` dict form) is resolved via
    the matching resolver. A resolved value is registered for log redaction
    unless ``redact=False``.
    """
    ref = _coerce_ref(value)
    if ref is None:
        # Plain string path — honour ${ENV} but otherwise use verbatim.
        text = value if isinstance(value, str) else ""
        if text.startswith("${") and text.endswith("}"):
            env_key = text[2:-1]
            raw = os.environ.get(env_key, "")
            if not raw:
                return SecretResolution(MISSING, detail=f"env var {env_key!r} not set")
            if redact:
                register_secret_for_redaction(raw)
            return SecretResolution(AVAILABLE, value=raw)
        if redact and text:
            register_secret_for_redaction(text)
        return SecretResolution(AVAILABLE if text else MISSING, value=text or None)

    result = (resolver or _pick_resolver(ref)).resolve(ref)
    if result.available and result.value and redact:
        register_secret_for_redaction(result.value)
    return result


def is_secret_ref(value: object) -> bool:
    """True if ``value`` is a :class:`SecretRef` or its dict reference form."""
    return _coerce_ref(value) is not None


def _coerce_ref(value: object) -> Optional[SecretRef]:
    if isinstance(value, SecretRef):
        return value
    if isinstance(value, dict) and "source" in value and "id" in value:
        return SecretRef(
            source=str(value["source"]),
            id=str(value["id"]),
            provider=(str(value["provider"]) if value.get("provider") else None),
        )
    return None


# ────────────────────────────────────────────────────────────────────────────
# Redaction registry — resolved secret values scrubbed from logs / errors.
# ────────────────────────────────────────────────────────────────────────────

_redaction_values: set = set()
redaction_values = _redaction_values  # public name for other PraisonAI packages (G-22); the private name stays
_redaction_lock = threading.Lock()
redaction_lock = _redaction_lock  # public name for other PraisonAI packages (G-22); the private name stays
_REDACTED = "[REDACTED]"

# Never register trivially short values — they would over-redact ordinary text.
_MIN_REDACT_LEN = 4

# Stand-ins for a local server that checks no key: ordinary words, not secrets.
_PLACEHOLDER_VALUES = frozenset({"ollama", "lm-studio", "local", "not-needed", "empty", "none"})

# A shorter value made of letters only may also be part of an ordinary word.
_WORD_LEN = 12


def register_secret_for_redaction(value: str) -> None:
    """Register a resolved secret value so :func:`redact_secrets` masks it."""
    if not value or not isinstance(value, str) or len(value) < _MIN_REDACT_LEN:
        return
    if value.lower() in _PLACEHOLDER_VALUES:
        return
    with _redaction_lock:
        _redaction_values.add(value)


def _mask_value(text: str, secret: str) -> str:
    """Mask ``secret`` everywhere, or as a whole word if it is short and all letters."""
    if len(secret) >= _WORD_LEN or not secret.isalpha():
        return text.replace(secret, _REDACTED)
    import re

    # The last letter of an escape (\n, \x3d, \u003d, %3D, a colour code) is not part of the word.
    start = (r"(?:(?<![^\W\d_])|(?<=\\[a-z])|(?<=\\x[0-9a-fA-F]{2})|(?<=\\u[0-9a-fA-F]{4})"
             r"|(?<=%[0-9a-fA-F]{2})|(?<=[\[;\d]m))")
    return re.sub(start + re.escape(secret) + r"(?![^\W\d_])", _REDACTED, text)


def redact_secrets(text: str) -> str:
    """Replace every registered secret value in ``text`` with ``[REDACTED]``."""
    if not text or not isinstance(text, str):
        return text
    # An atomic copy, not the lock: this runs for every log record, also one
    # logged by a finalizer or signal handler while this thread holds the lock.
    values = sorted(_redaction_values.copy(), key=len, reverse=True)
    for secret in values:
        if secret in text:
            text = _mask_value(text, secret)
    return text


# ────────────────────────────────────────────────────────────────────────────
# Outbound redaction — the safe-by-default reply-path primitive (Issue #5055).
#
# ``redact_secrets`` masks only values the framework has *seen* (resolved
# credentials). An unregistered secret surfaced in a tool result or a document
# would still slip through, so the outbound primitive additionally masks tokens
# by *shape* (API keys, bearer tokens, ``AKIA…``, private-key blocks). This is
# the counterpart to log redaction: it is applied to text on its way to a chat
# user, before dispatch, by the wrapper's delivery seam.
# ────────────────────────────────────────────────────────────────────────────

# Credential-shaped patterns, matched by value (not key=value), so a naked token
# echoed by the model or embedded in a tool result is caught even when never
# registered. Kept deliberately narrow to avoid over-redacting ordinary text.
_CREDENTIAL_SHAPE_PATTERNS = (
    # A partly masked key echoed back by a provider error, e.g. OpenAI's
    # "Incorrect API key provided: sk-proj-abcd****wxyz" — visible characters
    # either side of the ``*`` run are still key material. Listed before the
    # plain key shape so a long visible prefix does not leave the tail behind.
    r"\bsk-[A-Za-z0-9_-]*\*[A-Za-z0-9_*.-]*[A-Za-z0-9_*]",
    # OpenAI-style keys (sk-..., sk-proj-...), Anthropic (sk-ant-...)
    r"\bsk-(?:ant-|proj-)?[A-Za-z0-9_-]{16,}\b",
    # AWS access key id
    r"\bAKIA[0-9A-Z]{16}\b",
    # GitHub tokens (ghp_, gho_, ghu_, ghs_, ghr_, github_pat_)
    r"\bgh[pousr]_[A-Za-z0-9]{16,}\b",
    r"\bgithub_pat_[A-Za-z0-9_]{22,}\b",
    # Google API key
    r"\bAIza[0-9A-Za-z_-]{35}(?![0-9A-Za-z_-])",
    # Slack token
    r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b",
    # Tavily, xAI, Groq and Hugging Face keys
    r"\b(?:tvly-|xai-|gsk_|hf_)[A-Za-z0-9-]{20,}\b",
    # Bearer token in an Authorization-style value
    r"\bBearer\s+[A-Za-z0-9._-]{16,}\b",
    # JSON Web Token: three (signed) or five (encrypted) base64url parts
    r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]*\.[A-Za-z0-9_-]{8,}(?:\.[A-Za-z0-9_-]+){0,2}",
    # PEM private-key block. It also ends at the next BEGIN line, so text with
    # many unterminated blocks is scanned once, not once per block.
    r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |PGP )?PRIVATE KEY-----"
    r"[\s\S]*?(?:-----END (?:RSA |EC |OPENSSH |DSA |PGP )?PRIVATE KEY-----"
    r"|(?=-----BEGIN (?:RSA |EC |OPENSSH |DSA |PGP )?PRIVATE KEY-----))",
)

# How each of the patterns above starts. Text without any of these is not searched
# for them, so a new pattern needs its start here as well.
_CREDENTIAL_START_PATTERN = (
    r"s(?<=\bs)k-|A(?:KIA|Iza)|g(?:h[pousr]_|ithub_pat_)|xox[baprs]-|t(?<=\bt)vly-|xai-|(?:gsk|hf)_|Bearer\s|eyJ|-----BEGIN "
)

_credential_shape_re = None


def _get_credential_shape_re():
    """Compile the credential-shape matcher lazily (stdlib ``re`` only)."""
    global _credential_shape_re
    if _credential_shape_re is None:
        import re

        _credential_shape_re = re.compile(
            "|".join(f"(?:{p})" for p in _CREDENTIAL_SHAPE_PATTERNS)
        )
    return _credential_shape_re


# The password of ``scheme://user:password@host``. A match starts at ``://`` and
# never crosses a ``/``. An image tag does not match.
# A part of it may be masked already.
_URL_PASSWORD_PATTERN = (
    r"""(://((?:\[REDACTED\]|[^\s/?#:"`<>\[\]])*):)((?:\[REDACTED\]|[^\s/?#"`<>\[\]])+)(?=@(?!sha256:))""")
# What stands there in an example. Any other word or symbols can be a real password.
_URL_PLACEHOLDER_PATTERN = (
    r"(?i)[*.\u2026\u2022-]+|\{.*\}|%[srd]|%\(\w+\)s|\$(?-i:\d|[A-Z_][A-Z\d_]*|[a-z_]+)|\$[{(].*|[,)\]}]?\\n.*|x{3,}|your[_-].*"
    r"|password|passwd|pass|pwd|secret|token|key|api[_-]?key|redacted|placeholder"
)
# After ``user:[REDACTED]@`` the last ``@`` may belong to an email address in the text
# behind the URL: ``db:5432,me`` before that ``@`` and ``example.com`` after it. A
# domain with a port or a path is the host of the URL.
_HOST_AND_TEXT_PATTERN = r"[\w.-]+(?::\d{1,5})?(?:[,;|()\\*'}]|&\w+=)[^@]*\w"
_EMAIL_DOMAIN_PATTERN = r"(?:[\w-]+\.)+[^\W\d_]{2,}(?![\w-]|\.\w|/|:\d|[?#]\w)"
_LOCAL_HOST_PATTERN = r"(?i)(?:localhost|127\.0\.0\.1|\[::1\])(?![\w-]|\.\w)"

# ``name=value`` / ``"name": "value"`` where the name ENDS in a credential word,
# so ``max_tokens`` and ``token_count`` do not match. A quoted value runs to its
# closing quote, or to the end of the line if the text was cut off. A type may
# stand between: ``name: Optional[str] = "value"``. A bare value may be a URL
# whose password is masked already.
_NAME_PATTERN = r"""(?ix) (?P<key> pass(?:word|wd|phrase|code) | pwd | secret | token | authorization
        | (?:api|access|secret|private|signing|encryption|account|master|auth)[ _-]?key )"""
_ASSIGNMENT_PATTERN = _NAME_PATTERN + r"""
    (?P<sep> \\{0,3}["']? (?:[ \t]*:[ \t]*
            (?-i:str|bytes|[A-Z]\w*)(?:\[[\w.,|\[\]\ ]{0,60}\])?(?:[ \t]*\|[ \t]*None)?
            (?=[ \t]*=[ \t]*[bruf]{0,2}["']))? [ \t]* (?:=>|:=|[:=]) [ \t]*
        (?:(?:Bearer|Basic|Token|Digest|ApiKey)[ \t]+)? (?:[bruf]{1,2}(?=["']))? )
    (?: (?P<q>["']) (?P<quoted>(?:(?!(?P=q))[^\\\r\n]|\\.)*) (?:(?P=q)|(?=[\\\r\n]|\Z))
      | (?P<eq>\\{1,3}["']) (?P<escaped>[^\r\n]*?) (?:(?P=eq)|(?=[\r\n]|\Z))
      | (?P<bare>[^\s"'`<>,;&()\[\]{}\\=](?:[^\s"'`<>,;&()\[\]{}\\]|(?<=:)\[REDACTED\](?=@))*) )"""

# The last letter of such a name, before the separator. Few places in a text match,
# and they are found much faster than by a search for the whole assignment.
_NAME_END_PATTERN = (
    r"""[dDeEtTnNyY](?=\\{0,3}["']?[ \t]*[:=])"""
    r"(?i:(?<=word)|(?<=wd)|(?<=phrase)|(?<=code)|(?<=secret)|(?<=token)|(?<=authorization)|(?<=key))"
)
_WHOLE_NAME_PATTERN, _LONGEST_NAME = _NAME_PATTERN + r"\Z", len("encryption_key")

# Values that stand for a credential: empty, a template, a variable or a type.
# Also what follows a string that ends in ``password: "``, such as ``", 5]``.
_PLACEHOLDER_PATTERN = (
    r"(?is)\W*|[,)\]}][\s,)\]}].*|[,)\]}]?\\n.*|<.*>"
    r"|(?:(?:bearer|basic|token|bot|key) )?(?:\{.*\}|%[srd(].*)|\[\w+\].*|\*\*.*|\$\w+|\$[{(].*|x{3,}|your[ _-].*"
    r"|(?:self|cls|os|sys|env|args|config|cfg|settings|options|request|process)\.[a-z_].*"
    r"|[a-z_.]+[._](?:key|token|password)|password|passwd|pass|pwd|secret|token|key|api-?key|null|nil|undefined|true|false"
    r"|(?:secret)?str|string|bytes|object|any|optional|final"
    r"|required|missing|invalid|expired|unset|redacted|placeholder|await|bearer|basic|digest"
)
# What follows ``token``: a count, a price or a duration, not a credential.
_MEASURE_PATTERN = r"[-+]?[$\u20ac\u00a3]?[\d.,/]+(?:e[+-]?\d+)?(?:[mnu\u00b5]?s|k|m|%)?"


# Values below a name: ``"auth": ["a", "b"]``, ``passwords={'x': 'y'}``, and beside one:
# ``{"name": "password", "value": "a"}``. The walk over such a value ends where it
# closes, or at the first word that is no literal, so that code and prose are left alone.
_CREDENTIAL_NAME_PATTERN = _NAME_PATTERN.replace("(?P<key>", "(?P<key> auth |") + r"s?\Z"
_ITEM_PATTERN = r"""(?P<item>[bruf]{0,2}(?P<q>\\{0,3}["'])(?:(?!(?P=q))(?:\\.|[^\\\r\n]))*(?P=q)?|[-+]?\d[\w.+-]*)"""
_LITERAL_PATTERN = (
    r"\s+|[,:]|\[REDACTED\]|(?P<open>[\[({])|(?P<close>[\])}])|(?:" + _ITEM_PATTERN
    + r"|(?P<word>[A-Za-z_$][\w.$-]*))(?P<key>\s*(?:=>|[:=]))?"
)
_PAIR_NAME_PATTERN = (
    r"""(?<=["'])(?:[nN]ame|[kK]ey)(?P<k>\\{0,3}["'])\s*:\s*(?P=k)(?P<name>[\w.\- ]{1,100})(?P=k)""")
_PAIR_PATTERN = (
    _PAIR_NAME_PATTERN + r"""(?:\s*,\s*(?P=k)\w+(?P=k)\s*:\s*(?:(?P=k)[^"'\\\r\n]{0,200}(?P=k)|[\w.+-]+)){0,4}?"""
    r"\s*,\s*(?P=k)[vV]alue(?P=k)\s*:\s*"
)
_VALUE_FIRST_PATTERN = (
    r"""(?<=["'])[vV]alue\\{0,3}["']\s*:\s*""" + _ITEM_PATTERN + r"""\s*,\s*\\{0,3}["']""" + _PAIR_NAME_PATTERN)


@lru_cache(maxsize=1024)
def is_credential_name(name: str) -> bool:
    """Whether a field of this name holds credentials: it ends in a word like ``password`` or ``tokens``."""
    import re

    return bool(re.search(_CREDENTIAL_NAME_PATTERN, name))


def credential_pair(mapping: Dict) -> tuple:
    """``("value", "DB_PASSWORD")`` for ``{"name": "DB_PASSWORD", "value": ...}``, else ``(None, "")``."""
    for field, *names in (("value", "name", "key"), ("Value", "Name", "Key")):
        for name in names if field in mapping else ():
            if isinstance(mapping.get(name), str):
                return field, mapping[name]
    return None, ""


def credential_items(text: str, is_name=is_credential_name) -> list:
    """``(start, end, name)`` of each string and number in ``text`` held below or beside a credential name.

    Covers lists, mappings and name/value pairs, as JSON, escaped JSON or Python literals.
    ``name="value"`` itself is not listed.
    """
    import re

    found = {}
    literal = re.compile(_LITERAL_PATTERN)

    def walk(pos: int, name: str) -> int:
        outer = []
        while match := literal.match(text, pos):
            if match["open"]:
                outer.append(name)
            elif match["close"]:
                name = outer.pop() if outer else name
            elif match["key"] and outer:
                key = (match["item"] or match["word"]).strip("\\\"'")
                name = key if is_name(key) else outer[-1]
            elif match["item"]:
                found[match.start()] = (match.end("item"), name)
            elif match["word"] and match["word"].lower() not in ("true", "false", "none", "null"):
                return pos
            pos = match.end()
            if not outer and not match[0].isspace():
                break
        return pos

    done = 0
    for match in re.finditer(r"[:=>]\s*(?=[\[({])", text) if any(sign in text for sign in "[({") else ():
        if match.start() < done:
            continue
        before = text[max(0, match.start() - 100):match.start()].rstrip(":= \t\r\n").rstrip("\"'\\")
        start = len(before)
        while start and (before[start - 1].isalnum() or before[start - 1] in "_.- "):
            start -= 1
        if start < len(before) and is_name(before[start:]):
            done = walk(match.end(), before[start:])
    if "alue" in text and any(is_name(match["name"]) for match in re.finditer(_PAIR_NAME_PATTERN, text)):
        for match in re.finditer(_PAIR_PATTERN, text):
            if is_name(match["name"]):
                walk(match.end(), match["name"])
        for match in re.finditer(_VALUE_FIRST_PATTERN, text):
            if is_name(match["name"]):
                found[match.start("item")] = (match.end("item"), match["name"])
    items, done = [], 0
    for start, (end, name) in sorted(found.items()):
        if start >= done:
            items.append((start, end, name))
            done = end
    return items


def mask_credential_items(text: str, is_name=is_credential_name, mask=None) -> str:
    """``text`` with ``mask(raw, name)`` in place of each of its :func:`credential_items`."""
    import re

    parts, done = [], 0
    for start, end, name in credential_items(text, is_name):
        masked = (mask or _mask_item)(text[start:end], name)
        if masked != text[start:end] and text[start] in "+-0123456789":  # a string now, quoted as those before it
            quotes = re.findall(r"""\\{0,3}["']""", text[max(0, start - 200):start]) or ['"']
            masked = quotes[-1] + _REDACTED + quotes[-1]
        parts += text[done:start], masked
        done = end
    return "".join(parts) + text[done:]


def _mask_item(raw: str, name: str) -> str:
    """Judge ``raw`` as the value of ``"name": raw`` is judged; ``auth`` as ``token``.

    A short number, such as an id, stays, and below ``auth`` also a scope, such as
    ``write:pets``, and a phrase without digits, such as ``Sign in to continue``.
    """
    import re

    key = re.search(_CREDENTIAL_NAME_PATTERN, name)["key"].lower()
    if re.fullmatch(r"\d{1,3}", raw):
        return raw
    if key == "auth":
        text = raw.strip("\\\"' ")
        if re.fullmatch(r"[a-z_.-]+:[a-z_.:*-]+", text):
            return raw
        if not re.search(r"\d", text) and re.match(r"(?!(?i:bearer|basic|digest|token|apikey)\s)\S+\s+\S", text):
            return raw
    prefix = f'"{"token" if key == "auth" else key}": '
    return _mask_assignments(prefix + raw)[len(prefix):]


def _is_placeholder(value: str) -> bool:
    import re

    return value.lower() in _PLACEHOLDER_VALUES or bool(re.fullmatch(_PLACEHOLDER_PATTERN, value))


def _follows_a_string(match, group: str) -> bool:
    """Whether the quote before the value ends a string: ``"password: " + x``, ``'password=' field``.

    Then the last such quote before the name opens that string. The search stops
    at the quote of the previous value at the latest, so it stays linear.
    """
    import re

    if re.search(r"""["']""", match["sep"]):  # ``"password": "``: the name has its own quotes
        return False
    text, quote, end = match.string, match["q"] if group == "quoted" else match["eq"], match.start()
    start = text.rfind(quote, 0, end)
    while start > 0 and text[start - 1] == "\\":  # an escaped quote does not open the string
        start = text.rfind(quote, 0, start)
    return start >= 0 and "\n" not in text[start:end] and bool(
        re.search(r"(?:^|[\s(\[{,:=+])[bruf]{0,2}\Z", text[max(0, start - 3):start], re.IGNORECASE)
        and not text[start + len(quote)].isspace()
    )


def _mask_url_password(match) -> str:
    import re

    user, password, text = match[2], match[3], match.string
    opened = re.search(r"(?:\A|\W)[A-Za-z]{0,2}'([^'\n]*)\Z", text[max(0, match.start() - 200):match.start()])
    end = opened and re.search(r"'(?!\w)" if re.fullmatch(r"[\w+.:-]*", opened[1]) else r"'(?=[^\w@])",
                               user + ":" + password)
    if end:  # The text around the URL is in single quotes: the URL ends at the closing one.
        password, at, _ = password[:max(0, end.start() - len(user) - 1)].rpartition("@")
        if not at:
            return match[0]
    if password.startswith(_REDACTED + "@"):  # masked already, at least the first part
        start = match.start(3)
        stop = start + len(password)
        host_and_text, domain = re.compile(_HOST_AND_TEXT_PATTERN), re.compile(_EMAIL_DOMAIN_PATTERN)
        while (at := text.rfind("@", start, stop)) >= 0 and domain.match(text, stop + 1) and (
                host_and_text.fullmatch(text, at + 1, stop)):
            stop = at
        password = text[start:stop]
    rest = match[3][len(password):]
    # ``postgres:postgres@localhost`` and the like are the defaults of examples.
    if re.fullmatch(_URL_PLACEHOLDER_PATTERN, password) or password.lower() in _PLACEHOLDER_VALUES or (
            password == user and re.compile(_LOCAL_HOST_PATTERN).match(text, match.start(3) + len(password) + 1)):
        return match[0]
    # ``http://host:8080,me@example.com``: a port in running text. Other schemes than
    # web ones have a password there, unless a local host stands before the port.
    if re.match(r"\d{1,5}[),;|\\*']", password) and (
            re.search(r"(?i)(?:https?|wss?)\Z", text[max(0, match.start() - 5):match.start()])
            or "@" in user or re.fullmatch(_LOCAL_HOST_PATTERN, user)):
        return match[0]
    return match[1] + _REDACTED + rest


def _mask_assignment(match) -> str:
    """Mask the value of one assignment, unless it is a placeholder, a count or code."""
    import re

    group = "bare" if match["bare"] else "quoted" if match["q"] else "escaped"
    value, key, sep = match[group], match["key"].lower(), match["sep"]
    if _is_placeholder(value.strip()):
        return match[0]
    if value[0].isspace() and _follows_a_string(match, group):
        return match[0]
    # ``Authorization: Bearer abc``: what follows the scheme is a credential, also if it is a word.
    has_scheme = key == "authorization" and re.search(r"(?i)[a-z]{5}[ \t]+\Z", sep)
    if key == "token" and (len(value) < 6 or re.fullmatch(_MEASURE_PATTERN, value)):
        return match[0]
    if key in ("token", "authorization") and not has_scheme and ":" in sep and re.fullmatch(
            r"\W{0,2}[^\W\d_]{1,15}\W?", value):
        return match[0]  # a word: ``"token": "beautiful"``, ``unexpected token: identifier``
    if key == "pwd" and re.match(r"[/~.]|[A-Za-z]:(?:\\|\Z)", value):  # the working directory
        return match[0]
    if group == "bare":
        after = match.string[match.end():match.end() + 200]
        # A call or a lookup: ``password = getpass()``. The brackets of a mask do not make one.
        if re.match(r"[(\[].*[)\]]", after.replace(_REDACTED, "")) and re.fullmatch(r"[A-Za-z_][\w.]*", value):
            return match[0]
        if sep[-1] in " \t":
            # ``password= user=x`` has no value; ``token: must be set`` is a sentence.
            if re.fullmatch(r"[A-Za-z_]\w*(?:=[^=].*|:)", value) or (
                ":" in sep and not has_scheme and value.isalpha() and re.match(r"[ \t][A-Za-z]", after)
            ):
                return match[0]
    # The bare value of a quoted key, ``"password": 1234``, becomes a string: valid JSON.
    quote = re.fullmatch(r"""(\\*["'])[ \t]*:[ \t]*""", sep) if group == "bare" else None
    mask = quote[1] + _REDACTED + quote[1] if quote else _REDACTED
    start, end = match.start(group) - match.start(), match.end(group) - match.start()
    return match[0][:start] + mask + match[0][end:]


def _mask_assignments(text: str) -> str:
    """The same as ``re.sub(_ASSIGNMENT_PATTERN, _mask_assignment, text)``, but faster."""
    import re

    parts, done = [], 0
    for last in re.finditer(_NAME_END_PATTERN, text):
        if last.start() < done:  # inside the previous value
            continue
        found = re.compile(_WHOLE_NAME_PATTERN).search(text, max(done, last.end() - _LONGEST_NAME), last.end())
        match = found and re.compile(_ASSIGNMENT_PATTERN).match(text, found.start())
        if match:
            parts += text[done:match.start()], _mask_assignment(match)
            done = match.end()
    return "".join(parts) + text[done:] if parts else text


# What stands in for a text that could not be checked.
_HELD_BACK = "This text could not be checked for secrets and was left out."
_failure_logged = False


def redact_outbound(text: str, *, assignments: bool = False) -> str:
    """Scrub secrets from text on its way to a chat user (safe-by-default).

    Combines the registered-value registry (:func:`redact_secrets`, holding
    every resolved gateway credential) with a credential-shape regex so an
    *unregistered* token surfaced in a tool result is still masked. Personal
    data is intentionally out of scope here — an opt-in PII policy layers on top
    via the wrapper/plugin hook — so ordinary text is never over-redacted.

    ``assignments=True`` also masks the value of ``password=...``-style pairs, with
    all items of a list or mapping, and of ``{"name": "password", "value": ...}``.
    Logs and stored artifacts use it; chat replies do not, because there such
    pairs are mostly examples and code.

    Zero dependency, never raises: when the text cannot be checked, a short notice
    is returned in its place.
    """
    if not text or not isinstance(text, str):
        return text
    try:
        import re

        text = redact_secrets(text)
        shapes = _get_credential_shape_re()
        if re.search(_CREDENTIAL_START_PATTERN, text):
            text = shapes.sub(_REDACTED, text)
        if "://" in text and "@" in text:
            text = re.sub(_URL_PASSWORD_PATTERN, _mask_url_password, text)
        if assignments:
            text = _mask_assignments(mask_credential_items(text))
    except Exception as exc:
        global _failure_logged
        if not _failure_logged:  # once: a log record is itself checked here
            _failure_logged = True
            logger.error("The secret filter failed (%s). Texts it cannot check are left out.", type(exc).__name__)
        return _HELD_BACK
    return text


@runtime_checkable
class OutboundRedactor(Protocol):
    """Overridable contract for scrubbing outbound text before dispatch.

    The default implementation is :func:`redact_outbound`. A deployment may
    supply its own (e.g. one that also applies a PII policy) and inject it at
    the wrapper's delivery seam without importing anything heavy into core.
    """

    def redact(self, text: str) -> str: ...


# ────────────────────────────────────────────────────────────────────────────
# Secret sentinelisation — the egress-firewall contract (Issue #5722).
#
# Redaction masks a secret *after the fact* (it replaces the plaintext with
# ``[REDACTED]``, which cannot be substituted back). A gateway driven by
# untrusted inbound chat needs the opposite: the model must be able to
# *reference* a credential without the plaintext ever entering model-visible
# context (prompt, tool arguments, transcript), and the real value must be
# re-inserted only at the moment a request egresses to an allowlisted host.
#
# This core seam owns only the *contract* — a reversible, opaque, per-process
# sentinel token — and nothing heavy. The wrapper's egress guard implements
# :class:`EgressGuardProtocol`, deciding (via the existing
# ``policy.engine.check_network``) whether to substitute the real secret or
# refuse. Stdlib only, no hot-path cost until a sentinel is actually minted.
# ────────────────────────────────────────────────────────────────────────────

# Opaque, unguessable per-process prefix. The random suffix keeps a sentinel
# from colliding with ordinary text and from being forged across processes.
_SENTINEL_PREFIX = "oc-sent-"
_sentinel_to_secret: Dict[str, str] = {}
_secret_to_sentinel: Dict[str, str] = {}
_sentinel_lock = threading.Lock()
_sentinel_re = None


def _get_sentinel_re():
    """Lazily compile the sentinel-token matcher (stdlib ``re`` only).

    Fixed token shape: prefix + 32 hex chars (``token_hex(16)``). Matching this
    lets egress helpers look up only the sentinels actually present in a
    request, rather than scanning every token ever minted.
    """
    global _sentinel_re
    if _sentinel_re is None:
        import re

        _sentinel_re = re.compile(re.escape(_SENTINEL_PREFIX) + r"[0-9a-f]{32}")
    return _sentinel_re


def sentinelize(secret: str) -> str:
    """Return an opaque sentinel token standing in for ``secret``.

    The model only ever sees the returned token; the plaintext is held in a
    per-process map and never placed in prompts, tool arguments, transcripts or
    logs. Calling again with the same secret returns the same token (stable
    within a process). The secret is also registered for log redaction so an
    accidental leak of the plaintext is still masked.

    Any non-empty string is sentinelised — the opaque, randomly-minted token
    never collides with ordinary text, so there is no minimum length (a short
    PIN or password must be hidden just as a long key is). Only an empty or
    non-string value is returned verbatim.
    """
    if not secret or not isinstance(secret, str):
        return secret
    with _sentinel_lock:
        existing = _secret_to_sentinel.get(secret)
        if existing is not None:
            return existing
        import secrets as _stdlib_secrets

        token = f"{_SENTINEL_PREFIX}{_stdlib_secrets.token_hex(16)}"
        _sentinel_to_secret[token] = secret
        _secret_to_sentinel[secret] = token
    register_secret_for_redaction(secret)
    return token


def desentinelize(text: str) -> str:
    """Substitute every known sentinel in ``text`` back to its real secret.

    Called by an egress guard *only* once a host has been allowlisted, to put
    the real credential on the wire. Text with no sentinel is returned
    unchanged, so this is safe to call on every outbound request.
    """
    if not text or not isinstance(text, str) or _SENTINEL_PREFIX not in text:
        return text
    tokens = set(_get_sentinel_re().findall(text))
    if not tokens:
        return text
    with _sentinel_lock:
        mapping = {t: _sentinel_to_secret[t] for t in tokens if t in _sentinel_to_secret}
    for token, secret in mapping.items():
        text = text.replace(token, secret)
    return text


def has_sentinel(text: str) -> bool:
    """True if ``text`` contains a minted sentinel token.

    An egress guard uses this to detect that a request carries a credential and
    must therefore pass the host allowlist before :func:`desentinelize` runs.
    """
    if not text or not isinstance(text, str) or _SENTINEL_PREFIX not in text:
        return False
    candidates = _get_sentinel_re().findall(text)
    if not candidates:
        return False
    with _sentinel_lock:
        return any(token in _sentinel_to_secret for token in candidates)


@runtime_checkable
class EgressGuardProtocol(Protocol):
    """Contract for the wrapper's secret-egress firewall.

    The real guard lives in the wrapper (``praisonai``): it inspects an
    outbound request, decides via the operator host allowlist whether a
    credential may leave, and either substitutes the sentinel for the real
    secret (:func:`desentinelize`) or refuses with an audited event. Core owns
    only this seam — no proxy, no host enforcement, no heavy imports — so a
    deployment can inject a guard without pulling anything heavy into core.
    """

    def sentinel_for(self, ref: "SecretRef") -> str: ...

    def allow_egress(self, host: str, ref: "SecretRef") -> bool: ...


# ``Protocol``-suffixed names (G-26, the project naming rule). The original
# names stay and are the same class, so existing imports keep working.
SecretResolverProtocol = SecretResolver
OutboundRedactorProtocol = OutboundRedactor
