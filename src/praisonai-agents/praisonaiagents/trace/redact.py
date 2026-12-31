"""
Redaction utilities for action trace.

Provides deterministic redaction of sensitive data in tool arguments
and results. Uses only stdlib for zero dependencies.
"""

from typing import Any, Dict, List, Optional, Set
import copy
import json
import logging
import re
import threading

from ..secrets import credential_pair, is_credential_name, mask_credential_items, redact_outbound

logger = logging.getLogger(__name__)

# Keys that should always be redacted (case-insensitive matching)
REDACT_KEYS: Set[str] = {
    # API keys and tokens
    "api_key",
    "apikey",
    "api-key",
    "secret",
    "secret_key",
    "secretkey",
    "private_key",
    "privatekey",
    # Authentication
    "password",
    "passwd",
    "pwd",
    "token",
    "bearer",
    "authorization",
    "auth",
    "auth_token",
    "access_token",
    "refresh_token",
    # Session and cookies
    "cookie",
    "session",
    "session_id",
    "sessionid",
    "credential",
    "credentials",
    # Database
    "connection_string",
    "connectionstring",
    "database_url",
    "db_url",
    "dburl",
    "db_password",
    "db_pass",
    # Cloud provider specific
    "aws_secret",
    "aws_secret_access_key",
    "azure_key",
    "gcp_key",
    "openai_api_key",
    "anthropic_api_key",
}

# Compiled regex for matching (no IGNORECASE needed since we normalize to lowercase)
_REDACT_PATTERN = re.compile(
    r"(" + "|".join(re.escape(k) for k in REDACT_KEYS) + r")"
)

# Compiled regex for key=value pattern matching in strings (case-insensitive for raw text)
# An auth scheme (``Authorization: Bearer <tok>``) is consumed with the value so
# the secret after it is redacted, not the scheme word.
_REDACT_KV_PATTERN = re.compile(
    r'(["\']?)(' + '|'.join(re.escape(k) for k in sorted(REDACT_KEYS, key=len, reverse=True)) + r')'
    r'(["\']?\s*[:=]\s*["\']?)'
    r'(?:(?:Bearer|Basic|Token|Digest)\s+)?'
    r'(?!(?:[\[({]\s*)+["\'\\\])}])'  # a list or mapping: ``mask_credential_items`` has read it
    r'(?!(?-i:null|true|false|None|True|False)["\'\s,}\]])'  # a field without a value, or a switch
    r'((?:(?!\\{1,3}["\'])[^"\'\s,}\]])+)(?:(?<=\[REDACTED)\])?',  # up to a quote, also an escaped one
    re.IGNORECASE
)
# What is left of a value that held a URL with userinfo: the part behind the mask.
_REDACT_KV_REST_PATTERN = re.compile(
    r'((?:' + '|'.join(re.escape(k) for k in sorted(REDACT_KEYS, key=len, reverse=True)) + r')'
    r'["\']?\s*[:=]\s*["\']?\[REDACTED\])@(?:\[REDACTED\]|[^"\'\s,}\]])*',
    re.IGNORECASE
)
# The last letter of a key, before the separator: text without one has no such pair.
_REDACT_KEY_END_PATTERN = re.compile(
    '[' + ''.join(sorted({c for k in REDACT_KEYS for c in (k[-1], k[-1].upper())})) + '\u0131\u0130\u017f\u212a]'
    r'(?=\\{0,3}["\']?\s*[:=])(?i:' + '|'.join(f'(?<={re.escape(k)})' for k in sorted(REDACT_KEYS)) + ')'
)
# A whole quoted value, or a number behind a quoted name, so that JSON stays valid, also JSON inside JSON.
_REDACT_FIELD_PATTERN = re.compile(
    _REDACT_KEY_END_PATTERN.pattern + r'(?P<head>(?P<k>\\{0,3}["\'])?\s*[:=]\s*[bruf]{0,2})'
    r'(?:(?P<q>\\{0,3}["\'])(?![\s,;:)\]}])(?:(?!(?P=q))(?:\\.|[^\\\r\n]))+(?:(?P=q)|\Z)'
    r'|(?(k)[-+]?\d[\w.+-]*(?=\s*(?:[,}\])]|\Z))|(?!)))'
)

# The end of a string in JSON: its quote, and then what closes or goes on.
_STRING_END = re.compile(r'(?<!\\)(\\{0,3}["\'])(?=\s*(?:[}\]]|,\s*\\{0,3}["\'{\[]|\Z))')

# A name that ends in a key, as the text patterns above ask for. A list of sessions holds more than ids.
_REDACT_KEY_PATTERN = re.compile(
    r'(?:' + '|'.join(re.escape(k) for k in sorted(REDACT_KEYS)) + r')(?:(?<!session)s)?\Z', re.IGNORECASE)


def _is_redact_name(name: str) -> bool:
    """Whether a name ends in one of ``REDACT_KEYS`` or in a word of the shared rule in ``secrets``."""
    return bool(_REDACT_KEY_PATTERN.search(name)) or is_credential_name(name)


def _mask_item(raw: str, name: str) -> str:
    """Mask a string or number below such a name; numbers of tokens are counts."""
    if raw[0] in "+-0123456789":
        return raw if re.search(r'(?i)tokens?\Z', name) else REDACTED_VALUE
    return re.sub(r"""(?s)\A(\w*(\\{0,3}["']))(?!\2).+?(\2?)\Z""", r'\1[REDACTED]\3', raw)


def _mask_fields(text: str) -> str:
    """Mask each match of ``_REDACT_FIELD_PATTERN``, and keep to the JSON string that holds it."""
    out: List[str] = []
    done = 0
    while match := _REDACT_FIELD_PATTERN.search(text, done):
        quote = close = match['q'] or match['k']  # a number becomes a string
        end = match.end()
        if match['q']:
            start = match.end('q')
            closed = text.endswith(quote, start, end)
            # A value without a quote at its end stops where the string around it ends. So does
            # one whose quote opens the value of the next name, as in ``"password='a", "token='b"``.
            if not closed or text[start:end - len(quote)].rstrip().endswith((":", "=")):
                around = _STRING_END.search(text, start, end)
                if around and around[1] != quote:
                    end, close = around.start(), ""
        out += (text[done:match.end('head')], quote, REDACTED_VALUE, close)
        done = end
    return "".join(out) + text[done:]


# URL-borne secrets: userinfo (``scheme://user:pass@host``) and bot-token
# path segments (``/bot<id>:<token>/``) carry credentials with no key name.
# Matching from the ``://`` reads text without one only once.
_URL_USERINFO_PATTERN = re.compile(r"(?<=[a-zA-Z0-9+.\-]://)[^/?#\s]+@")
_URL_BOT_TOKEN_PATTERN = re.compile(r"/bot\d+:[A-Za-z0-9_\-]+")

REDACTED_VALUE = "[REDACTED]"


def _should_redact(key: str) -> bool:
    """Check if a key should be redacted."""
    # Normalize key for comparison
    normalized = key.lower().replace("-", "_").replace(" ", "_")
    
    # Check exact match first
    if normalized in REDACT_KEYS:
        return True
    
    # Use compiled regex for substring matching instead of O(N) loop
    return bool(_REDACT_PATTERN.search(normalized)) or is_credential_name(normalized)


def redact_dict(data: Dict[str, Any], enabled: bool = True) -> Dict[str, Any]:
    """
    Redact sensitive values from a dictionary.
    
    Args:
        data: Dictionary to redact
        enabled: If False, returns data unchanged
        
    Returns:
        New dictionary with sensitive values redacted
    """
    if not enabled:
        return data
    
    if not data:
        return {}
    
    return _redact_value(data)


def _redact_value(value: Any) -> Any:
    """Recursively redact sensitive values."""
    if isinstance(value, dict):
        field, name = credential_pair(value)
        return {k: _redact_key_value(name if k == field and _is_redact_name(name) else k, v) for k, v in value.items()}
    elif isinstance(value, list):
        return [_redact_value(item) for item in value]
    elif isinstance(value, tuple):
        return tuple(_redact_value(item) for item in value)
    elif isinstance(value, str):
        return redact_string(value)
    else:
        return value


def _redact_key_value(key: str, value: Any) -> Any:
    """Redact a value if its key is sensitive."""
    if _should_redact(key):
        return REDACTED_VALUE
    
    # Recursively process nested structures
    return _redact_value(value)


# ────────────────────────────────────────────────────────────────────────────
# C7 — PII redaction for LLM egress (opt-in, for every model request)
# ────────────────────────────────────────────────────────────────────────────

_EMAIL = r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"

# Additional value-pattern rules for strings that look like secrets
# even when no key=value pair surrounds them.
_VALUE_PATTERNS = (
    # OpenAI-style API keys, also shorter than ``redact_outbound`` looks for
    (re.compile(r"\bsk-[A-Za-z0-9]{12,}\b"), "[REDACTED]"),
    # US SSN
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED-SSN]"),
    # Credit card — canonical 4-group format only (e.g. "4111 1111 1111 1111").
    # @claude: The bare \b\d{16}\b branch was removed — it matches ANY 16-digit sequence:
    # UNIX microsecond timestamps, distributed trace IDs, order/invoice numbers, phone
    # numbers — causing false-positive redactions in LLM tool outputs and RAG results.
    # Unformatted 16-digit strings are indistinguishable from non-card IDs at regex level.
    # The 4-group pattern covers real-world formatted card numbers with near-zero FP rate.
    (re.compile(r"\b(?:\d{4}[ -]){3}\d{4}\b"), "[REDACTED-CC]"),
    # Email (optional — often safe, but default-scrub for compliance). A run of
    # characters that is not an address is taken whole, so it is read only once.
    (re.compile(rf"(?={_EMAIL})([A-Za-z0-9._%+-]*?)\b{_EMAIL}|[A-Za-z0-9._%+-]+"),
     lambda m: m.group() if m.group(1) is None else m.group(1) + "[REDACTED-EMAIL]"),
)


def scrub_pii_text(text: str) -> str:
    """Redact API keys, passwords, SSNs, credit cards, and emails from free text.

    Reuses REDACT_KEYS for ``key=value`` pairs and ``redact_outbound`` for naked
    keys and registered secrets. Scrubbing a result again leaves it as it is.
    Zero dependency (stdlib re only).

    Args:
        text: Input string — returned unchanged if empty or None.

    Returns:
        Scrubbed string with literal secrets replaced by ``[REDACTED*]``.
    """
    if not text:
        return text
    result = redact_outbound(redact_string(text, enabled=True))
    for pat, repl in _VALUE_PATTERNS:
        result = pat.sub(repl, result)
    return result


# Module-level state for idempotent enable/disable
_PII_HOOK_ID: Optional[str] = None
_PII_HOOK_LOCK = threading.Lock()


def _scrub_or_hold(text: str) -> str:
    """``scrub_pii_text``, or a short notice in place of a text that cannot be checked."""
    try:
        return scrub_pii_text(text)
    except Exception as exc:
        logger.error("The private-text filter failed (%s). The text was left out.", type(exc).__name__)
        return "This text could not be checked for private data and was left out."


def _scrub_arguments(value: Any) -> Any:
    """Scrub tool-call arguments, given as JSON text or as the parsed value."""
    if isinstance(value, dict):
        field, name = credential_pair(value)
        names = {k: name if k == field else str(k) for k in value}
        return {k: REDACTED_VALUE if v and not isinstance(v, bool) and _is_redact_name(names[k])
                and not (isinstance(v, (int, float)) and names[k].lower().endswith("tokens"))  # a count
                else _scrub_arguments(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_scrub_arguments(item) for item in value]
    return _scrub_or_hold(value) if isinstance(value, str) else value


def _scrub_call(function: Any) -> None:
    """Scrub the arguments of one tool call in place."""
    is_dict = isinstance(function, dict)
    arguments = function.get("arguments") if is_dict else getattr(function, "arguments", None)
    if not arguments:
        return
    try:  # stays valid JSON, which some providers parse
        parsed = json.loads(arguments) if isinstance(arguments, str) else arguments
        scrubbed = _scrub_arguments(parsed)
        if scrubbed == parsed:
            return
        scrubbed = json.dumps(scrubbed, ensure_ascii=False) if isinstance(arguments, str) else scrubbed
    except (ValueError, RecursionError):  # not JSON, or nested too deep
        scrubbed = _scrub_or_hold(str(arguments))
    if is_dict:
        function["arguments"] = scrubbed
    else:
        function.arguments = scrubbed


def _scrub_content(content: Any) -> Any:
    """Scrub a message's content: a text, or the text of its parts (not images or files)."""
    if isinstance(content, str):
        return _scrub_or_hold(content)
    if isinstance(content, list):
        return [_scrub_content(part) for part in content]
    if isinstance(content, dict):
        return {k: _scrub_content(v) if k in ("text", "content") else v for k, v in content.items()}
    return content


def _scrub_messages(messages: Any) -> list:
    """Copies of ``messages`` with their content and tool-call arguments scrubbed."""
    scrubbed = []
    for m in messages or []:
        if isinstance(m, dict):
            m = {**m, "content": _scrub_content(m["content"])} if m.get("content") else dict(m)
            if m.get("tool_calls"):
                m["tool_calls"] = copy.deepcopy(m["tool_calls"])
                for call in m["tool_calls"]:
                    _scrub_call(call.get("function") if isinstance(call, dict) else getattr(call, "function", None))
        scrubbed.append(m)
    return scrubbed


def _pii_before_llm_hook(event_data):
    """BEFORE_LLM hook that scrubs the messages a turn starts with."""
    # Import locally to avoid module-level hooks dep (keeps redact.py lightweight)
    from ..hooks.types import HookResult
    messages = _scrub_messages(getattr(event_data, "messages", None))
    return HookResult(decision="allow", modified_input={"messages": messages})


def _pii_before_model(request):
    """The same for each request of a turn, so also for tool results and steering notes."""
    request.messages = _scrub_messages(request.messages)
    return request


_pii_before_model._hook_type = "before_model"  # what the ``before_model`` decorator sets
_pii_before_llm_hook.every_request = _pii_before_model


def enable_pii_redaction() -> str:
    """Register a hook that scrubs secrets from every message sent to a model.

    It covers each request of a turn: prompts, content parts, tool results,
    tool-call arguments and steering notes. The conversation itself is kept as is.
    A custom model object that runs its own tool loop gets the first request only.

    Idempotent — calling twice leaves exactly one hook registered.

    Returns:
        The hook id (useful for :func:`disable_pii_redaction`).
    """
    global _PII_HOOK_ID
    with _PII_HOOK_LOCK:
        if _PII_HOOK_ID is not None:
            return _PII_HOOK_ID
        from ..hooks.registry import get_default_registry
        from ..hooks.types import HookEvent
        reg = get_default_registry()
        _PII_HOOK_ID = reg.register_function(
            event=HookEvent.BEFORE_LLM,
            func=_pii_before_llm_hook,
            name="praisonaiagents.pii_redactor",
            sequential=True,
        )
        return _PII_HOOK_ID


def disable_pii_redaction() -> bool:
    """Unregister the PII-redaction hook. No-op if never enabled."""
    global _PII_HOOK_ID
    if _PII_HOOK_ID is None:
        return False
    from ..hooks.registry import get_default_registry
    reg = get_default_registry()
    try:
        reg.unregister(_PII_HOOK_ID)
    finally:
        _PII_HOOK_ID = None
    return True


def redact_string(text: str, enabled: bool = True) -> str:
    """
    Redact potential secrets from a string.
    
    This is a best-effort function that looks for common patterns
    like "api_key=xxx" or "password: xxx" in strings, plus secrets carried
    in URLs (``scheme://user:pass@host`` userinfo, ``?token=xxx`` query
    params and ``/bot<id>:<token>/`` path segments).
    
    Args:
        text: String to redact
        enabled: If False, returns text unchanged
        
    Returns:
        String with potential secrets redacted
    """
    if not enabled or not text:
        return text
    
    # Use pre-compiled patterns for better performance
    if '://' in text and '@' in text:
        text = _URL_USERINFO_PATTERN.sub('[REDACTED]@', text)
    text = _URL_BOT_TOKEN_PATTERN.sub('/bot[REDACTED]', text)
    text = mask_credential_items(text, _is_redact_name, _mask_item)
    if not _REDACT_KEY_END_PATTERN.search(text):
        return text
    text = _mask_fields(text)
    has_masked_url = '://[REDACTED]@' in text
    text = _REDACT_KV_PATTERN.sub(r'\1\2\3[REDACTED]', text)
    return _REDACT_KV_REST_PATTERN.sub(r'\1', text) if has_masked_url else text
