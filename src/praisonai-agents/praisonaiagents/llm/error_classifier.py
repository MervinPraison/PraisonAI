"""
Error Classification - Multi-category error classifier for intelligent retry logic.

Extends the existing single-category rate limit detection with comprehensive
error classification for better handling of different failure modes.

Provides both legacy API (classify_error) and new structured classification
(classify_llm_error) with explicit recovery routing hints.
"""

import errno as _errno
import re
import math
import random
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from enum import Enum
from typing import Dict, Tuple, List, Optional

from ..errors import BudgetExceededError, is_hook_failure, mark_hook_failure  # noqa: F401  (also imported from here)

__all__ = [
    "ErrorCategory",
    "LLMErrorClassification", 
    "classify_error", 
    "classify_llm_error",
    "should_retry", 
    "is_replay_unsafe",
    "is_replay_unsafe_chain",
    "is_unverified_stream_error",
    "stream_request_is_final",
    "get_retry_delay",
    "extract_retry_after",
    "get_error_context",
]


class ErrorCategory(str, Enum):
    """Categories of LLM provider errors for intelligent handling."""
    RATE_LIMIT = "rate_limit"           # Too many requests, temporary
    CONTEXT_LIMIT = "context_limit"     # Input too long, need compression
    AUTH = "auth"                       # Authentication/authorization failure  
    INVALID_REQUEST = "invalid_request" # Malformed request, permanent
    TRANSIENT = "transient"            # Network/server issues, temporary
    PERMANENT = "permanent"            # Unrecoverable error


@dataclass
class LLMErrorClassification:
    """
    Structured result of LLM error classification with explicit recovery hints.
    
    This replaces the simple `is_retryable: bool` with actionable recovery routing
    that allows the agent to take specific recovery actions beyond simple retry.
    """
    error_category: str           # "rate_limit" | "context_overflow" | "auth" | "overloaded" | ...
    is_retryable: bool
    should_compress_context: bool # True on context overflow → trigger compaction then retry
    should_rotate_credential: bool
    should_fallback_model: bool   # True when primary model is unavailable
    backoff_seconds: float        # 0 = no wait; >0 = jittered delay before retry
    user_message: str             # Human-readable hint for the end user


def _in_order(*parts: str) -> str:
    """``first.*second.*...`` as a pattern that finds each part once per line, so long text is read once."""
    found = "".join(rf"(?=(.*?{part}))\{i}" for i, part in enumerate(parts[:-1], 1))
    return rf"(?m)^{found}.*{parts[-1]}"


def _status_in_text(*codes: int) -> str:
    """Pattern for an HTTP status code that stands alone, not inside a port, an id or an amount."""
    return rf"(?:(?<![\w.,])|(?<=http))(?:{'|'.join(map(str, codes))})(?!\w|[.,]\d)"


# Error patterns for classification (case-insensitive)
_ERROR_PATTERNS: Dict[ErrorCategory, List[str]] = {
    ErrorCategory.RATE_LIMIT: [
        r"rate.?limit",
        _status_in_text(429),
        r"too.?many.?request",
        r"resource.?exhausted", 
        r"quota.?exceeded",
        r"tokens.?per.?minute",
        r"requests.?per.?minute",
        r"concurrent.?requests",
    ],
    
    ErrorCategory.CONTEXT_LIMIT: [
        r"context.?length",
        r"maximum.?context", 
        r"token.?limit",
        r"input.?too.?long",
        r"sequence.?too.?long",
        r"context.?window",
        _status_in_text(413),  # Request Entity Too Large
        r"payload.?too.?large",
    ],
    
    ErrorCategory.AUTH: [
        r"authenticat",
        r"authoriz",
        _status_in_text(401, 403),
        r"invalid.?api.?key",
        _in_order("api.?key", "invalid"),
        r"permission.?denied", 
        r"access.?denied",
        r"forbidden",
        r"unauthorized",
        r"invalid.?token",
        _in_order("expired", "token"),
    ],
    
    ErrorCategory.INVALID_REQUEST: [
        _in_order("invalid", "request"),
        r"bad.?request",
        _status_in_text(400),
        r"malformed",
        _in_order("invalid", "parameter"),
        _in_order("unsupported", "model"),
        _in_order("model", "not", "found"),
        _in_order("validation", "error"),
        _in_order("schema", "error"),
    ],
    
    ErrorCategory.TRANSIENT: [
        r"timeout",
        r"timed.?out",
        _status_in_text(500, 502, 503, 504),
        r"internal.?server.?error",
        r"bad.?gateway", 
        r"service.?unavailable",
        r"gateway.?timeout",
        _in_order("connection", "error"),
        _in_order("network", "error"),
        _in_order("temporary", "unavailable"),
        r"server.?overload",
        r"retry.?after",
    ],
}


def is_shutdown_error(error: object) -> bool:
    """True if a call was cut off because the process is stopping (e.g. Ctrl-C mid-call).

    Retrying fails the same way, and it is not a model failure worth a panel.
    """
    return "cannot schedule new futures after" in str(error)


def is_programming_error(error: Exception) -> bool:
    """True if a call failed on a mistake in the code (e.g. a wrong argument), which a retry repeats.

    An error with an HTTP status, or marked ``is_retryable = True``, does not count.
    ``ValueError``, ``KeyError`` and ``IndexError`` are left out on purpose: one
    malformed provider answer can cause them, and a second try can succeed.
    """
    return (isinstance(error, (TypeError, NameError, AttributeError, ImportError))
            and _extract_status_code(error) is None
            and getattr(error, "is_retryable", None) is not True)


def is_unverified_stream_error(exc: BaseException) -> bool:
    """True when OpenAI rejects ``stream=True`` for an unverified organization."""
    seen, cur = set(), exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        msg = str(cur).lower()
        if "must be verified to stream" in msg or ("verified" in msg and "stream" in msg and "organization" in msg):
            return True
        cur = cur.__cause__
    return False


def _refuses_to_stream(exc: BaseException, params: Dict) -> bool:
    """True when the server may take the request ``params``, but not as a stream.

    A 400 or 422 counts only when it names the stream. Others are wrong in themselves.
    """
    status = _extract_status_code(exc)
    return bool(params.get("stream")) and (status in (405, 406, 415, 501) or (
        status in (400, 422) and re.search(r"\bstream", str(exc), re.IGNORECASE) is not None))


def stream_request_is_final(error: BaseException, *, other_endpoint: bool = False) -> bool:
    """True when a further request without streaming would only fail as the last request did.

    ``_praisonai_request_failed`` tells which request got no answer: a stream (``"stream"``)
    or one without (``"plain"``). A refused key, account or model has nothing to do with
    streaming, so it is final at once. After any other refusal a stream is asked once more
    without streaming, and that answer is final. Failures that may pass are not judged here.
    ``other_endpoint``: the next request goes to another endpoint, which may take what this
    one refused.
    """
    chain = []
    while error is not None and error not in chain:
        chain.append(error)
        error = error.__cause__
    failed = next((e for e in chain if getattr(e, "_praisonai_request_failed", None)), None)
    if failed is None or getattr(failed, "_praisonai_retries_spent", False):
        return False
    status = _extract_status_code(failed)
    if other_endpoint and (status in (400, 404, 422) or _is_missing_scope_error(failed)):
        return False
    if status in (401, 402, 403, 404):
        return re.search(r"\bstream", str(failed), re.IGNORECASE) is None
    return failed._praisonai_request_failed == "plain" and status in (400, 422)


def _unverified_stream_fallback_params(exc: BaseException, log, model: str, owner: object, params: Dict) -> Optional[Dict]:
    """The request ``params`` without streaming, or None when ``exc`` does not call for that."""
    plain = {**{k: v for k, v in params.items() if k != "stream_options"}, "stream": False}
    if not is_unverified_stream_error(exc):
        return plain if _refuses_to_stream(exc, params) else None
    seen = getattr(owner, "_unverified_stream_logged", None)
    if seen is None:
        seen = set()
        setattr(owner, "_unverified_stream_logged", seen)
    if model not in seen:
        seen.add(model)
        log.info("OpenAI organization is not verified for streaming on %s; falling back to non-streaming response. To enable streaming, verify at https://platform.openai.com/settings/organization/general", model)
    return plain


def _is_connection_refused(exc: BaseException, _depth: int = 0) -> bool:
    """True if nothing accepted the connection (``ConnectionRefusedError`` in the chain).

    An async connect to a name with several addresses (``localhost``: IPv6 and
    IPv4) reports an exception group; it counts when every attempt was refused.
    """
    seen = 0
    while exc is not None and seen < 8 and _depth < 4:
        if isinstance(exc, ConnectionRefusedError):
            return True
        # An error with a status code may be a server's answer (a proxy's 502
        # "connection refused") or a wrapper around a real refusal (litellm):
        # do not trust its text, keep walking to the cause.
        if getattr(exc, "status_code", None) is None and "connection refused" in str(exc).lower():
            return True
        group = getattr(exc, "exceptions", None)
        if isinstance(group, (list, tuple)) and group:
            return all(_is_connection_refused(e, _depth + 1) for e in group)
        exc, seen = exc.__cause__ or exc.__context__, seen + 1
    return False


# The request could not leave this host (DNS failure, no route): no provider saw
# it, so retrying for longer than the general budget is safe (#6636). Refused
# connections and mid-response resets are deliberately not listed here.
_UNREACHABLE_ERRNOS = frozenset({
    getattr(_errno, name) for name in ("ENETUNREACH", "EHOSTUNREACH", "ENETDOWN")
    if hasattr(_errno, name)
})
_UNREACHABLE_TEXT = re.compile(
    r"temporary failure in name resolution|name or service not known|"
    r"nodename nor servname|getaddrinfo failed|enotfound|eai_again|"
    r"network is unreachable|no route to host|enetunreach|ehostunreach",
    re.IGNORECASE,
)


def _is_unreachable(exc: BaseException, _depth: int = 0) -> bool:
    """True if the request failed before reaching any server (DNS / no route)."""
    seen = 0
    while exc is not None and seen < 8 and _depth < 4:
        if type(exc).__name__ == "gaierror":
            return True
        if isinstance(exc, OSError) and exc.errno in _UNREACHABLE_ERRNOS:
            return True
        # An error with a status code is a server's answer, except litellm's
        # APIConnectionError, which carries a synthetic 500.
        if (getattr(exc, "status_code", None) is None
                or type(exc).__name__ == "APIConnectionError") and _UNREACHABLE_TEXT.search(str(exc)):
            return True
        group = getattr(exc, "exceptions", None)
        if isinstance(group, (list, tuple)) and group:
            return all(_is_unreachable(e, _depth + 1) for e in group)
        exc, seen = exc.__cause__ or exc.__context__, seen + 1
    return False


_MODEL_UNAVAILABLE_CODES = frozenset({
    "model_not_found",
    "deploymentnotfound",
    "model_not_available",
})

_MODEL_UNAVAILABLE_PATTERNS = (
    re.compile(r"\b(?:model_not_found|deploymentnotfound|model\s+not\s+found|no\s+such\s+model)\b", re.IGNORECASE),
    re.compile(
        r"(?:^|[.!?:]\s+|\bthe\s+)model\b"
        r"(?:\s+(?:`[^`\r\n]+`|'[^'\r\n]+'|\"[^\"\r\n]+\"|"
        r"(?!(?:parameter|argument|field|option|property|setting)\b)[\w./:@+-]+))?"
        r"\s+(?:(?:is|was|has\s+been)\s+)?"
        r"(?:does\s+not\s+exist|not\s+found|not\s+available|unavailable|decommissioned|deprecated|retired)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bdo\s+not\s+have\s+access\s+to\s+(?:the\s+)?model\b", re.IGNORECASE),
)


_MAX_CAUSE_DEPTH = 5
_previous_model_error: ContextVar[Optional[BaseException]] = ContextVar(
    "previous_model_error", default=None
)


@contextmanager
def _model_fallback_attempt(previous_error: BaseException):
    """Exclude the handled failure from a recursive fallback's cause chain."""
    token = _previous_model_error.set(previous_error)
    try:
        yield
    finally:
        _previous_model_error.reset(token)


def _exception_chain(exc: BaseException):
    """Yield exception wrappers from the current model attempt."""
    previous_error = _previous_model_error.get()
    seen = set()
    while exc is not None and id(exc) not in seen and len(seen) < _MAX_CAUSE_DEPTH:
        seen.add(id(exc))
        yield exc
        if exc.__cause__ is not None:
            exc = exc.__cause__
        elif exc.__suppress_context__ or _extract_status_code(exc) or _model_unavailable_code(exc):
            # A provider response or an explicitly suppressed context ends the implicit chain.
            break
        else:
            exc = exc.__context__
        if exc is previous_error:
            break


def _model_unavailable_code(exc: BaseException):
    code = getattr(exc, "code", None)
    if not code:
        body = getattr(exc, "body", None)
        if isinstance(body, dict):
            err_obj = body.get("error")
            if isinstance(err_obj, dict):
                code = err_obj.get("code")
            if not code:
                code = body.get("code")
    return code


def _is_model_unavailable(exc: Exception, *, allow_text: bool) -> bool:
    """Prefer provider error codes and accept only specific availability wording.

    Follows wrapped causes because the LiteLLM route wraps provider errors
    (e.g. inside ``LLMResponseError``) before reaching the classifier.
    """
    for err in _exception_chain(exc):
        code = _model_unavailable_code(err)
        if code and str(code).strip().lower() in _MODEL_UNAVAILABLE_CODES:
            return True
    if not allow_text:
        return False
    return any(
        pattern.search(str(err))
        for err in _exception_chain(exc)
        for pattern in _MODEL_UNAVAILABLE_PATTERNS
    )


def classify_llm_error(
    exc: Exception,
    *,
    provider: str,
    model: str,
    prompt_tokens: int = 0,
    context_length: int = 0,
    retry_depth: int = 0,
) -> LLMErrorClassification:
    """
    Classify an LLM error and return structured recovery hints.
    
    This is the enhanced error classifier that provides explicit recovery routing
    beyond simple retry/no-retry decisions.
    
    Args:
        exc: The original exception from the LLM API call
        provider: LLM provider name (e.g., "openai", "anthropic", "azure")
        model: Model name (e.g., "gpt-4", "claude-3-sonnet")
        prompt_tokens: Current prompt token count
        context_length: Current context window usage
        retry_depth: Current retry attempt (0-based)
        
    Returns:
        LLMErrorClassification with specific recovery routing
    """
    from .retry_utils import jittered_backoff
    
    error_str = str(exc).lower()

    # A refused connection means no server is listening: retrying the same
    # endpoint only delays the error (P-2/G-12), so it is not retryable. A
    # fallback to another model is still allowed.
    if _is_connection_refused(exc) and not is_hook_failure(exc):
        return LLMErrorClassification(
            error_category="overloaded",
            is_retryable=False,
            should_compress_context=False,
            should_rotate_credential=False,
            should_fallback_model=True,
            backoff_seconds=0.0,
            user_message=f"Could not connect to {provider}: connection refused. Is the server running and the base URL right?",
        )

    # Use existing classification as base
    category = classify_error(exc)
    
    # Rate limit classification
    if category == ErrorCategory.RATE_LIMIT:
        retry_after = extract_retry_after(exc)
        if retry_after:
            from .retry_utils import calculate_backoff_with_retry_after
            backoff_time = calculate_backoff_with_retry_after(retry_after, retry_depth + 1)
        else:
            backoff_time = _calculate_rate_limit_backoff(error_str, provider, retry_depth + 1)
        
        return LLMErrorClassification(
            error_category="rate_limit",
            is_retryable=True,
            should_compress_context=False,
            should_rotate_credential=False,
            should_fallback_model=True,
            backoff_seconds=backoff_time,
            user_message=f"Rate limit exceeded for {provider}. Retrying with exponential backoff.",
        )
    
    # Context overflow classification  
    if category == ErrorCategory.CONTEXT_LIMIT:
        return LLMErrorClassification(
            error_category="context_overflow",
            is_retryable=True,
            should_compress_context=True,
            should_rotate_credential=False,
            should_fallback_model=False,
            backoff_seconds=0.0,
            user_message=f"Context window exceeded for {model}. Compressing context and retrying.",
        )
    
    # Some gateway auth responses refer to a specific model instead of the
    # credentials. Only a structured model code can override auth routing.
    model_unavailable = (
        category in (ErrorCategory.INVALID_REQUEST, ErrorCategory.AUTH, ErrorCategory.PERMANENT)
        and not isinstance(exc, BudgetExceededError)
        and not is_hook_failure(exc)
        and not _is_billing_error(exc)
        and _extract_status_code(exc) != 401
        and _is_model_unavailable(exc, allow_text=category != ErrorCategory.AUTH)
    )
    if model_unavailable or category == ErrorCategory.INVALID_REQUEST:
        return LLMErrorClassification(
            error_category="model_error",
            is_retryable=False,
            should_compress_context=False,
            should_rotate_credential=False,
            should_fallback_model=model_unavailable,
            backoff_seconds=0.0,
            user_message=(
                f"Model {model} is unavailable. Falling back to alternate model."
                if model_unavailable
                else f"Model {model} returned an error. Check your request parameters."
            ),
        )

    # Authentication/authorization errors
    if category == ErrorCategory.AUTH:
        return LLMErrorClassification(
            error_category="auth",
            is_retryable=False,  # Don't retry until credential rotation is implemented
            should_compress_context=False,
            should_rotate_credential=True,
            should_fallback_model=False,
            backoff_seconds=0.0,
            user_message=f"Authentication failed for {provider}. Check API credentials.",
        )
    
    # Transient service errors (map to overloaded category for consistency with issue)
    if category == ErrorCategory.TRANSIENT:
        return LLMErrorClassification(
            error_category="overloaded",
            is_retryable=True,
            should_compress_context=False,
            should_rotate_credential=False,
            should_fallback_model=True,
            backoff_seconds=_calculate_service_backoff(error_str, retry_depth + 1),
            user_message=f"Service {provider} temporarily unavailable. Falling back to alternate model.",
        )
    
    # Permanent errors
    if category == ErrorCategory.PERMANENT:
        return LLMErrorClassification(
            error_category="permanent",
            is_retryable=False,
            should_compress_context=False,
            should_rotate_credential=False,
            should_fallback_model=False,
            backoff_seconds=0.0,
            user_message="Permanent error occurred. Cannot retry.",
        )
    
    # This fallback should be unreachable since classify_error() always returns one of the 6 categories
    # But we keep it for safety in case of future enum additions
    return LLMErrorClassification(
        error_category="unknown",
        is_retryable=True,
        should_compress_context=False,
        should_rotate_credential=False,
        should_fallback_model=False,
        backoff_seconds=jittered_backoff(retry_depth + 1, base=2.0),
        user_message="Unknown error occurred. Retrying with backoff.",
    )


def _calculate_rate_limit_backoff(error_str: str, provider: str, retry_attempt: int = 1) -> float:
    """Calculate jittered backoff time for rate limits based on provider and attempt."""
    from .retry_utils import jittered_backoff
    
    # Provider-specific base delays
    if provider == "openai":
        base = 60.0  # OpenAI rate limits are typically per minute
    elif provider == "anthropic":
        base = 20.0  # Anthropic rate limits are often shorter
    elif provider == "azure":
        base = 45.0  # Azure varies by deployment
    else:
        base = 30.0  # Default backoff
    
    # Apply jittered exponential backoff
    return jittered_backoff(retry_attempt, base=base)


def _calculate_service_backoff(error_str: str, retry_attempt: int = 1) -> float:
    """Calculate jittered backoff time for service unavailable errors."""
    from .retry_utils import jittered_backoff
    
    # Look for any suggested retry time in error message
    retry_match = re.search(r'retry[:\s]+(\d+)', error_str)
    if retry_match:
        suggested_delay = min(float(retry_match.group(1)), 120.0)  # Cap at 2 minutes
        # Use the larger of suggested delay or jittered backoff
        jittered_delay = jittered_backoff(retry_attempt, base=15.0)
        return max(suggested_delay, jittered_delay)
    
    # Default jittered service unavailable backoff
    return jittered_backoff(retry_attempt, base=15.0)


# Mapping of HTTP status codes to error categories. Provider SDKs (openai,
# anthropic, litellm, httpx) expose the underlying status on the exception, so
# we classify by code first — this is stable across providers and does not
# depend on the wording of the message.
_STATUS_CODE_CATEGORIES: Dict[int, ErrorCategory] = {
    400: ErrorCategory.INVALID_REQUEST,
    401: ErrorCategory.AUTH,
    403: ErrorCategory.AUTH,
    404: ErrorCategory.INVALID_REQUEST,
    408: ErrorCategory.TRANSIENT,
    413: ErrorCategory.CONTEXT_LIMIT,
    422: ErrorCategory.INVALID_REQUEST,
    429: ErrorCategory.RATE_LIMIT,
    500: ErrorCategory.TRANSIENT,
    502: ErrorCategory.TRANSIENT,
    503: ErrorCategory.TRANSIENT,
    504: ErrorCategory.TRANSIENT,
    529: ErrorCategory.TRANSIENT,  # Anthropic "overloaded"
}

# Mapping of provider/stdlib exception class names to error categories. We match
# on the class name (and its base classes) so that we never need to import the
# provider SDKs at module load time (keeps the core lightweight and avoids hard
# dependencies), while still classifying by type rather than message substrings.
_EXCEPTION_NAME_CATEGORIES: Dict[str, ErrorCategory] = {
    # openai / anthropic SDK exception classes
    "ratelimiterror": ErrorCategory.RATE_LIMIT,
    "authenticationerror": ErrorCategory.AUTH,
    "permissiondeniederror": ErrorCategory.AUTH,
    "badrequesterror": ErrorCategory.INVALID_REQUEST,
    "notfounderror": ErrorCategory.INVALID_REQUEST,
    "unprocessableentityerror": ErrorCategory.INVALID_REQUEST,
    "conflicterror": ErrorCategory.TRANSIENT,
    "internalservererror": ErrorCategory.TRANSIENT,
    "apiconnectionerror": ErrorCategory.TRANSIENT,
    "apitimeouterror": ErrorCategory.TRANSIENT,
    "overloadederror": ErrorCategory.TRANSIENT,
    "servicunavailableerror": ErrorCategory.TRANSIENT,
    "serviceunavailableerror": ErrorCategory.TRANSIENT,
    "contextwindowexceedederror": ErrorCategory.CONTEXT_LIMIT,
    # litellm exception classes
    "contentpolicyviolationerror": ErrorCategory.INVALID_REQUEST,
    # Budget exhaustion is a billing state, not a temporary rate limit — it must
    # surface immediately rather than being retried under the rate-limit policy.
    "budgetexceedederror": ErrorCategory.PERMANENT,
    # stdlib / httpx
    "timeouterror": ErrorCategory.TRANSIENT,
    "connectionerror": ErrorCategory.TRANSIENT,
    "connecterror": ErrorCategory.TRANSIENT,
    "connecttimeout": ErrorCategory.TRANSIENT,
    "readtimeout": ErrorCategory.TRANSIENT,
}


# An error that arrives inside a stream has no HTTP status, only the provider's own code.
_PROVIDER_CODE_CATEGORIES: Dict[str, ErrorCategory] = {
    "server_error": ErrorCategory.TRANSIENT,
    "overloaded_error": ErrorCategory.TRANSIENT,
    "rate_limit_exceeded": ErrorCategory.RATE_LIMIT,
    "rate_limit_error": ErrorCategory.RATE_LIMIT,
}


def _extract_status_code(error: Exception) -> Optional[int]:
    """Extract an HTTP status code from a provider exception, if present.

    Provider SDKs surface the status code in different attributes; we probe the
    common ones (``status_code``, ``code``, ``http_status``) and the nested
    ``response`` object without importing any provider SDK.
    """
    for attr in ("status_code", "http_status", "status"):
        value = getattr(error, attr, None)
        if isinstance(value, int) and 100 <= value <= 599:
            return value
    # ``code`` may be an int status or a string error code — only accept ints
    code = getattr(error, "code", None)
    if isinstance(code, int) and 100 <= code <= 599:
        return code
    # httpx-style: exception carries a ``response`` with ``status_code``
    response = getattr(error, "response", None)
    if response is not None:
        status = getattr(response, "status_code", None)
        if isinstance(status, int) and 100 <= status <= 599:
            return status
    return None


def _is_fatal_model_error(error: BaseException) -> bool:
    """True when ``error`` means the model doesn't exist (404 / model not found).

    Such an error fails the same way on every call, so it must reach the caller
    instead of being turned into a ``None`` reply (#5956). Other invalid
    requests, auth, rate-limit and transient errors keep today's behaviour.
    """
    from ..errors import LLMError
    if isinstance(error, LLMError) and not error.is_retryable and error.error_category == "model_not_found":
        return True
    if _extract_status_code(error) == 404 or any(
        cls.__name__ == "NotFoundError" for cls in type(error).__mro__
    ):
        return True
    # LLM.get_response wraps provider errors (``raise LLMResponseError(...) from e``)
    return error.__cause__ is not None and _is_fatal_model_error(error.__cause__)


# Status codes that some providers overload to encode a more specific
# condition (e.g. OpenAI returns ``context_length_exceeded`` as an HTTP 400).
# For these we let the message text refine the classification before falling
# back to the generic bucket, so context overflow still triggers compression
# and auth failures are not retried as invalid requests.
_AMBIGUOUS_STATUS_CODES = frozenset({400})

# Provider error codes for an unfunded / disabled account (OpenAI-style).
_BILLING_CODES = frozenset({
    "insufficient_quota", "billing_not_active", "billing_hard_limit_reached",
    "credit_balance_exhausted",
})


def _has_billing_code(*values: object) -> bool:
    return any(isinstance(value, str) and value.lower() in _BILLING_CODES for value in values)


def _is_billing_error(error: BaseException) -> bool:
    """True when the provider's structured error code says the account cannot pay."""
    return _has_billing_code(getattr(error, "code", None), getattr(error, "type", None))


def _is_billing_response(response) -> bool:
    """:func:`_is_billing_error` for an HTTP response whose body has been read; False if it is not JSON."""
    if response.status_code < 400:
        return False
    try:
        body = response.json()
    except (ValueError, RuntimeError):  # RuntimeError: not read yet, or nested too deep
        return False
    error = body.get("error", body) if isinstance(body, dict) else None  # as the SDK reads it
    return isinstance(error, dict) and _has_billing_code(error.get("code"), error.get("type"))


def _is_missing_scope_error(error: BaseException) -> bool:
    """True when OpenAI accepted the key but its permissions leave out this endpoint.

    The answer is a 401 whose code is ``missing_scope`` or, just as often, null,
    so its fixed wording counts too: "You have insufficient permissions for this
    operation. Missing scopes: api.responses.write."
    """
    code, message = getattr(error, "code", None), str(error).lower()
    if code == "invalid_api_key" or "invalid_api_key" in message:
        return False
    return (code == "missing_scope" or "missing scopes:" in message
            or "insufficient permissions for this operation" in message)


def _refine_ambiguous_category(error: Exception) -> Optional[ErrorCategory]:
    """Refine a broad status code using message signals (context/auth only)."""
    error_text = f"{type(error).__name__} {error}".lower()
    for category in (ErrorCategory.CONTEXT_LIMIT, ErrorCategory.AUTH):
        for pattern in _ERROR_PATTERNS[category]:
            if re.search(pattern, error_text, re.IGNORECASE):
                return category
    return None


def _classify_by_type_and_code(error: Exception) -> Optional[ErrorCategory]:
    """Classify an error by exception type and HTTP status code.

    Returns ``None`` when neither the exception class hierarchy nor a status
    code yields a match, so the caller can fall back to message matching.
    """
    # 0. Exhausted credit arrives as a 429 but never succeeds on retry; the
    #    provider's structured error code says so (not the message text).
    if _is_billing_error(error):
        return ErrorCategory.PERMANENT

    # 1. HTTP status code is the most stable signal across providers.
    status_code = _extract_status_code(error)
    if status_code is not None and status_code in _STATUS_CODE_CATEGORIES:
        # Some providers overload broad codes (e.g. 400) to encode context
        # overflow or auth failures — refine those before returning the bucket.
        if status_code in _AMBIGUOUS_STATUS_CODES:
            refined = _refine_ambiguous_category(error)
            if refined is not None:
                return refined
        return _STATUS_CODE_CATEGORIES[status_code]

    # 2. Exception class name (walking the MRO to catch provider subclasses).
    for cls in type(error).__mro__:
        name = cls.__name__.lower()
        if name in _EXCEPTION_NAME_CATEGORIES:
            return _EXCEPTION_NAME_CATEGORIES[name]

    # 3. The provider's code of an error without a status.
    for value in (getattr(error, "code", None), getattr(error, "type", None)):
        if isinstance(value, str) and value.lower() in _PROVIDER_CODE_CATEGORIES:
            return _PROVIDER_CODE_CATEGORIES[value.lower()]

    return None


def classify_error(error: Exception) -> ErrorCategory:
    """Classify an error into a category for intelligent handling.

    Classification prefers stable signals — exception type and HTTP status
    code (including provider error codes) — and only falls back to matching the
    message text when the type/code are unknown. This makes classification
    reliable across providers (e.g. a 429 rate limit whose message does not
    contain the word "rate" is still classified correctly).

    Args:
        error: Exception to classify
        
    Returns:
        ErrorCategory indicating how the error should be handled
        
    Examples:
        >>> classify_error(Exception("Rate limit exceeded"))
        ErrorCategory.RATE_LIMIT
        >>> classify_error(Exception("Context length 8192 exceeded"))  
        ErrorCategory.CONTEXT_LIMIT
        >>> classify_error(Exception("Invalid API key"))
        ErrorCategory.AUTH
    """
    if is_hook_failure(error):
        return ErrorCategory.PERMANENT
    # 1. Classify by exception type / status code first (stable across providers).
    typed = _classify_by_type_and_code(error)
    if typed is not None:
        return typed
    if _is_unreachable(error):
        return ErrorCategory.TRANSIENT

    # 2. Fall back to message/regex matching for plain/unknown exceptions.
    # Structured SDK errors append run and agent IDs to their display string.
    # Digits in those IDs are not provider status codes.
    from ..errors import PraisonAIError

    message = getattr(error, "message", None) if isinstance(error, PraisonAIError) else None
    if isinstance(message, str):
        message = f"[{error.error_category}] {message}"
    else:
        message = str(error)
    error_text = f"{type(error).__name__} {message}".lower()
    
    # Check each category's patterns
    for category, patterns in _ERROR_PATTERNS.items():
        for pattern in patterns:
            if re.search(pattern, error_text, re.IGNORECASE):
                return category
    
    # Default to permanent for unknown errors
    return ErrorCategory.PERMANENT


def should_retry(category: ErrorCategory) -> bool:
    """Determine if an error category should be retried.
    
    Args:
        category: Error category from classify_error()
        
    Returns:
        True if the error type should be retried
    """
    return category in {
        ErrorCategory.RATE_LIMIT,
        ErrorCategory.CONTEXT_LIMIT,  # Could retry with compression
        ErrorCategory.TRANSIENT,
    }


# Signals that a transient failure happened AFTER the request was dispatched, so
# the provider may already have produced output (and any side-effecting tool
# calls in that turn may already have run). Replaying such a call is unsafe: it
# risks double-executing the turn. Read timeouts, connection resets and
# incomplete/streaming reads all occur once bytes have been sent.
_REPLAY_UNSAFE_EXCEPTION_NAMES = frozenset({
    "readtimeout",              # httpx.ReadTimeout / requests ReadTimeout
    "readtimeouterror",         # urllib3 ReadTimeoutError
    "connectionreseterror",     # stdlib socket reset mid-response
    "chunkedencodingerror",     # response body truncated after dispatch
    "incompleteread",           # http.client partial read after dispatch
    "remoteprotocolerror",      # httpx: peer closed connection mid-response
    "protocolerror",            # urllib3 protocol error mid-response
    "apitimeouterror",          # provider SDK request timeout (post-send)
})

# Signals that a transient failure happened BEFORE the request was dispatched,
# so the provider provably did not process it — safe to replay automatically.
# ``sslerror`` is deliberately NOT listed here: the stdlib ``ssl.SSLError`` is
# also raised for mid-response failures (e.g. "SSL connection reset by peer"),
# so a bare SSLError class is not proof of a pre-dispatch failure. It is treated
# as safe only when the message carries an explicit pre-dispatch TLS signal
# (handshake / certificate verification) and no post-dispatch signal — see below.
_REPLAY_SAFE_EXCEPTION_NAMES = frozenset({
    "connecttimeout",           # TCP connect never completed
    "connecttimeouterror",      # urllib3 connect timeout
    "connectionrefusederror",   # nothing accepted the connection
    "connecterror",             # httpx connect error (pre-dispatch)
    "newconnectionerror",       # urllib3: connection never established
    "gaierror",                 # DNS resolution failure
    "sslcertverificationerror", # certificate verification fails before dispatch
})

_REPLAY_UNSAFE_MESSAGE_PATTERNS = (
    r"read.?timed?.?out",
    r"read.?timeout",
    r"connection.?reset",
    r"reset.?by.?peer",
    r"peer.?closed",
    r"incomplete.?read",
    r"chunked",
    r"response.?ended.?prematurely",
    r"server.?disconnected",
)

# Phase-specific pre-dispatch signals. The TLS handshake and certificate
# verification both complete *before* any request byte is written, so a failure
# naming either phase is pre-dispatch even when it also mentions a reset or
# disconnect (e.g. "connection reset by peer during TLS handshake"). These win
# over the generic post-dispatch patterns below, which otherwise match the bare
# "reset"/"disconnect" token. Kept deliberately narrow — only phases that are
# provably pre-request — so a true mid-response reset stays replay-unsafe.
_REPLAY_SAFE_PHASE_PATTERNS = (
    r"handshake",
    r"certificate.?verif",
    r"certificate.?verify.?failed",
    r"cert.?verif",
)

# Explicit pre-dispatch signals. These establish that the request never reached
# the provider (connect never completed, TLS handshake/certificate failed) and
# therefore win even over a generic transport label. A bare "tls"/"ssl" token is
# intentionally excluded: a transport label alone does not prove pre-dispatch
# failure, and matching it would mask a post-dispatch read/reset signal.
_REPLAY_SAFE_MESSAGE_PATTERNS = (
    r"connect.?timed?.?out",
    r"connection.?timed?.?out",
    r"connection.?refused",
    r"name.?resolution",
    r"failed.?to.?resolve",
    r"getaddrinfo",
) + _REPLAY_SAFE_PHASE_PATTERNS


def is_replay_unsafe(error: Exception) -> bool:
    """Return True if replaying the request could double-execute the turn.

    Distinguishes *pre-dispatch* failures (the request provably never reached
    the provider — DNS/connect failures, TLS handshake and certificate
    verification failures) which are safe to replay, from *post-dispatch*
    failures (read timeout, connection reset mid-response) where the provider
    may already have produced output and any side-effecting tool calls may
    already have run. Post-dispatch failures are replay-unsafe.

    A generic TLS/SSL transport label does NOT establish a pre-dispatch failure:
    ``ssl.SSLError`` is raised both for handshake failures (pre-dispatch) and for
    mid-response read/reset failures (post-dispatch). So an explicit post-dispatch
    signal (read timeout, connection reset) always wins over the transport label,
    while explicit connect-timeout, TLS handshake and certificate-verification
    signals remain safe.

    A *phase-specific* pre-dispatch signal (TLS handshake, certificate
    verification) is the one exception that wins over a post-dispatch token: both
    phases complete before any request byte is written, so a reset or disconnect
    *during the handshake* (e.g. "connection reset by peer during TLS handshake")
    is pre-dispatch and safe to replay, not a mid-response failure.

    Defaults to ``False`` (safe/retryable) for ambiguous transient errors so
    existing auto-retry behaviour is preserved unless a post-dispatch signal is
    present. Callers should only block the retry when the turn is side-effecting.
    """
    error_text = f"{type(error).__name__} {error}".lower()

    # 1. A phase-specific pre-dispatch signal (TLS handshake / certificate
    #    verification) wins first: these phases finish before any request byte is
    #    sent, so a reset/disconnect naming the handshake is pre-dispatch and
    #    safe to replay — it must not be masked by the post-dispatch patterns.
    for pattern in _REPLAY_SAFE_PHASE_PATTERNS:
        if re.search(pattern, error_text):
            return False

    # 2. An explicit post-dispatch signal in the message wins next — even when
    #    the error is an SSLError or carries a generic TLS/SSL label. A read
    #    timeout or connection reset means bytes were already on the wire.
    for pattern in _REPLAY_UNSAFE_MESSAGE_PATTERNS:
        if re.search(pattern, error_text):
            return True

    # 3. Exception type (walk the MRO to catch provider subclasses) — stable, and
    #    checked only after ruling out a post-dispatch message signal above so a
    #    mid-response SSLError is not misclassified as a pre-dispatch handshake.
    for cls in type(error).__mro__:
        name = cls.__name__.lower()
        if name in _REPLAY_SAFE_EXCEPTION_NAMES:
            return False
        if name in _REPLAY_UNSAFE_EXCEPTION_NAMES:
            return True

    # 4. Explicit pre-dispatch message signals (connect timeout, handshake,
    #    certificate verification) establish the request never reached the
    #    provider — safe to replay.
    for pattern in _REPLAY_SAFE_MESSAGE_PATTERNS:
        if re.search(pattern, error_text):
            return False

    return False


def is_replay_unsafe_chain(error: BaseException) -> bool:
    """Like :func:`is_replay_unsafe` but also inspects the exception cause chain.

    A streaming attempt often re-raises a post-dispatch failure wrapped in a
    generic exception (``raise Exception(...) from read_timeout``), so the
    replay-unsafe signal lives on ``__cause__``/``__context__`` rather than the
    outermost exception. Returning ``True`` when *any* link in the chain is
    replay-unsafe keeps a wrapped read timeout from being silently replayed by a
    higher-level fallback. A pre-dispatch (replay-safe) link does not override an
    unsafe one found elsewhere in the chain; the chain is unsafe if any link is.
    """
    seen: set = set()
    current: Optional[BaseException] = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if is_replay_unsafe(current):
            return True
        current = current.__cause__ or current.__context__
    return False


def get_retry_delay(category: ErrorCategory, attempt: int = 1, base_delay: float = 1.0) -> float:
    """Get the appropriate delay before retrying based on error category.
    
    Uses full jitter to prevent thundering herd problems in multi-agent setups
    where multiple agents hit rate limits simultaneously.
    
    Args:
        category: Error category
        attempt: Current attempt number (1-based)
        base_delay: Base delay in seconds
        
    Returns:
        Delay in seconds, or 0 if should not retry
        
    Examples:
        >>> # With jitter, these will return random values in range:
        >>> get_retry_delay(ErrorCategory.RATE_LIMIT, attempt=1)  # 0.0 to 3.0
        >>> get_retry_delay(ErrorCategory.TRANSIENT, attempt=3)   # 0.0 to 8.0
        >>> get_retry_delay(ErrorCategory.AUTH, attempt=1)        # Always 0
    """
    attempt = max(1, attempt)

    if not should_retry(category):
        return 0
    
    if category == ErrorCategory.RATE_LIMIT:
        # Exponential backoff with equal jitter for rate limits (minimum floor to prevent instant retries)
        max_delay = min(base_delay * (3 ** attempt), 60.0)
        return base_delay + random.uniform(0, max_delay - base_delay)
    
    elif category == ErrorCategory.CONTEXT_LIMIT:
        # Short delay for context limits (no jitter needed - not a contention issue)
        return base_delay * 0.5
    
    elif category == ErrorCategory.TRANSIENT:
        # Exponential backoff with equal jitter for transient errors (minimum floor to prevent instant retries)
        max_delay = min(base_delay * (2 ** attempt), 30.0)
        return base_delay + random.uniform(0, max_delay - base_delay)
    
    return 0


def _retry_after_http_date_delay(value: str) -> Optional[float]:
    """Return seconds until an HTTP-date ``Retry-After`` value, else ``None``.

    RFC 7231 allows ``Retry-After`` to be either delta-seconds or an absolute
    HTTP-date. Delta-seconds is handled by the caller; this parses the date
    form using the stdlib (no new dependency) and returns the non-negative
    delay from now. A value in the past or unparseable yields ``None`` so the
    caller falls through to its other signals.
    """
    try:
        from email.utils import parsedate_to_datetime
    except Exception:  # pragma: no cover - stdlib always present
        return None
    try:
        when = parsedate_to_datetime(value.strip())
    except (TypeError, ValueError, OverflowError):
        return None
    if when is None:
        return None
    import time as _time
    from datetime import timezone

    # An HTTP-date is UTC; a naive parse result is treated as UTC per the RFC.
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    delay = when.timestamp() - _time.time()
    return delay if delay > 0 else None


def extract_retry_after(
    error: Exception, cap_seconds: float = 300.0,
) -> Optional[float]:
    """Extract Retry-After header value from rate limit errors.

    Args:
        error: Exception potentially containing Retry-After info
        cap_seconds: Upper bound applied to the parsed value. Defaults to 300s
            (5 minutes) for in-tick backoff callers. A scheduler *hold* passes a
            larger cap so a job can be parked past a long provider reset window
            (e.g. an hourly quota) instead of re-firing every tick — capping at
            5 minutes there would defeat the park.

    Returns:
        Delay in seconds if found, None otherwise
    """
    # 1. Prefer the structured Retry-After header from the provider response.
    #    Provider SDKs (openai/anthropic/httpx) expose ``response.headers``.
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None) or getattr(error, "headers", None)
    if headers is not None:
        try:
            retry_after = headers.get("retry-after") or headers.get("Retry-After")
        except (AttributeError, TypeError):
            retry_after = None
        try:
            seconds = float(headers.get("retry-after-ms")) / 1000  # OpenAI's, and more exact
            if math.isfinite(seconds) and seconds >= 0:
                retry_after = seconds
        except (AttributeError, TypeError, ValueError):
            pass
        if retry_after is not None:
            try:
                delay = float(retry_after)
                if math.isfinite(delay) and delay >= 0:
                    return min(delay, cap_seconds)
            except (ValueError, TypeError):
                # Not a plain delta-seconds value — RFC 7231 also permits an
                # HTTP-date. Parse it so a provider that sends an absolute reset
                # instant still yields a usable delay (else a long quota window
                # would leave the job un-parked). A past/unparseable date yields
                # no delay and falls through to the other signals.
                delay = _retry_after_http_date_delay(str(retry_after))
                if delay is not None:
                    return min(delay, cap_seconds)

    # 2. Some SDKs expose a numeric ``retry_after`` attribute directly.
    retry_after_attr = getattr(error, "retry_after", None)
    if isinstance(retry_after_attr, (int, float)):
        try:
            delay = float(retry_after_attr)
        except OverflowError:
            delay = float("inf")
        if math.isfinite(delay) and delay >= 0:
            return min(delay, cap_seconds)

    error_str = str(error)
    
    # 3. Fall back to parsing common Retry-After patterns from the message.
    #    Capture the full signed token so a negative hint (e.g. "-3600 seconds")
    #    is rejected by the finite/non-negative check below instead of being
    #    silently read as a positive delay. Match a whole numeric token so
    #    leading-dot fractions, exponents and malformed suffixes cannot be
    #    mistaken for an unrelated positive integer.
    # A period may terminate a sentence, but may not split an embedded token.
    number = (
        r"(?<![\w.+-])([+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?)"
        r"(?![\deE+-]|\.(?!\s|$|[\"')\]}])|\.\s*(?:seconds?|s)\b)"
    )
    patterns = [
        # Quoted duration values must close immediately after the unit.
        r'"?retryDelay"?\s*:\s*"' + number + r's"',
        r'"?retryDelay"?\s*:\s*' + number + r's(?=$|[\s,;}\]])',
        r"try again in\s+" + number,
        r"retry.?after[:\s]+" + number,
        r"retry[:\s]+" + number,
        r"wait[:\s]+" + number,
        number + r"\s*second",
    ]
    
    for pattern in patterns:
        # Invalid earlier hints must not hide a later valid hint of this form.
        for match in re.finditer(pattern, error_str, re.IGNORECASE):
            try:
                delay = float(match.group(1))
                if math.isfinite(delay) and delay >= 0:
                    return min(delay, cap_seconds)
            except (ValueError, IndexError):
                continue
    
    return None


def get_error_context(error: Exception) -> Dict[str, str]:
    """Extract structured context from an error for logging/debugging.
    
    Args:
        error: Exception to analyze
        
    Returns:
        Dictionary with error context information
    """
    category = classify_error(error)
    
    context = {
        "error_type": type(error).__name__,
        "category": category.value,
        "should_retry": str(should_retry(category)),
        "message": str(error)[:500],  # Truncate long messages
    }
    
    # Add category-specific context
    if category == ErrorCategory.RATE_LIMIT:
        retry_after = extract_retry_after(error)
        if retry_after:
            context["retry_after"] = str(retry_after)
    
    elif category == ErrorCategory.CONTEXT_LIMIT:
        context["suggestion"] = "Try reducing input size or enabling compression"
        
    elif category == ErrorCategory.AUTH:
        context["suggestion"] = "Check API key configuration"
    
    elif category == ErrorCategory.INVALID_REQUEST:
        context["suggestion"] = "Review request parameters"
        
    return context
