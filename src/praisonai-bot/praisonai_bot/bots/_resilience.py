"""
Resilience utilities for PraisonAI bots.

Provides exponential backoff, recoverable error detection,
and connection monitoring primitives.
"""

from __future__ import annotations

import asyncio
import logging
import random
import re
import socket
import time
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, AsyncIterator, Awaitable, Callable, List, Optional, Sequence, Set

logger = logging.getLogger(__name__)
_outbox_managed_send = ContextVar("outbox_managed_send", default=False)
# A send from the outbox does not sit out a longer platform wait: the outbox can.
_MAX_OUTBOX_WAIT = 120.0


@dataclass
class BackoffPolicy:
    """Exponential backoff configuration.
    
    Attributes:
        initial_ms: Initial delay in milliseconds
        max_ms: Maximum delay in milliseconds
        factor: Multiplicative factor per attempt
        jitter: Random jitter fraction (0.0 - 1.0)
        max_attempts: Max retry attempts (0 = unlimited)
    """
    
    initial_ms: float = 2000.0
    max_ms: float = 30000.0
    factor: float = 1.8
    jitter: float = 0.25
    max_attempts: int = 0


# Default policies
TELEGRAM_BACKOFF = BackoffPolicy(initial_ms=2000, max_ms=30000, factor=1.8, jitter=0.25)
DISCORD_BACKOFF = BackoffPolicy(initial_ms=3000, max_ms=60000, factor=2.0, jitter=0.2)
SLACK_BACKOFF = BackoffPolicy(initial_ms=2000, max_ms=30000, factor=1.5, jitter=0.3)
WHATSAPP_BACKOFF = BackoffPolicy(initial_ms=5000, max_ms=60000, factor=2.0, jitter=0.2)


def compute_backoff(policy: BackoffPolicy, attempt: int) -> float:
    """Compute delay for a given attempt number.
    
    Args:
        policy: Backoff configuration
        attempt: Attempt number (1-based)
        
    Returns:
        Delay in seconds
    """
    base_ms = policy.initial_ms * (policy.factor ** (attempt - 1))
    capped_ms = min(base_ms, policy.max_ms)
    
    if policy.jitter > 0:
        jitter_range = capped_ms * policy.jitter
        capped_ms += random.uniform(-jitter_range, jitter_range)
    
    return max(0, capped_ms / 1000.0)


# Common recoverable error patterns across platforms
_RECOVERABLE_PATTERNS: Set[str] = {
    "timeout",
    "timed out",
    "connection reset",
    "connection refused",
    "connection aborted",
    "network unreachable",
    "network is unreachable",
    "temporary failure",
    "service unavailable",
    "bad gateway",
    "gateway timeout",
    "too many requests",
    "rate limit",
    "rate_limited",
    "internal server error",
    "server error",
    "eof occurred",
    "broken pipe",
    "reset by peer",
    "name resolution",
    "dns resolution",
    "ssl",
    "certificate",
    "transientdeliveryerror",
}

# Telegram-specific patterns
_TELEGRAM_RECOVERABLE: Set[str] = {
    "getupdates",
    "conflict",
    "terminated by other",
    "restart",
    "flood",
    "retry after",
    "webhook",
}

# Auth/credential rejection patterns. A token that is revoked, rotated, wrong,
# or expired is NOT transient (retrying an invalid token forever is pointless)
# and NOT a generic fatal (it self-heals the moment the credential is fixed).
# It is its own first-class outcome so the gateway can surface it as a
# redacted, operator-actionable degraded state and auto-recover on repair.
_CREDENTIAL_PATTERNS: Set[str] = {
    "unauthorized",
    "invalid token",
    "invalid_auth",
    "token_revoked",
    "token revoked",
    "not_authed",
    "authentication failed",
    "authentication error",
    "invalid credentials",
    "invalid api key",
    "invalid_api_key",
    "expired token",
    "token expired",
    "access token is invalid",
    "unauthenticated",
}


def _parse_http_date_seconds(value: str) -> Optional[float]:
    """Parse an HTTP-date Retry-After value into seconds from now.

    Returns None if the value is not a parseable HTTP-date.
    """
    try:
        from email.utils import parsedate_to_datetime
        from datetime import datetime, timezone

        dt = parsedate_to_datetime(value)
        if dt is None:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        return max(0.0, delta)
    except Exception:
        return None


def server_retry_after(err: BaseException) -> Optional[float]:
    """Extract a server-mandated wait (seconds) from an error/response.

    Honours explicit throttle signals instead of guessing with backoff:
      * Telegram: ``parameters.retry_after`` (or ``retry_after``) on a 429.
      * HTTP channels (Slack/Discord/WhatsApp): ``Retry-After`` header,
        as integer seconds or an HTTP-date.
      * Text fallback: "retry after <n>" / "retry_after: <n>" in the message.

    Args:
        err: The exception raised by an outbound send.

    Returns:
        The mandated wait in seconds, or None when no hint is present.
    """
    if err is None or getattr(err, "_no_retry", False) or _is_partial_delivery(err):
        return None

    # 1) Telegram-style: parameters.retry_after (python-telegram-bot exposes
    #    `retry_after` directly; raw API returns parameters={"retry_after": N}).
    for attr in ("retry_after",):
        val = getattr(err, attr, None)
        if isinstance(val, (int, float)) and val >= 0:
            return float(val)

    params = getattr(err, "parameters", None)
    if isinstance(params, dict):
        val = params.get("retry_after")
        if isinstance(val, (int, float)) and val >= 0:
            return float(val)

    # 2) HTTP Retry-After header from a variety of response shapes.
    headers = None
    for holder in (err, getattr(err, "response", None), getattr(err, "resp", None)):
        if holder is None:
            continue
        h = getattr(holder, "headers", None)
        if h is not None:
            headers = h
            break

    if headers is not None:
        try:
            getter = getattr(headers, "get", None)
            raw = getter("Retry-After") if callable(getter) else None
            if raw is None and callable(getter):
                raw = getter("retry-after")
        except Exception:
            raw = None
        if raw is not None:
            raw_str = str(raw).strip()
            try:
                secs = float(raw_str)
                if secs >= 0:
                    return secs
            except (TypeError, ValueError):
                parsed = _parse_http_date_seconds(raw_str)
                if parsed is not None:
                    return parsed

    # 3) Text fallback: parse "retry after 30" / "retry_after: 30" from message.
    msg = str(err)
    match = re.search(r"retry[\s_-]?after[:\s]+(\d+(?:\.\d+)?)", msg, re.IGNORECASE)
    if match:
        try:
            return float(match.group(1))
        except (TypeError, ValueError):
            return None

    return None


def is_recoverable_error(err: BaseException, platform: str = "") -> bool:
    """Check if an error is likely transient/recoverable.
    
    Args:
        err: The exception to check
        platform: Optional platform name for platform-specific checks
        
    Returns:
        True if the error is likely transient
    """
    if getattr(err, "_no_retry", False) or _is_partial_delivery(err):
        return False

    msg = str(err).lower()
    err_type = type(err).__name__.lower()
    
    # Check common patterns
    for pattern in _RECOVERABLE_PATTERNS:
        if pattern in msg or pattern in err_type:
            return True
    
    # Platform-specific checks
    if platform == "telegram":
        try:
            from telegram.error import NetworkError
        except ImportError:
            pass  # Telegram remains an optional dependency for other adapters.
        else:
            if isinstance(err, NetworkError):
                return True
        for pattern in _TELEGRAM_RECOVERABLE:
            if pattern in msg:
                return True
        # HTTP 409 = getUpdates conflict (another bot instance)
        if hasattr(err, 'error_code') and getattr(err, 'error_code', None) == 409:
            return True
    
    # Check for common HTTP status codes
    status = getattr(err, 'status', None) or getattr(err, 'status_code', None)
    if isinstance(status, int) and status in (408, 429, 500, 502, 503, 504):
        return True
    
    # asyncio timeouts
    if isinstance(err, (asyncio.TimeoutError, TimeoutError, ConnectionError, OSError)):
        return True
    
    return False


def is_credential_error(err: BaseException, platform: str = "") -> bool:
    """Check if an error is an auth/credential rejection (revoked/expired token).

    A runtime 401/403 (or the platform text equivalent — "Unauthorized",
    "invalid token", Slack's ``invalid_auth``/``token_revoked``) means the
    channel's credential is invalid *right now*. This is a distinct outcome from
    both transient/recoverable errors (network blips, 5xx, rate limits) and
    generic fatal errors: it should stop the pointless reconnect loop against a
    known-bad credential and surface as a redacted, operator-actionable degraded
    state that auto-recovers when the credential is repaired.

    Args:
        err: The exception to classify.
        platform: Optional platform name (reserved for platform-specific tuning).

    Returns:
        True if the error signals an invalid/rejected credential.
    """
    if err is None:
        return False

    # HTTP 401 Unauthorized / 403 Forbidden are the canonical auth-rejection
    # status codes across platforms (Telegram exposes ``error_code``).
    status = getattr(err, "status", None)
    if status is None:
        status = getattr(err, "status_code", None)
    if status is None:
        status = getattr(err, "error_code", None)
    if isinstance(status, int) and status in (401, 403):
        return True

    msg = str(err).lower()
    for pattern in _CREDENTIAL_PATTERNS:
        if pattern in msg:
            return True

    return False


# Patterns that confirm a *whole target* is permanently unreachable: the bot
# was kicked/blocked, the chat/group/channel no longer exists. These differ from
# transient errors (handled by is_recoverable_error) and from thread-/message-
# level 404s (deleting one message must NOT condemn the whole channel).
_PERMANENT_TARGET_PATTERNS: Set[str] = {
    "forbidden",
    "bot was kicked",
    "bot was blocked",
    "user is deactivated",
    "chat not found",
    "channel not found",
    "group chat was deleted",
    "the group chat was deleted",
    "bot is not a member",
    "not enough rights",
    "have no rights to send",
    "need administrator rights",
    "peer_id_invalid",
    "account_not_found",
    "channel_archived",
    "is_archived",
    "blocked by the user",
}

# Substrings that indicate a 404 is scoped to a *message/thread*, not the whole
# target, so it stays on the retry path instead of condemning the channel.
_THREAD_SCOPED_NOT_FOUND: Set[str] = {
    "message to edit not found",
    "message not found",
    "message to delete not found",
    "message_id_invalid",
    "thread not found",
    "unknown message",
    "reply not found",
    "message can't be edited",
}


def classify_send_failure(err: BaseException, platform: str = "") -> Optional[str]:
    """Classify a send failure into the core :class:`SendErrorKind` value.

    Delegates to the shared, status-code-aware core classifier
    (:func:`praisonaiagents.bots.classify_send_error`) so the whole gateway —
    core retry loop, delivery router, dead-target registry — shares one
    taxonomy instead of divergent English substring sets. Returns the
    ``SendErrorKind`` *value* (a plain string such as ``"forbidden"`` or
    ``"target_not_found"``) so the dead-target registry can record the failure
    by kind rather than by an opaque, English-only ``str(exc)`` reason.

    When core returns ``"unknown"`` (its deliberately narrow, cross-platform
    text set) but this layer's broader :func:`is_permanent_target_failure`
    predicate recognises the error as a confirmed whole-target death (e.g.
    "bot is not a member", "need administrator rights", "channel_archived"),
    the kind is upgraded to ``"forbidden"`` so persisted dead-target diagnostics
    read as ``forbidden: …`` instead of the misleading ``unknown: …``.

    Returns None only when core is too old to provide the classifier, letting
    callers fall back to :func:`is_permanent_target_failure`.
    """
    try:
        from praisonaiagents.bots import classify_send_error
    except Exception:  # pragma: no cover - core predates the taxonomy
        return None
    result = classify_send_error(err)
    kind = getattr(result, "error_kind", None)
    if kind is None:
        return None
    value = getattr(kind, "value", str(kind))
    # Reconcile with this layer's broader permanent-target knowledge: core's
    # generic text set is narrower by design, so a confirmed permanent failure
    # it could not name would otherwise be persisted as an unhelpful "unknown".
    if value == "unknown" and is_permanent_target_failure(err, platform):
        return "forbidden"
    return value


def is_permanent_target_failure(err: BaseException, platform: str = "") -> bool:
    """Check if an error means a whole delivery target is permanently dead.

    Returns True only for *confirmed permanent* whole-target failures — the bot
    was kicked/blocked, or the chat/channel no longer exists (typically HTTP
    ``403`` or a ``404`` "chat not found"). Such targets should be suppressed by
    a :class:`~praisonai.bots._dead_targets.DeadTargetRegistry` until a later
    send succeeds and self-heals them.

    Transient errors (5xx, 429, timeouts) and thread-/message-level 404s are
    *not* permanent and return False so they stay on the retry/backoff path.

    Args:
        err: The exception raised by an outbound send.
        platform: Optional platform name (reserved for platform-specific tuning).

    Returns:
        True if the target should be marked dead, else False.
    """
    if err is None:
        return False

    # Transient wins: never condemn a target on a recoverable error.
    if is_recoverable_error(err, platform):
        return False

    msg = str(err).lower()

    # A 404 that is scoped to a single message/thread must not kill the channel.
    for pat in _THREAD_SCOPED_NOT_FOUND:
        if pat in msg:
            return False

    # HTTP status: 403 Forbidden / 404 Not Found / 410 Gone are the canonical
    # whole-target permanent signals (after the message-scoped 404 guard above).
    # NOTE: 401 Unauthorized is deliberately excluded — it signals an account-
    # /token-level auth problem (revoked or wrong credentials), not the death of
    # one specific channel. Condemning a channel on a 401 would suppress every
    # target the moment a token expires, and the TTL would keep them suppressed
    # long after the token is fixed. Auth failures stay off the dead-target path.
    status = getattr(err, "status", None)
    if status is None:
        status = getattr(err, "status_code", None)
    if status is None:
        status = getattr(err, "error_code", None)
    if isinstance(status, int) and status in (403, 404, 410):
        return True

    # Text patterns from platforms that don't surface a clean status code.
    for pat in _PERMANENT_TARGET_PATTERNS:
        if pat in msg:
            return True

    return False


def is_conflict_error(err: BaseException) -> bool:
    """Check if error is a Telegram getUpdates 409 conflict.
    
    This happens when another bot instance is using the same token.
    """
    msg = str(err).lower()
    status = getattr(err, 'error_code', None) or getattr(err, 'status_code', None)
    
    if status == 409:
        return True
    if "409" in msg and "conflict" in msg:
        return True
    if "getupdates" in msg and ("conflict" in msg or "terminated" in msg):
        return True
    
    return False


class PartialDeliveryError(RuntimeError):
    """Raised when a multi-part send fails after at least one part was already sent."""

    _partial_delivery = True


def _is_partial_delivery(err: BaseException) -> bool:
    """Whether ``err`` (or its cause chain) represents a partial multi-chunk delivery."""
    seen: Set[int] = set()
    cause: Optional[BaseException] = err
    while cause is not None and id(cause) not in seen:
        seen.add(id(cause))
        if isinstance(cause, PartialDeliveryError) or getattr(cause, "_partial_delivery", False):
            return True
        cause = cause.__cause__
    return False


def mark_partial_delivery(err: BaseException) -> BaseException:
    """Mark ``err`` as a partial delivery failure so callers never replay sent chunks.

    Sets ``_partial_delivery = True`` in place when possible to preserve the
    original exception type; falls back to wrapping in :class:`PartialDeliveryError`.
    """
    try:
        setattr(err, "_partial_delivery", True)
        return err
    except (AttributeError, TypeError):
        wrapped = PartialDeliveryError(str(err))
        wrapped.__cause__ = err
        return wrapped


class DeliveryOutcome(Enum):
    """Three-way classification of an outbound send failure."""

    NEVER_SENT = "never_sent"  # Safe to retry without duplicating the message.
    FAILED = "failed"          # Confirmed permanent failure; give up.
    UNCERTAIN = "uncertain"    # Platform may already have accepted the message.


# Errors that establish the request never reached the platform's accept
# boundary, so retrying cannot produce a duplicate delivered message.
_NEVER_SENT_PATTERNS: Set[str] = {
    "too many requests",
    "rate limit",
    "rate_limited",
    "flood",
    "retry after",
    "retry_after",
    "connection refused",
    "temporarily unavailable",
    "network unreachable",
    "network is unreachable",
    "name resolution",
    "dns resolution",
}

# Post-handoff failure phrases that indicate the platform may already have
# accepted the request even if the message also contains e.g. "temporarily
# unavailable" (such as HTTP 503 "Service temporarily unavailable").
_UNCERTAIN_PATTERNS: Set[str] = {
    "timeout",
    "timed out",
    "timedout",
    "gateway timeout",
    "bad gateway",
    "service unavailable",
    "service temporarily unavailable",
    "internal server error",
    "connection reset",
    "reset by peer",
    "broken pipe",
    "eof occurred",
}


# HTTP client errors raised before a request is written to a connection, by
# class name so that no client library is imported here.
_PRE_SEND_ERROR_TYPES = frozenset({
    "ConnectError", "ConnectTimeout", "PoolTimeout",  # httpx
    "ClientConnectorError", "ConnectionTimeoutError",  # aiohttp
})


def _failed_before_send(err: BaseException) -> bool:
    """Whether ``err``, or the error it was raised from, means no connection was made.

    python-telegram-bot reports a connection that could not be opened as
    ``TimedOut`` or ``NetworkError`` with the ``httpx`` error as its cause.
    """
    seen: Set[int] = set()
    cause: Optional[BaseException] = err
    while cause is not None and id(cause) not in seen:
        seen.add(id(cause))
        if isinstance(cause, (ConnectionRefusedError, socket.gaierror)) or any(
            base.__name__ in _PRE_SEND_ERROR_TYPES for base in type(cause).__mro__
        ):
            return True
        cause = cause.__cause__
    return False


def classify_send_outcome(err: BaseException, platform: str = "") -> DeliveryOutcome:
    """Classify a send error as never-sent, failed, or delivery-uncertain.

    A timeout or 5xx raised after hand-off means the platform may already have
    accepted the message; re-sending blindly can duplicate it. Errors that prove
    the request never left the client (DNS, connection refused, 429 throttling)
    remain safe to retry, and confirmed permanent errors fail immediately.
    """
    if _is_partial_delivery(err):
        return DeliveryOutcome.UNCERTAIN

    if is_credential_error(err, platform) or is_permanent_target_failure(err, platform):
        return DeliveryOutcome.FAILED

    status = getattr(err, "status", None)
    if status is None:
        status = getattr(err, "status_code", None)
    if status is None:
        status = getattr(err, "error_code", None)

    if status == 429:
        return DeliveryOutcome.NEVER_SENT
    if isinstance(status, int) and (status == 408 or 500 <= status < 600):
        return DeliveryOutcome.UNCERTAIN

    # Native pre-send errors prove the request never reached the remote
    # accept boundary even when the exception message is empty or localized.
    if _failed_before_send(err):
        return DeliveryOutcome.NEVER_SENT
    if isinstance(err, (asyncio.TimeoutError, TimeoutError, ConnectionResetError, BrokenPipeError)):
        return DeliveryOutcome.UNCERTAIN

    msg = str(err).lower()
    err_type = type(err).__name__.lower()
    if any(pattern in msg or pattern in err_type for pattern in _UNCERTAIN_PATTERNS):
        return DeliveryOutcome.UNCERTAIN
    if (
        server_retry_after(err) is not None
        or any(pattern in msg or pattern in err_type for pattern in _NEVER_SENT_PATTERNS)
    ):
        return DeliveryOutcome.NEVER_SENT
    if not is_recoverable_error(err, platform):
        return DeliveryOutcome.FAILED
    return DeliveryOutcome.UNCERTAIN


async def sleep_with_abort(seconds: float, abort_signal: Optional[asyncio.Event] = None) -> bool:
    """Sleep for a duration, but wake early if abort is signaled.
    
    Args:
        seconds: Duration to sleep
        abort_signal: Optional event that cancels the sleep
        
    Returns:
        True if sleep completed normally, False if aborted
    """
    if abort_signal is None:
        await asyncio.sleep(seconds)
        return True
    
    try:
        await asyncio.wait_for(abort_signal.wait(), timeout=seconds)
        return False  # Aborted
    except asyncio.TimeoutError:
        return True  # Normal completion


@dataclass
class ConnectionMonitor:
    """Tracks connection health with automatic backoff.
    
    Attributes:
        platform: Platform name for error classification
        policy: Backoff policy for retries
        attempt: Current retry attempt count
        last_error: Last error encountered
        last_error_time: Timestamp of last error
        total_recoveries: Total successful recoveries
    """
    
    platform: str = ""
    policy: BackoffPolicy = field(default_factory=BackoffPolicy)
    attempt: int = 0
    last_error: Optional[str] = None
    last_error_time: Optional[float] = None
    total_recoveries: int = 0
    
    def record_success(self) -> None:
        """Record a successful operation, resetting backoff."""
        if self.attempt > 0:
            self.total_recoveries += 1
            logger.info(
                f"[{self.platform}] Connection recovered after "
                f"{self.attempt} attempt(s)"
            )
        self.attempt = 0
        self.last_error = None
        self.last_error_time = None
    
    def record_error(self, err: BaseException) -> float:
        """Record an error and compute next delay.
        
        Args:
            err: The error that occurred
            
        Returns:
            Delay in seconds before next retry
        """
        self.attempt += 1
        self.last_error = str(err)
        self.last_error_time = time.time()
        
        # Honour an explicit server-mandated wait (Telegram retry_after,
        # HTTP Retry-After) over the generic backoff estimate.
        mandated = server_retry_after(err)
        if mandated is not None:
            delay = mandated
            logger.warning(
                f"[{self.platform}] Error (attempt {self.attempt}): "
                f"{self.last_error}; honouring server Retry-After {delay:.1f}s"
            )
        else:
            delay = compute_backoff(self.policy, self.attempt)
            logger.warning(
                f"[{self.platform}] Error (attempt {self.attempt}): "
                f"{self.last_error}; retrying in {delay:.1f}s"
            )
        
        return delay
    
    def should_retry(self) -> bool:
        """Check if we should retry based on policy."""
        if self.policy.max_attempts <= 0:
            return True  # Unlimited
        return self.attempt < self.policy.max_attempts
    
    def to_dict(self) -> dict:
        """Serialize for status/health reporting."""
        return {
            "platform": self.platform,
            "attempt": self.attempt,
            "last_error": self.last_error,
            "last_error_time": self.last_error_time,
            "total_recoveries": self.total_recoveries,
            "max_attempts": self.policy.max_attempts,
        }


# A placeholder is obsolete as soon as the final message is delivered.
_sending_preview = ContextVar("sending_preview", default=False)
# Rows of ``stored_parts``: the next send takes the first one.
_stored_rows: ContextVar[Optional[List[int]]] = ContextVar("stored_rows", default=None)
# Settler for active-redelivery ``stored_parts``: (store, advance_callback).
_stored_row_settler: ContextVar[
    Optional[tuple[Any, Callable[[], Awaitable[None]]]]
] = ContextVar("stored_row_settler", default=None)


@asynccontextmanager
async def stored_parts(
    store: Any, platform: str, parts: Sequence[str], **target: str,
) -> AsyncIterator[Callable[[], Awaitable[None]]]:
    """Store all parts of a reply before the first one is sent.

    Inside, each :func:`deliver_with_retry` with a store sends the next part.
    ``await sent()`` settles a part that went out in another way, for example as
    an edit. Parts that were not sent when the block ends stay in the store.

    Args:
        store: The adapter's ``OutboundDLQ``, or ``None`` to store nothing.
        platform: Platform name of the rows.
        parts: The texts, in the order in which they are sent.
        target: ``channel_id``, ``thread_id`` and ``reply_to`` of the rows.
    """
    active_id: Optional[int] = None
    if hasattr(type(store), "_active_redelivery_id"):
        active_id = store._active_redelivery_id(
            platform,
            target.get("channel_id") or "",
            target.get("thread_id") or "",
        )

    if active_id is not None:
        unsent = list(parts)
        rows: List[int] = [-1] * len(unsent)

        async def advance_redelivery() -> None:
            if not unsent:
                return
            unsent.pop(0)
            if unsent:
                try:
                    await store._advance_active_redelivery(
                        active_id, "\n".join(unsent), reply_to=""
                    )
                except Exception as exc:
                    logger.error(
                        f"[{platform}] Failed to advance active redelivery remainder: {exc}"
                    )

        async def settle_active() -> None:
            if rows:
                rows.pop(0)
            await advance_redelivery()

        token = _stored_rows.set(rows)
        settler_token = _stored_row_settler.set((store, advance_redelivery))
        try:
            yield settle_active
        finally:
            _stored_row_settler.reset(settler_token)
            _stored_rows.reset(token)
        return

    rows = []
    reason = "an earlier part was not sent"

    async def settle(done: bool) -> None:
        if not rows:
            return
        row_id = rows.pop(0)
        try:
            await (store.finish_outbound(row_id) if done else store.release_outbound(row_id, reason))
        except Exception as exc:
            logger.error(f"[{platform}] Failed to settle a stored part: {exc}")

    token = _stored_rows.set(rows)
    settler_token = _stored_row_settler.set(None)
    try:
        if hasattr(type(store), "begin_outbound"):
            try:
                for number, part in enumerate(parts):
                    rows.append(await store.begin_outbound(
                        platform=platform, reply_text=part,
                        **{**target, "reply_to": "" if number else target.get("reply_to", "")},
                    ))
            except Exception as exc:
                logger.error(f"[{platform}] Failed to store a reply before its send: {exc}")
        yield lambda: settle(True)
    except asyncio.CancelledError:
        reason = "stopped during the send"
        raise
    finally:
        _stored_row_settler.reset(settler_token)
        _stored_rows.reset(token)
        while rows:
            await settle(False)


async def deliver_with_retry(
    send_func,
    *,
    policy: Optional[BackoffPolicy] = None,
    is_recoverable: Optional[callable] = None,
    platform: str = "",
    parked_store: Optional[Any] = None,
    reply_data: Optional[dict] = None,
) -> Any:
    """Deliver a message with bounded exponential backoff retry.
    
    This wrapper ensures reliable delivery of bot responses even when
    transient platform errors occur (HTTP 5xx, network issues, rate limits).
    
    Args:
        send_func: Async callable to execute (the send operation)
        policy: Backoff configuration (defaults to BackoffPolicy())
        is_recoverable: Function to check if error is transient (defaults to is_recoverable_error)
        platform: Platform name for error classification
        parked_store: Optional outbound DLQ. It holds the reply from before the
            first attempt until the platform took it; a store without
            ``begin_outbound`` gets it only after the last failure
        reply_data: Optional metadata about the reply for DLQ storage
        
    Returns:
        Result from successful send_func execution
        
    Raises:
        The original exception if non-recoverable or max attempts exceeded
    """
    if _sending_preview.get():
        parked_store = None
    if policy is None:
        policy = BackoffPolicy(max_attempts=3)  # Default to 3 attempts for outbound
    
    if is_recoverable is None:
        is_recoverable = lambda e: is_recoverable_error(e, platform)
    
    if _outbox_managed_send.get():
        parked_store = None
    if reply_data is None:
        parked_store = None
    attempt = 0
    row_id: Optional[int] = None  # the stored reply; -1: a resend, whose caller keeps the row
    on_sent: Optional[Callable[[], Awaitable[None]]] = None

    waiting = (_stored_rows.get() if parked_store is not None else None) or []
    # Asked of the type, because a mock has every attribute.
    if waiting:
        row_id = waiting.pop(0)
        if row_id == -1:
            settler = _stored_row_settler.get()
            if settler is not None and settler[0] is parked_store:
                on_sent = settler[1]
    elif hasattr(type(parked_store), "begin_outbound"):
        try:
            row_id = await parked_store.begin_outbound(platform=platform, **reply_data)
        except Exception as dlq_exc:
            logger.error(f"[{platform}] Failed to store outbound message before its send: {dlq_exc}")

    async def park(error: BaseException) -> None:
        if parked_store is None or row_id == -1:
            return
        reason = f"{type(error).__name__}: {error}"
        try:
            if row_id is None:
                await parked_store.enqueue_outbound(platform=platform, error=reason, **reply_data)
            else:
                await parked_store.release_outbound(row_id, reason)
            logger.info(f"[{platform}] Parked failed outbound message for later replay")
        except Exception as dlq_exc:
            logger.error(f"Failed to park outbound message: {dlq_exc}")

    # Handle unlimited retries when max_attempts is 0
    while True:
        attempt += 1
        try:
            result = await send_func()
        except asyncio.CancelledError:
            if row_id is not None:  # the platform may or may not have the reply
                await park(asyncio.CancelledError("stopped during the send"))
            raise
        except Exception as e:
            # Not worth a retry, or no attempts left: keep it for later replay.
            if not is_recoverable(e) or 0 < policy.max_attempts <= attempt:
                await park(e)
                raise
            
            # Honour a server-mandated wait if present, else generic backoff.
            mandated = server_retry_after(e)
            if mandated is not None and mandated > _MAX_OUTBOX_WAIT and _outbox_managed_send.get():
                raise  # the outbox keeps the message and the wait, and frees this task
            delay = mandated if mandated is not None else compute_backoff(policy, attempt)
            attempts_display = f"{attempt}/{policy.max_attempts}" if policy.max_attempts > 0 else f"{attempt}/∞"
            hint = " (server Retry-After)" if mandated is not None else ""
            logger.warning(
                f"[{platform}] Outbound send failed (attempt {attempts_display}): "
                f"{e}; retrying in {delay:.1f}s{hint}"
            )
            
            try:
                if row_id is not None and row_id != -1:
                    try:  # so that nobody else sends the reply during the wait
                        for stored in (row_id, *waiting):
                            await parked_store.extend_outbound(stored, delay)
                    except Exception as dlq_exc:
                        logger.warning(f"[{platform}] Could not extend the stored outbound message: {dlq_exc}")
                await asyncio.sleep(delay)
            except asyncio.CancelledError:
                await park(e)  # the bot stops before the retry
                raise
        else:
            if row_id is not None and row_id != -1:
                try:
                    await parked_store.finish_outbound(row_id)
                except Exception as dlq_exc:
                    logger.error(f"[{platform}] Failed to remove sent message from the store: {dlq_exc}")
            elif on_sent is not None:
                await on_sent()
            return result


def __getattr__(name: str) -> Any:
    if name == "LocalDeadLetterPolicy":
        from praisonaiagents.gateway import AttemptAndAgeDeadLetterPolicy

        return AttemptAndAgeDeadLetterPolicy
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
