"""Outbound delivery must distinguish never-sent, failed, and uncertain sends (#8951)."""

from __future__ import annotations

import asyncio
import socket

import pytest

from praisonai_bot.bots import _delivery
from praisonai_bot.bots._delivery import (
    DurableDelivery,
    PERMANENT_ERROR_PREFIX,
    UNCERTAIN_ERROR_PREFIX,
    deliver_with_retry,
)
from praisonai_bot.bots._outbox import OutboundQueue
from praisonai_bot.bots._resilience import (
    BackoffPolicy,
    DeliveryOutcome,
    classify_send_outcome,
)


class _HttpError(Exception):
    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code


class _Adapter:
    def __init__(self, *errors: BaseException):
        self.errors = list(errors)
        self.calls = 0

    async def send_message(self, channel_id, content, **kwargs):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return "sent"


@pytest.mark.parametrize(
    ("error", "platform", "outcome"),
    [
        (asyncio.TimeoutError("read timed out"), "telegram", DeliveryOutcome.UNCERTAIN),
        (TimeoutError("gateway timeout"), "discord", DeliveryOutcome.UNCERTAIN),
        (
            ConnectionResetError("connection reset by peer"),
            "slack",
            DeliveryOutcome.UNCERTAIN,
        ),
        (BrokenPipeError("broken pipe"), "slack", DeliveryOutcome.UNCERTAIN),
        (_HttpError(408, "Request Timeout"), "telegram", DeliveryOutcome.UNCERTAIN),
        (_HttpError(500, "Internal Server Error"), "telegram", DeliveryOutcome.UNCERTAIN),
        (_HttpError(502, "Bad Gateway"), "telegram", DeliveryOutcome.UNCERTAIN),
        (_HttpError(503, "Service Unavailable"), "discord", DeliveryOutcome.UNCERTAIN),
        (
            _HttpError(503, "Service temporarily unavailable"),
            "discord",
            DeliveryOutcome.UNCERTAIN,
        ),
        (_HttpError(504, "Gateway Timeout"), "slack", DeliveryOutcome.UNCERTAIN),
        (
            Exception("Service temporarily unavailable"),
            "slack",
            DeliveryOutcome.UNCERTAIN,
        ),
        (_HttpError(429, "Too Many Requests"), "discord", DeliveryOutcome.NEVER_SENT),
        (
            ConnectionRefusedError("connection refused"),
            "slack",
            DeliveryOutcome.NEVER_SENT,
        ),
        (ConnectionRefusedError(""), "telegram", DeliveryOutcome.NEVER_SENT),
        (socket.gaierror(-2, ""), "telegram", DeliveryOutcome.NEVER_SENT),
        (OSError("dns resolution failed"), "telegram", DeliveryOutcome.NEVER_SENT),
        (
            ConnectionError("temporarily unavailable"),
            "telegram",
            DeliveryOutcome.NEVER_SENT,
        ),
        (
            ConnectionError("temporarily unavailable; retry_after: 400"),
            "telegram",
            DeliveryOutcome.NEVER_SENT,
        ),
        (_HttpError(400, "Bad Request"), "telegram", DeliveryOutcome.FAILED),
        (_HttpError(401, "Unauthorized"), "slack", DeliveryOutcome.FAILED),
        (
            _HttpError(403, "Forbidden: bot was blocked"),
            "telegram",
            DeliveryOutcome.FAILED,
        ),
        (_HttpError(404, "chat not found"), "telegram", DeliveryOutcome.FAILED),
    ],
)
def test_classify_send_outcome(error, platform, outcome):
    assert classify_send_outcome(error, platform) is outcome


def _raised_from(error: Exception, cause: Exception) -> Exception:
    error.__cause__ = cause
    return error


@pytest.mark.parametrize(
    ("cause_name", "outcome"),
    [
        ("ConnectTimeout", DeliveryOutcome.NEVER_SENT),
        ("ConnectError", DeliveryOutcome.NEVER_SENT),
        ("PoolTimeout", DeliveryOutcome.NEVER_SENT),
        ("ReadTimeout", DeliveryOutcome.UNCERTAIN),
        ("WriteTimeout", DeliveryOutcome.UNCERTAIN),
    ],
)
def test_a_connection_that_was_never_opened_is_safe_to_retry(cause_name, outcome):
    """python-telegram-bot wraps each of these in the same ``TimedOut`` error."""
    httpx = pytest.importorskip("httpx")
    error = _raised_from(type("TimedOut", (Exception,), {})("Timed out"), getattr(httpx, cause_name)("x"))
    assert classify_send_outcome(error, "telegram") is outcome


def test_an_aiohttp_connection_error_is_safe_to_retry():
    aiohttp = pytest.importorskip("aiohttp")
    if not hasattr(aiohttp, "ConnectionTimeoutError"):
        pytest.skip("this aiohttp has no ConnectionTimeoutError")
    assert classify_send_outcome(aiohttp.ConnectionTimeoutError("x"), "slack") is DeliveryOutcome.NEVER_SENT


@pytest.mark.asyncio
async def test_a_reply_is_sent_again_when_the_connection_could_not_be_opened():
    httpx = pytest.importorskip("httpx")
    adapter = _Adapter(_raised_from(Exception("Timed out"), httpx.ConnectTimeout("x")))
    success, _ = await deliver_with_retry(
        adapter, "chat", "hello", platform="telegram",
        backoff_policy=BackoffPolicy(initial_ms=1, max_ms=1, jitter=0),
    )
    assert success and adapter.calls == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        TimeoutError("gateway timeout"),
        _HttpError(502, "Bad Gateway"),
        _HttpError(503, "Service Unavailable"),
        _HttpError(503, "Service temporarily unavailable"),
    ],
)
async def test_uncertain_send_is_not_retried(monkeypatch, error):
    slept = []

    async def fake_sleep_with_abort(seconds, abort_signal=None):
        slept.append(seconds)
        return True

    monkeypatch.setattr(_delivery, "sleep_with_abort", fake_sleep_with_abort)
    adapter = _Adapter(error)

    success, err = await deliver_with_retry(adapter, "chanX", "hi", max_attempts=3)

    assert success is False
    assert err is not None and err.startswith(UNCERTAIN_ERROR_PREFIX)
    assert adapter.calls == 1
    assert slept == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        _HttpError(429, "Too Many Requests"),
        ConnectionRefusedError(""),
        socket.gaierror(-2, ""),
    ],
)
async def test_never_sent_error_is_retried(monkeypatch, error):
    async def fake_sleep_with_abort(seconds, abort_signal=None):
        return True

    monkeypatch.setattr(_delivery, "sleep_with_abort", fake_sleep_with_abort)
    adapter = _Adapter(error)

    success, err = await deliver_with_retry(adapter, "chanX", "hi", max_attempts=3)

    assert (success, err) == (True, None)
    assert adapter.calls == 2


@pytest.mark.asyncio
async def test_failed_send_is_not_retried(monkeypatch):
    slept = []

    async def fake_sleep_with_abort(seconds, abort_signal=None):
        slept.append(seconds)
        return True

    monkeypatch.setattr(_delivery, "sleep_with_abort", fake_sleep_with_abort)
    adapter = _Adapter(_HttpError(400, "Bad Request"))

    success, err = await deliver_with_retry(adapter, "chanX", "hi", max_attempts=3)

    assert success is False
    assert err is not None and err.startswith(PERMANENT_ERROR_PREFIX)
    assert adapter.calls == 1
    assert slept == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        TimeoutError("gateway timeout"),
        _HttpError(502, "Bad Gateway"),
        _HttpError(503, "Service temporarily unavailable"),
    ],
)
async def test_durable_send_does_not_requeue_or_resend_uncertain_delivery(tmp_path, error):
    """DurableDelivery.send() must mark uncertain sends terminal without blind retry."""
    outbox = OutboundQueue(
        tmp_path / "outbox.sqlite",
        backoff=BackoffPolicy(initial_ms=0, jitter=0.0),
    )
    adapter = _Adapter(error)
    delivery = DurableDelivery(
        outbox,
        adapter,
        platform="telegram",
        backoff=BackoffPolicy(initial_ms=0, jitter=0.0),
        max_attempts=3,
    )

    ok = await delivery.send("chanX", "hello", idempotency_key="uncertain-send-1")

    assert ok is False
    assert adapter.calls == 1
    assert outbox.status_for("uncertain-send-1") == "permanent_failure"
    assert outbox.pending_count() == 0
    entries = outbox.list()
    assert len(entries) == 1
    assert entries[0].error is not None
    assert entries[0].error.startswith(UNCERTAIN_ERROR_PREFIX)

    # A subsequent drain_pending() must NOT re-send the uncertain entry.
    assert await delivery.drain_pending() == (0, 0)
    assert adapter.calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        TimeoutError("gateway timeout"),
        _HttpError(502, "Bad Gateway"),
        _HttpError(502, "Bad Gateway; retry_after: 1"),
        _HttpError(503, "Service temporarily unavailable"),
    ],
)
async def test_durable_drain_pending_does_not_resend_uncertain_delivery(tmp_path, error):
    """DurableDelivery.drain_pending() must not re-queue or re-send uncertain outcomes."""
    outbox = OutboundQueue(
        tmp_path / "outbox.sqlite",
        backoff=BackoffPolicy(initial_ms=0, jitter=0.0),
    )
    await outbox.enqueue(
        "uncertain-drain-1",
        "telegram:chanX",
        {"content": "hello", "kwargs": {}, "idempotency_key": "uncertain-drain-1"},
    )
    adapter = _Adapter(error)
    delivery = DurableDelivery(
        outbox,
        adapter,
        platform="telegram",
        backoff=BackoffPolicy(initial_ms=0, jitter=0.0),
        max_attempts=3,
    )

    assert await delivery.drain_pending() == (0, 1)
    assert adapter.calls == 1
    assert outbox.status_for("uncertain-drain-1") == "permanent_failure"
    assert outbox.pending_count() == 0
    entries = outbox.list()
    assert len(entries) == 1
    assert entries[0].error is not None
    assert entries[0].error.startswith(UNCERTAIN_ERROR_PREFIX)

    # A second drain_pending() must NOT re-send the uncertain entry.
    assert await delivery.drain_pending() == (0, 0)
    assert adapter.calls == 1


@pytest.mark.asyncio
async def test_durable_never_sent_remains_retryable_in_drain(tmp_path):
    """A confirmed never-sent error (e.g. 429) still retries cleanly via drain_pending()."""
    outbox = OutboundQueue(
        tmp_path / "outbox.sqlite",
        backoff=BackoffPolicy(initial_ms=0, jitter=0.0),
    )
    adapter = _Adapter(_HttpError(429, "Too Many Requests"))
    delivery = DurableDelivery(
        outbox,
        adapter,
        platform="discord",
        backoff=BackoffPolicy(initial_ms=0, jitter=0.0),
        max_attempts=1,
    )

    assert await delivery.send("chanX", "hello", idempotency_key="retryable-429") is False
    assert adapter.calls == 1
    assert outbox.status_for("retryable-429") == "failed"
    assert outbox.pending_count() == 1

    assert await delivery.drain_pending() == (1, 0)
    assert adapter.calls == 2
    assert outbox.status_for("retryable-429") == "sent"


def test_partial_delivery_marker_classified_as_uncertain():
    """PartialDeliveryError and _partial_delivery=True must classify as UNCERTAIN
    even when the underlying error would otherwise be NEVER_SENT (e.g. 429) or FAILED."""
    from praisonai_bot.bots._resilience import PartialDeliveryError

    assert classify_send_outcome(PartialDeliveryError("chunk 2 failed"), "whatsapp") is DeliveryOutcome.UNCERTAIN

    rate_limited = _HttpError(429, "Too Many Requests")
    rate_limited._partial_delivery = True
    assert classify_send_outcome(rate_limited, "discord") is DeliveryOutcome.UNCERTAIN

    conn_refused = ConnectionRefusedError("connection refused")
    conn_refused._partial_delivery = True
    assert classify_send_outcome(conn_refused, "whatsapp") is DeliveryOutcome.UNCERTAIN


@pytest.mark.asyncio
async def test_durable_delivery_never_replays_after_partial_delivery_failure(tmp_path):
    """When a multi-chunk send fails on a later chunk (even with 429), DurableDelivery
    must treat it as UNCERTAIN so chunk 0 is never replayed."""
    from praisonai_bot.bots._resilience import PartialDeliveryError

    outbox = OutboundQueue(
        tmp_path / "outbox.sqlite",
        backoff=BackoffPolicy(initial_ms=0, jitter=0.0),
    )

    err = _HttpError(429, "Too Many Requests")
    err._partial_delivery = True
    adapter = _Adapter(err)
    delivery = DurableDelivery(
        outbox,
        adapter,
        platform="whatsapp",
        backoff=BackoffPolicy(initial_ms=0, jitter=0.0),
        max_attempts=3,
    )

    ok = await delivery.send("15550100", "abcdefg", idempotency_key="partial-1")

    assert ok is False
    assert adapter.calls == 1
    assert outbox.status_for("partial-1") == "permanent_failure"
    assert outbox.pending_count() == 0
    assert await delivery.drain_pending() == (0, 0)
    assert adapter.calls == 1

    # Also verify PartialDeliveryError directly
    adapter2 = _Adapter(PartialDeliveryError("second part failed"))
    delivery2 = DurableDelivery(
        outbox,
        adapter2,
        platform="whatsapp",
        backoff=BackoffPolicy(initial_ms=0, jitter=0.0),
        max_attempts=3,
    )
    assert await delivery2.send("15550100", "abcdefg", idempotency_key="partial-2") is False
    assert adapter2.calls == 1
    assert outbox.status_for("partial-2") == "permanent_failure"

