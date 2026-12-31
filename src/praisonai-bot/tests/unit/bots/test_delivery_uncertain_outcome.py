"""Outbound delivery must distinguish never-sent, failed, and uncertain sends (#8951)."""

from __future__ import annotations

import asyncio
import socket
from types import SimpleNamespace

import pytest

from praisonai_bot.bots import _delivery
from praisonai_bot.bots._delivery import (
    POSSIBLE_DUPLICATE_PREFIX,
    UNCERTAIN_ERROR_PREFIX,
    DurableDelivery,
    deliver_with_retry,
)
from praisonai_bot.bots._dlq import (
    POSSIBLE_DUPLICATE_NOTE,
    OutboundDLQ,
)
from praisonai_bot.bots._outbox import OutboundQueue
from praisonai_bot.bots._resilience import (
    BackoffPolicy,
    DeliveryOutcome,
    UncertainDeliveryError,
    classify_send_outcome,
    deliver_with_retry as resilience_deliver_with_retry,
    is_recoverable_error,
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


class _DurableAdapter:
    """Adapter whose calls are recorded and can reconcile prior delivery."""

    def __init__(
        self,
        *errors: BaseException,
        reconciles: bool = False,
        delivered: bool = False,
    ):
        self.errors = list(errors)
        self.calls: list[tuple[str, str]] = []
        self.reconcile_calls = 0
        self.delivered = delivered
        if reconciles:
            self.platform_capabilities = SimpleNamespace(
                reconciles_unknown_send=True
            )

    async def send_message(self, channel_id, content, *, idempotency_key=None):
        self.calls.append((channel_id, content))
        if self.errors:
            raise self.errors.pop(0)
        return "sent"

    async def was_delivered(self, target, idempotency_key, thread_id=None):
        self.reconcile_calls += 1
        return self.delivered


@pytest.mark.parametrize(
    ("error", "platform", "outcome"),
    [
        (asyncio.TimeoutError("read timed out"), "telegram", DeliveryOutcome.UNCERTAIN),
        (TimeoutError("gateway timeout"), "discord", DeliveryOutcome.UNCERTAIN),
        (ConnectionResetError(), "slack", DeliveryOutcome.UNCERTAIN),
        (
            ConnectionResetError("connection reset by peer"),
            "slack",
            DeliveryOutcome.UNCERTAIN,
        ),
        (_HttpError(502, "Bad Gateway"), "telegram", DeliveryOutcome.UNCERTAIN),
        (_HttpError(503, "Service Unavailable"), "discord", DeliveryOutcome.UNCERTAIN),
        (
            _HttpError(503, "Service temporarily unavailable"),
            "discord",
            DeliveryOutcome.UNCERTAIN,
        ),
        (
            _HttpError(500, "temporarily unavailable"),
            "telegram",
            DeliveryOutcome.UNCERTAIN,
        ),
        (_HttpError(504, "Gateway Timeout"), "slack", DeliveryOutcome.UNCERTAIN),
        (_HttpError(429, "Too Many Requests"), "discord", DeliveryOutcome.NEVER_SENT),
        (
            ConnectionRefusedError("connection refused"),
            "slack",
            DeliveryOutcome.NEVER_SENT,
        ),
        (
            ConnectionRefusedError(111, "Connect call failed ('127.0.0.1', 443)"),
            "slack",
            DeliveryOutcome.NEVER_SENT,
        ),
        (
            socket.gaierror(-2, "Name or service not known"),
            "telegram",
            DeliveryOutcome.NEVER_SENT,
        ),
        (OSError("dns resolution failed"), "telegram", DeliveryOutcome.NEVER_SENT),
        # Non-5xx text fallback stays NEVER_SENT for compatibility.
        (OSError("service temporarily unavailable"), "slack", DeliveryOutcome.NEVER_SENT),
        (_HttpError(400, "Bad Request"), "telegram", DeliveryOutcome.FAILED),
        (
            _HttpError(403, "Forbidden: bot was blocked"),
            "telegram",
            DeliveryOutcome.FAILED,
        ),
        (
            UncertainDeliveryError(TimeoutError("gateway timeout")),
            "slack",
            DeliveryOutcome.UNCERTAIN,
        ),
    ],
)
def test_classify_send_outcome(error, platform, outcome):
    assert classify_send_outcome(error, platform) is outcome


def test_uncertain_error_keeps_recoverable_compatibility():
    assert is_recoverable_error(UncertainDeliveryError(TimeoutError())) is True
    assert is_recoverable_error(Exception("connection timeout")) is True
    assert is_recoverable_error(ValueError("invalid input")) is False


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
async def test_never_sent_error_is_retried(monkeypatch):
    async def fake_sleep_with_abort(seconds, abort_signal=None):
        return True

    monkeypatch.setattr(_delivery, "sleep_with_abort", fake_sleep_with_abort)
    adapter = _Adapter(_HttpError(429, "Too Many Requests"))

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
    assert err is not None and err.startswith(_delivery.PERMANENT_ERROR_PREFIX)
    assert adapter.calls == 1
    assert slept == []


@pytest.mark.asyncio
async def test_generic_retry_loop_stops_uncertain_without_dlq():
    calls = 0

    async def send():
        nonlocal calls
        calls += 1
        raise _HttpError(503, "Service temporarily unavailable")

    with pytest.raises(_HttpError):
        await resilience_deliver_with_retry(
            send,
            policy=BackoffPolicy(initial_ms=0, max_attempts=3),
            platform="discord",
        )
    assert calls == 1


@pytest.mark.asyncio
async def test_generic_retry_loop_parks_uncertain_marked_for_possible_duplicate(tmp_path):
    dlq = OutboundDLQ(path=tmp_path / "outbound.sqlite")
    calls = 0

    async def send():
        nonlocal calls
        calls += 1
        raise TimeoutError("read timed out")

    with pytest.raises(TimeoutError):
        await resilience_deliver_with_retry(
            send,
            policy=BackoffPolicy(initial_ms=1000, max_attempts=3),
            platform="discord",
            parked_store=dlq,
            reply_data={"channel_id": "C1", "reply_text": "hello"},
        )

    assert calls == 1
    (entry,) = dlq.list()
    assert entry.error.startswith(UNCERTAIN_ERROR_PREFIX)
    assert entry.reply_text == "hello"

    sent = []

    async def resend(entry):
        sent.append(entry.reply_text)
        return True

    assert await dlq.redeliver(resend) == 1
    assert sent == [POSSIBLE_DUPLICATE_NOTE + "hello"]


@pytest.mark.asyncio
async def test_dlq_replay_labels_only_uncertain_rows(tmp_path):
    dlq = OutboundDLQ(path=tmp_path / "outbound.sqlite")
    await dlq.enqueue_outbound(
        platform="slack",
        channel_id="C1",
        reply_text="uncertain reply",
        error=f"{UNCERTAIN_ERROR_PREFIX} TimeoutError: read timed out",
    )
    await dlq.enqueue_outbound(
        platform="slack",
        channel_id="C2",
        reply_text="ordinary failure",
        error="HTTP 400",
    )
    seen = []

    async def handler(entry):
        seen.append((entry.channel_id, entry.reply_text))
        return True

    assert await dlq.replay(handler) == 2
    assert seen == [
        ("C1", POSSIBLE_DUPLICATE_NOTE + "uncertain reply"),
        ("C2", "ordinary failure"),
    ]


@pytest.mark.asyncio
async def test_durable_send_records_uncertain_and_drain_reconciles(tmp_path):
    outbox = OutboundQueue(
        tmp_path / "outbox.sqlite", backoff=BackoffPolicy(initial_ms=0)
    )
    adapter = _DurableAdapter(
        TimeoutError("read timed out"), reconciles=True, delivered=True
    )
    delivery = DurableDelivery(
        outbox,
        adapter,
        platform="slack",
        backoff=BackoffPolicy(initial_ms=0),
    )

    assert await delivery.send("C1", "hello", idempotency_key="k") is False
    assert outbox.status_for("k") == "uncertain"
    assert outbox.list()[0].error.startswith(UNCERTAIN_ERROR_PREFIX)

    assert await delivery.drain_pending() == (1, 0)
    assert adapter.reconcile_calls == 1
    assert len(adapter.calls) == 1  # reconciled, not re-sent
    assert outbox.status_for("k") == "sent"


@pytest.mark.asyncio
async def test_durable_drain_replays_uncertain_with_duplicate_label(tmp_path):
    outbox = OutboundQueue(
        tmp_path / "outbox.sqlite", backoff=BackoffPolicy(initial_ms=0)
    )
    adapter = _DurableAdapter(
        TimeoutError("read timed out"), reconciles=True, delivered=False
    )
    delivery = DurableDelivery(
        outbox,
        adapter,
        platform="slack",
        backoff=BackoffPolicy(initial_ms=0),
    )

    assert await delivery.send("C1", "hello", idempotency_key="k") is False
    assert outbox.status_for("k") == "uncertain"

    assert await delivery.drain_pending() == (1, 0)
    assert adapter.reconcile_calls == 1
    assert len(adapter.calls) == 2
    assert adapter.calls[1][1] == POSSIBLE_DUPLICATE_PREFIX + "hello"
    assert outbox.status_for("k") == "sent"


@pytest.mark.asyncio
async def test_durable_drain_keeps_uncertain_when_replay_is_also_uncertain(tmp_path):
    outbox = OutboundQueue(
        tmp_path / "outbox.sqlite", backoff=BackoffPolicy(initial_ms=0)
    )
    adapter = _DurableAdapter(
        TimeoutError("read timed out"),
        TimeoutError("read timed out"),
    )
    delivery = DurableDelivery(
        outbox,
        adapter,
        platform="slack",
        backoff=BackoffPolicy(initial_ms=0),
    )

    assert await delivery.send("C1", "hello", idempotency_key="k") is False
    assert outbox.status_for("k") == "uncertain"

    assert await delivery.drain_pending() == (0, 1)
    assert len(adapter.calls) == 2
    assert outbox.status_for("k") == "uncertain"
    assert outbox.list()[0].error.startswith(UNCERTAIN_ERROR_PREFIX)
