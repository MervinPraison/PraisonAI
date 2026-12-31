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


# ── SDK-wrapped transport failures (#8951 review follow-ups) ────────────


def test_wrapped_connect_failures_are_never_sent():
    class ClientConnectorError(Exception):
        def __init__(self, cause):
            self.os_error = cause
            super().__init__("Cannot connect to host")

    class ConnectError(Exception):
        pass

    class ReadError(Exception):
        pass

    class NetworkError(Exception):
        def __init__(self, message, original_exception=None):
            super().__init__(message)
            self.original_exception = original_exception

    refused = ClientConnectorError(
        ConnectionRefusedError(111, "Connect call failed ('127.0.0.1', 443)")
    )
    assert classify_send_outcome(refused, "whatsapp") is DeliveryOutcome.NEVER_SENT
    assert (
        classify_send_outcome(
            NetworkError("network failure", ConnectError("connect failed")), "telegram"
        )
        is DeliveryOutcome.NEVER_SENT
    )
    # Read errors and resets stay uncertain even when wrapped.
    assert (
        classify_send_outcome(
            NetworkError("network failure", ReadError("read failed")), "telegram"
        )
        is DeliveryOutcome.UNCERTAIN
    )
    assert (
        classify_send_outcome(NetworkError("httpx.ReadError: "), "telegram")
        is DeliveryOutcome.UNCERTAIN
    )
    assert (
        classify_send_outcome(ClientConnectorError(ConnectionResetError()), "whatsapp")
        is DeliveryOutcome.UNCERTAIN
    )


def test_telegram_network_error_platform_passed_in_dlq_replay(monkeypatch, tmp_path):
    import sys
    import types

    from praisonai_bot.bots._dlq import OutboundDLQ

    class NetworkError(Exception):
        pass

    telegram = types.ModuleType("telegram")
    telegram_error = types.ModuleType("telegram.error")
    telegram_error.NetworkError = NetworkError
    telegram.error = telegram_error
    monkeypatch.setitem(sys.modules, "telegram", telegram)
    monkeypatch.setitem(sys.modules, "telegram.error", telegram_error)

    async def run():
        for use_redeliver in (False, True):
            dlq = OutboundDLQ(path=tmp_path / f"dlq-{use_redeliver}.sqlite")
            await dlq.enqueue_outbound(
                platform="telegram",
                channel_id="C1",
                reply_text="hello",
                error="HTTP 400",
            )

            async def failing(entry):
                raise NetworkError("opaque transport failure")

            if use_redeliver:
                assert await dlq.redeliver(lambda entry: failing(entry)) == 0
            else:
                assert await dlq.replay(failing) == 0
            (row,) = dlq.list()
            assert row.error.startswith(UNCERTAIN_ERROR_PREFIX)

    asyncio.run(run())


# ── DLQ replay length splitting and fresh claim state ──────────────────


def test_uncertain_replay_splits_telegram_4096_utf16_reply(tmp_path):
    from praisonai_bot.bots._chunk import _calculate_length
    from praisonai_bot.bots._dlq import OutboundDLQ

    async def run():
        dlq = OutboundDLQ(path=tmp_path / "dlq.sqlite")
        original = "x" * 4096
        await dlq.enqueue_outbound(
            platform="telegram",
            channel_id="C1",
            reply_text=original,
            error=f"{UNCERTAIN_ERROR_PREFIX} TimeoutError: read timed out",
        )
        sent = []

        async def handler(entry):
            sent.append(entry.reply_text)
            return True

        assert await dlq.replay(handler) == 1
        assert len(sent) >= 2
        assert all(_calculate_length(part, "utf16") <= 4096 for part in sent)
        assert "".join(sent) == POSSIBLE_DUPLICATE_NOTE + original
        assert dlq.size() == 0

    asyncio.run(run())


def test_uncertain_redeliver_splits_telegram_emoji_utf16_reply(tmp_path):
    from praisonai_bot.bots._chunk import _calculate_length
    from praisonai_bot.bots._dlq import OutboundDLQ

    async def run():
        dlq = OutboundDLQ(path=tmp_path / "dlq.sqlite")
        original = "\U0001f600" * 2048  # exactly 4096 UTF-16 units
        await dlq.enqueue_outbound(
            platform="telegram",
            channel_id="C1",
            reply_text=original,
            error=f"{UNCERTAIN_ERROR_PREFIX} TimeoutError: read timed out",
        )
        sent = []

        async def send(entry):
            sent.append(entry.reply_text)

        assert await dlq.redeliver(send) == 1
        assert len(sent) >= 2
        assert all(_calculate_length(part, "utf16") <= 4096 for part in sent)
        assert "".join(sent) == POSSIBLE_DUPLICATE_NOTE + original
        assert dlq.size() == 0

    asyncio.run(run())


def test_replay_uses_error_read_at_claim_time(tmp_path):
    from praisonai_bot.bots._dlq import POSSIBLE_DUPLICATE_NOTE, OutboundDLQ

    async def run():
        path = tmp_path / "dlq.sqlite"
        first = OutboundDLQ(path=path)
        second = OutboundDLQ(path=path)
        await first.enqueue_outbound(
            platform="slack", channel_id="C1", reply_text="first", error="HTTP 400"
        )
        await asyncio.sleep(0.01)
        await first.enqueue_outbound(
            platform="slack", channel_id="C2", reply_text="second", error="HTTP 400"
        )
        started = asyncio.Event()
        release = asyncio.Event()
        seen = []

        async def slow_first(entry):
            if entry.channel_id == "C1":
                started.set()
                await release.wait()
                return True
            seen.append(entry.reply_text)
            return True

        async def fail_second(entry):
            raise TimeoutError("read timed out")

        replay_a = asyncio.create_task(first.replay(slow_first))
        await asyncio.wait_for(started.wait(), timeout=2)
        # B records uncertainty on row 2 while A still holds its stale list.
        assert await second.replay(fail_second) == 0
        release.set()
        assert await asyncio.wait_for(replay_a, timeout=2) == 2
        assert seen == [POSSIBLE_DUPLICATE_NOTE + "second"]

    asyncio.run(run())


# ── Outbox durable uncertain marker ────────────────────────────────────


def test_outbox_uncertain_marker_survives_claim_restart_and_dead_letter(tmp_path):
    from praisonai_bot.bots._outbox import OutboundQueue

    async def run():
        path = tmp_path / "outbox.sqlite"
        outbox = OutboundQueue(path, backoff=BackoffPolicy(initial_ms=0))
        adapter = _DurableAdapter(TimeoutError("read timed out"))
        delivery = DurableDelivery(
            outbox, adapter, platform="slack", backoff=BackoffPolicy(initial_ms=0)
        )
        assert await delivery.send("C1", "hello", idempotency_key="k") is False
        entry = outbox.list()[0]
        assert entry.uncertain is True

        # Claim -> crash -> restart recovery changes status to recovered but
        # preserves the durable uncertainty marker.
        key = f"{entry.target}:{entry.idempotency_key}:{entry.id}"
        assert outbox._claim_entry(key, entry) is not None
        reopened = OutboundQueue(path, backoff=BackoffPolicy(initial_ms=0))
        recovered = reopened.list()[0]
        assert recovered.status == "recovered"
        assert recovered.uncertain is True
        received = []

        class _Recorder(_DurableAdapter):
            async def send_message(self, channel_id, content, *, idempotency_key=None):
                received.append(content)
                return "sent"

        delivery2 = DurableDelivery(
            reopened, _Recorder(), platform="slack", backoff=BackoffPolicy(initial_ms=0)
        )
        assert await delivery2.drain_pending() == (1, 0)
        assert received == [POSSIBLE_DUPLICATE_PREFIX + "hello"]
        assert reopened.list()[0].status == "sent"

        # Dead-letter overwrites error, manual retry clears error->pending;
        # both must keep the uncertainty marker and label the resend.
        outbox3 = OutboundQueue(
            tmp_path / "outbox2.sqlite", backoff=BackoffPolicy(initial_ms=0)
        )
        adapter3 = _DurableAdapter(TimeoutError("read timed out"))
        delivery3 = DurableDelivery(
            outbox3, adapter3, platform="slack", backoff=BackoffPolicy(initial_ms=0)
        )
        assert await delivery3.send("C1", "again", idempotency_key="k2") is False
        dead = outbox3.list()[0]
        outbox3._mark_permanent_failure(dead.id, "Max attempts exceeded")
        retry_key = f"{dead.target}:{dead.idempotency_key}:{dead.id}"
        assert await outbox3.retry(retry_key) is True
        pending = outbox3.list()[0]
        assert pending.status == "pending" and pending.error is None
        assert pending.uncertain is True
        received2 = []

        class _Recorder2(_DurableAdapter):
            async def send_message(self, channel_id, content, *, idempotency_key=None):
                received2.append(content)
                return "sent"

        delivery4 = DurableDelivery(
            outbox3, _Recorder2(), platform="slack", backoff=BackoffPolicy(initial_ms=0)
        )
        assert await delivery4.drain_pending() == (1, 0)
        assert received2 == [POSSIBLE_DUPLICATE_PREFIX + "again"]

    asyncio.run(run())


def test_outbox_uncertain_marker_is_reconciled_after_status_change(tmp_path):
    from praisonai_bot.bots._outbox import OutboundQueue

    async def run():
        outbox = OutboundQueue(
            tmp_path / "outbox.sqlite", backoff=BackoffPolicy(initial_ms=0)
        )
        adapter = _DurableAdapter(
            TimeoutError("read timed out"), reconciles=True, delivered=True
        )
        delivery = DurableDelivery(
            outbox, adapter, platform="slack", backoff=BackoffPolicy(initial_ms=0)
        )
        assert await delivery.send("C1", "hello", idempotency_key="k") is False
        entry = outbox.list()[0]
        key = f"{entry.target}:{entry.idempotency_key}:{entry.id}"
        await outbox.mark_failed(key, "new ordinary error", permanent=False)
        failed = outbox.list()[0]
        assert failed.status == "failed"
        assert failed.uncertain is True
        assert await delivery.drain_pending() == (1, 0)
        assert adapter.reconcile_calls == 1
        assert len(adapter.calls) == 1
        assert outbox.list()[0].status == "sent"

    asyncio.run(run())


# ── Router propagation for outbox-owned sends ──────────────────────────


def test_router_propagates_uncertain_outbox_send_as_uncertain_error():
    from praisonai_bot.bots._resilience import UncertainDeliveryError
    from praisonai_bot.bots.delivery import DeliveryRouter

    class FailingBot:
        platform = "telegram"
        platform_capabilities = SimpleNamespace(
            max_message_length=4096, length_unit="codepoints"
        )

        async def send_message(self, channel_id, text, **kwargs):
            raise TimeoutError("read timed out")

    class BotOS:
        def get_bot(self, platform):
            return FailingBot()

        def list_bots(self):
            return ["telegram"]

    router = DeliveryRouter(BotOS())
    async def checkpoint(payload):
        return None

    async def run():
        # Ordinary router callers keep the boolean contract.
        assert await router.deliver("telegram:123", "hello") is False
        with pytest.raises(UncertainDeliveryError):
            await router.deliver(
                "telegram:123",
                "hello",
                _outbox_progress=({"text": "hello"}, checkpoint),
            )

    asyncio.run(run())
