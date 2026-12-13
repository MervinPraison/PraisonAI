import asyncio

import pytest

from praisonai_bot.bots._delivery import DurableDelivery
from praisonai_bot.bots._outbox import OutboundQueue
from praisonai_bot.bots._resilience import BackoffPolicy


class RecordingAdapter:
    def __init__(self):
        self.calls = []

    async def send_message(self, channel_id, content, *, idempotency_key=None):
        self.calls.append((channel_id, content, idempotency_key))


@pytest.mark.asyncio
async def test_concurrent_initial_sends_and_drain_share_one_claim(tmp_path):
    path = tmp_path / "outbox.sqlite"
    first_queue = OutboundQueue(path)
    second_queue = OutboundQueue(path)
    ready = asyncio.Event()
    release = asyncio.Event()

    class PausingAdapter(RecordingAdapter):
        async def send_message(self, channel_id, content, *, idempotency_key=None):
            await super().send_message(channel_id, content, idempotency_key=idempotency_key)
            if len(self.calls) == 1:
                ready.set()
                await release.wait()

    adapter = PausingAdapter()
    first = DurableDelivery(first_queue, adapter)
    second = DurableDelivery(second_queue, adapter)
    sender = asyncio.create_task(first.send("room", "reply", idempotency_key="k"))
    try:
        await asyncio.wait_for(ready.wait(), timeout=3)
        assert not await asyncio.wait_for(second.send("room", "reply", idempotency_key="k"), timeout=3)
        assert await second.drain_pending() == (0, 0)
    finally:
        release.set()
        assert await asyncio.wait_for(sender, timeout=3)
    assert await second.send("room", "reply", idempotency_key="k")
    assert adapter.calls == [("room", "reply", "k")]
    assert first_queue.status_for("k") == "sent"


@pytest.mark.asyncio
async def test_initial_send_respects_strict_lane_and_keeps_other_lanes_live(tmp_path):
    outbox = OutboundQueue(tmp_path / "outbox.sqlite", ordering="strict")
    adapter = RecordingAdapter()
    delivery = DurableDelivery(outbox, adapter)
    await outbox.enqueue("old", "room", {"content": "old", "idempotency_key": "old"})

    assert not await delivery.send("room", "new", idempotency_key="new")
    assert await delivery.send("other", "parallel", idempotency_key="other")
    assert outbox.status_for("new") == "pending"
    assert await delivery.drain_pending() == (1, 0)
    assert await delivery.drain_pending() == (1, 0)
    assert adapter.calls == [
        ("other", "parallel", "other"),
        ("room", "old", "old"),
        ("room", "new", "new"),
    ]


@pytest.mark.asyncio
async def test_idempotency_key_for_a_different_target_does_not_report_sent(tmp_path):
    outbox = OutboundQueue(tmp_path / "outbox.sqlite")
    adapter = RecordingAdapter()
    delivery = DurableDelivery(outbox, adapter)

    assert await delivery.send("one", "first", idempotency_key="k")
    assert not await delivery.send("two", "second", idempotency_key="k")
    assert adapter.calls == [("one", "first", "k")]


@pytest.mark.asyncio
async def test_cancelled_initial_send_is_recovered_by_existing_restart_path(tmp_path):
    ready = asyncio.Event()

    class CancelledAdapter:
        async def send_message(self, channel_id, content):
            ready.set()
            await asyncio.Future()

    path = tmp_path / "outbox.sqlite"
    outbox = OutboundQueue(path)
    delivery = DurableDelivery(outbox, CancelledAdapter())
    sender = asyncio.create_task(delivery.send("room", "reply", idempotency_key="k"))
    try:
        await asyncio.wait_for(ready.wait(), timeout=3)
        assert outbox.status_for("k") == "sending"
    finally:
        sender.cancel()
        with pytest.raises(asyncio.CancelledError):
            await sender

    reloaded = OutboundQueue(path, backoff=BackoffPolicy(initial_ms=0))
    assert reloaded.status_for("k") == "recovered"
    adapter = RecordingAdapter()
    assert await DurableDelivery(reloaded, adapter).drain_pending() == (1, 0)
    assert adapter.calls == [("room", "reply", "k")]


@pytest.mark.asyncio
async def test_custom_enqueue_override_retains_public_contract(tmp_path):
    class CustomOutbox(OutboundQueue):
        async def enqueue(self, idempotency_key, target, payload, metadata=None):
            self.seen_target = target
            return await super().enqueue(idempotency_key, target, payload, metadata)

    outbox = CustomOutbox(tmp_path / "outbox.sqlite")
    adapter = RecordingAdapter()
    assert await DurableDelivery(outbox, adapter).send("room", "reply", idempotency_key="key")
    assert outbox.seen_target == "room"
    assert adapter.calls == [("room", "reply", "key")]


@pytest.mark.asyncio
async def test_long_retry_after_is_saved_for_drain_instead_of_inline_retry(tmp_path):
    class ThrottledAdapter(RecordingAdapter):
        async def send_message(self, channel_id, content, *, idempotency_key=None):
            await super().send_message(channel_id, content, idempotency_key=idempotency_key)
            raise ConnectionError("temporarily unavailable; retry_after: 400")

    outbox = OutboundQueue(tmp_path / "outbox.sqlite")
    adapter = ThrottledAdapter()
    delivery = DurableDelivery(outbox, adapter, max_attempts=3)
    assert not await asyncio.wait_for(delivery.send("room", "reply", idempotency_key="k"), timeout=2)
    assert outbox.status_for("k") == "failed"
    assert "retry_after: 400" in outbox.list()[0].error
    assert await delivery.drain_pending() == (0, 0)
    assert adapter.calls == [("room", "reply", "k")]


@pytest.mark.asyncio
async def test_initial_attempt_timeout_marks_the_outcome_unknown(monkeypatch, tmp_path):
    started = asyncio.Event()

    class SlowAdapter(RecordingAdapter):
        async def send_message(self, channel_id, content, *, idempotency_key=None):
            await super().send_message(channel_id, content, idempotency_key=idempotency_key)
            started.set()
            await asyncio.Future()

    async def timeout_after_start(attempt, timeout):
        assert timeout > 0
        task = asyncio.create_task(attempt)
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        raise asyncio.TimeoutError

    monkeypatch.setattr(asyncio, "wait_for", timeout_after_start)
    outbox = OutboundQueue(tmp_path / "outbox.sqlite")
    adapter = SlowAdapter()
    assert not await DurableDelivery(outbox, adapter).send("room", "reply", idempotency_key="k")
    assert outbox.status_for("k") == "recovered"
    assert adapter.calls == [("room", "reply", "k")]


@pytest.mark.asyncio
async def test_transient_failure_still_retries_inline_when_the_claim_has_time(tmp_path):
    class OnceUnavailable(RecordingAdapter):
        async def send_message(self, channel_id, content, *, idempotency_key=None):
            await super().send_message(channel_id, content, idempotency_key=idempotency_key)
            if len(self.calls) == 1:
                raise ConnectionError("temporarily unavailable")

    outbox = OutboundQueue(tmp_path / "outbox.sqlite")
    adapter = OnceUnavailable()
    delivery = DurableDelivery(outbox, adapter, backoff=BackoffPolicy(initial_ms=0))
    assert await delivery.send("room", "reply", idempotency_key="k")
    assert outbox.status_for("k") == "sent"
    assert len(adapter.calls) == 2
