#!/usr/bin/env python3
"""A retried multi-chunk reply resumes after the chunks that already landed."""

import asyncio
from contextlib import closing

from praisonaiagents.bots import PlatformCapabilities

from praisonai_bot.bots._delivery import DurableDelivery
from praisonai_bot.bots._outbox import OutboundQueue

TEXT = "first part one\n\nsecond part two\n\nthird part three"


class _FlakyAdapter:
    """Accepts chunks, but raises a transient error on the Nth send once."""

    def __init__(self, fail_on_call=None):
        self.received = []
        self.kwargs = []
        self.calls = 0
        self.fail_on_call = fail_on_call

    @property
    def platform_capabilities(self):
        return PlatformCapabilities(max_message_length=20)

    async def send_message(self, channel_id, content, idempotency_key=None, **kwargs):
        self.calls += 1
        if self.calls == self.fail_on_call:
            raise ConnectionError("network blip")
        self.received.append(content)
        self.kwargs.append(idempotency_key)
        return True


def _clear_backoff(queue):
    with queue._lock, closing(queue._connect()) as conn:
        conn.execute("UPDATE outbound_queue SET last_attempt = NULL")
        conn.commit()


def test_retry_resumes_from_first_undelivered_chunk(tmp_path):
    async def run():
        q = OutboundQueue(path=str(tmp_path / "outbox.sqlite"))
        adapter = _FlakyAdapter(fail_on_call=3)
        delivery = DurableDelivery(q, adapter, max_attempts=1)

        ok = await delivery.send("123", TEXT, idempotency_key="reply-1")
        assert ok is False
        assert adapter.received == ["first part one", "second part two"]

        _clear_backoff(q)
        assert await delivery.drain_pending() == (1, 0)
        # Only the undelivered chunk is sent on retry: no duplicated head.
        assert adapter.received == [
            "first part one",
            "second part two",
            "third part three",
        ]
        assert q.status_for("reply-1") == "sent"

    asyncio.run(run())


def test_idempotency_key_stamped_on_final_chunk_only(tmp_path):
    async def run():
        q = OutboundQueue(path=str(tmp_path / "outbox.sqlite"))
        adapter = _FlakyAdapter()
        delivery = DurableDelivery(q, adapter)

        assert await delivery.send("123", TEXT, idempotency_key="reply-2") is True
        assert len(adapter.received) == 3
        # was_delivered() on the key then confirms the whole reply landed.
        assert adapter.kwargs == [None, None, "reply-2"]

    asyncio.run(run())


def test_short_reply_is_sent_whole(tmp_path):
    async def run():
        q = OutboundQueue(path=str(tmp_path / "outbox.sqlite"))
        adapter = _FlakyAdapter()
        delivery = DurableDelivery(q, adapter)

        assert await delivery.send("123", "hi", idempotency_key="reply-3") is True
        assert adapter.received == ["hi"]
        assert adapter.kwargs == ["reply-3"]

    asyncio.run(run())
