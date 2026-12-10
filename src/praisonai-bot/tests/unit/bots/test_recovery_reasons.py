#!/usr/bin/env python3
"""Recovered re-sends are labelled by default, with a reason (Issue #7081)."""

import asyncio
from contextlib import closing

from praisonai_bot.bots._delivery import (
    RECOVERED_PREFIX,
    RECOVERY_MARKERS,
    DurableDelivery,
    RecoveryReason,
    _annotate_recovered_payload,
)
from praisonai_bot.bots._durable_adapter import DurableAdapterMixin
from praisonai_bot.bots._outbox import OutboundQueue


class _Adapter:
    def __init__(self):
        self.received = []

    async def send_message(self, channel_id, content, **kwargs):
        self.received.append(content)
        return True


def _seed_recovered(path, error=None):
    """Enqueue one message, force it in flight, and reopen (simulated crash)."""

    async def seed():
        q1 = OutboundQueue(path=str(path))
        key = await q1.enqueue(
            "msg-1",
            "telegram:123",
            {"content": "hello", "kwargs": {}, "idempotency_key": "msg-1"},
        )
        entry_id = int(key.split(":")[-1])
        with q1._lock, closing(q1._connect()) as conn:
            conn.execute(
                "UPDATE outbound_queue SET status='sending', error=? WHERE id=?",
                (error, entry_id),
            )
            conn.commit()

    asyncio.run(seed())
    return OutboundQueue(path=str(path))


def test_restart_resend_labelled_by_default(tmp_path):
    q = _seed_recovered(tmp_path / "o.sqlite")
    adapter = _Adapter()
    delivery = DurableDelivery(q, adapter, platform="telegram")  # default on

    assert asyncio.run(delivery.drain_pending()) == (1, 0)
    assert adapter.received == [f"{RECOVERED_PREFIX}hello"]


def test_reconnect_resend_uses_reconnect_marker(tmp_path):
    q = _seed_recovered(tmp_path / "o.sqlite")
    adapter = _Adapter()
    delivery = DurableDelivery(q, adapter, platform="telegram")

    assert asyncio.run(delivery.drain_pending(reconnect=True)) == (1, 0)
    assert adapter.received == [
        f"{RECOVERY_MARKERS[RecoveryReason.RECONNECT]}hello"
    ]


def test_rate_limited_resend_uses_rate_limit_marker(tmp_path):
    q = _seed_recovered(tmp_path / "o.sqlite", error="429 Too Many Requests [retry_after: 0]")
    adapter = _Adapter()
    delivery = DurableDelivery(q, adapter, platform="telegram")

    assert asyncio.run(delivery.drain_pending(reconnect=True)) == (1, 0)
    assert adapter.received == [
        f"{RECOVERY_MARKERS[RecoveryReason.RATE_LIMIT]}hello"
    ]


def test_opt_out_sends_silently(tmp_path):
    q = _seed_recovered(tmp_path / "o.sqlite")
    adapter = _Adapter()
    delivery = DurableDelivery(q, adapter, platform="telegram", mark_recovered=False)

    assert asyncio.run(delivery.drain_pending()) == (1, 0)
    assert adapter.received == ["hello"]


def test_fresh_pending_entry_is_not_labelled(tmp_path):
    q = OutboundQueue(path=str(tmp_path / "o.sqlite"))
    asyncio.run(q.enqueue("m", "telegram:1", {"content": "fresh", "kwargs": {}}))
    adapter = _Adapter()

    assert asyncio.run(DurableDelivery(q, adapter, platform="telegram").drain_pending()) == (1, 0)
    assert adapter.received == ["fresh"]


def test_annotation_is_not_stacked_and_skips_non_text():
    labelled = {"content": f"{RECOVERY_MARKERS[RecoveryReason.RECONNECT]}x"}
    assert _annotate_recovered_payload(None, labelled, RecoveryReason.RESTART) is labelled
    media = {"content": {"photo": "id"}}
    assert _annotate_recovered_payload(None, media, RecoveryReason.RESTART) is media


def test_supervisor_passes_reconnect_only_when_accepted():
    from praisonai_bot.gateway.supervisor import ChannelSupervisor

    seen = []

    class _New:
        async def drain_outbox(self, *, reconnect=False):
            seen.append(("new", reconnect))
            return (0, 0)

    class _Legacy:
        async def drain_outbox(self):
            seen.append(("legacy", None))
            return (0, 0)

    sup = ChannelSupervisor()
    asyncio.run(sup._on_channel_recovered("a", _New()))
    asyncio.run(sup._on_channel_recovered("b", _Legacy()))
    assert seen == [("new", True), ("legacy", None)]


def test_mixin_defaults_to_labelling_and_forwards_reconnect(tmp_path):
    class _Bot(DurableAdapterMixin, _Adapter):
        pass

    path = tmp_path / "o.sqlite"
    _seed_recovered(path)
    bot = _Bot()
    bot.setup_durable_delivery(outbox_path=str(path), platform="telegram")
    assert bot.durable_delivery.mark_recovered is True

    assert asyncio.run(bot.drain_outbox(reconnect=True)) == (1, 0)
    assert bot.received == [f"{RECOVERY_MARKERS[RecoveryReason.RECONNECT]}hello"]
