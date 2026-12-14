"""Durable delivery between a standalone scheduler and the resident gateway."""

import asyncio
from types import SimpleNamespace

import pytest

from praisonaiagents.scheduler.models import DeliveryTarget
from praisonai_bot.gateway import port_utils
from praisonai_bot.gateway.server import WebSocketGateway
from praisonai_bot.scheduler import _standalone_sender
from praisonai_bot.scheduler._delivery_handoff import ScheduledDeliveryHandoff
from praisonai_bot.scheduler.executor import ScheduledAgentExecutor


@pytest.fixture
def state_dir(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    return port_utils.resolve_state_dir()


class Adapter:
    is_running = True

    def __init__(self):
        self.messages = []

    async def send_message(self, channel_id, text, thread_id=None):
        self.messages.append((channel_id, text, thread_id))


@pytest.mark.asyncio
async def test_standalone_result_reaches_live_adapter(monkeypatch, state_dir):
    monkeypatch.setattr(_standalone_sender, "resolve_standalone_sender", lambda _: None)
    target = DeliveryTarget(channel="relay", channel_id="room:123", thread_id="thread")
    executor = ScheduledAgentExecutor(runner=None, agent_resolver=lambda _: None)
    job = SimpleNamespace(id="report", last_run_at=123)

    assert await executor._dispatch_delivery(target, "scheduled text", job=job) is None
    assert await executor._dispatch_delivery(target, "repeat", job=job) is None

    gateway = WebSocketGateway()
    adapter = Adapter()
    gateway._channel_bots["relay"] = adapter
    handoff = ScheduledDeliveryHandoff(state_dir)
    await gateway._drain_scheduled_deliveries(handoff)
    assert await executor._dispatch_delivery(target, "repeat", job=job) is True

    job.last_run_at = 124
    assert await executor._dispatch_delivery(target, "scheduled text", job=job) is None
    await gateway._drain_scheduled_deliveries(handoff)
    assert adapter.messages == [("room:123", "scheduled text", "thread")] * 2


@pytest.mark.asyncio
async def test_resident_gateway_takes_precedence_over_standalone_sender(monkeypatch, state_dir):
    sent = []

    async def standalone(target, text):
        sent.append((target, text))

    monkeypatch.setattr(
        _standalone_sender, "resolve_standalone_sender", lambda _: standalone,
    )
    target = DeliveryTarget(channel="whatsapp", channel_id="room")
    executor = ScheduledAgentExecutor(runner=None, agent_resolver=lambda _: None)
    assert await executor._dispatch_delivery(target, "no gateway") is True

    lock = port_utils.state_lock(state_dir)
    assert lock.acquire_lock("127.0.0.1", 8765)
    try:
        assert await executor._dispatch_delivery(target, "with gateway") is None
    finally:
        lock.release_lock()

    assert sent == [(target, "no gateway")]
    entry = ScheduledDeliveryHandoff(state_dir).claim_next(("whatsapp",))
    assert (entry.target, entry.text) == (target, "with gateway")


@pytest.mark.asyncio
async def test_concurrent_claims_and_restart_do_not_redispatch(state_dir):
    writer = ScheduledDeliveryHandoff(state_dir)
    target = DeliveryTarget(channel="relay", channel_id="room")
    assert writer.enqueue("original", target, "text", "external") == "pending"

    first = ScheduledDeliveryHandoff(state_dir)
    second = ScheduledDeliveryHandoff(state_dir)
    entries = await asyncio.gather(
        asyncio.to_thread(first.claim_next, ("relay",)),
        asyncio.to_thread(second.claim_next, ("relay",)),
    )
    claimed = [entry for entry in entries if entry is not None]
    assert len(claimed) == 1
    assert claimed[0].authored_by == "external"

    restarted = ScheduledDeliveryHandoff(state_dir)
    assert restarted.recover_claims() == 1
    assert restarted.enqueue("original", target, "repeat", "external") == "unknown"
    restarted.settle("original", "delivered")
    assert restarted.status("original") == "unknown"
    assert restarted.claim_next(("relay",)) is None


@pytest.mark.asyncio
async def test_gateway_waits_for_adapter_and_records_failed_delivery(state_dir):
    handoff = ScheduledDeliveryHandoff(state_dir)
    target = DeliveryTarget(channel="relay", channel_id="room")
    handoff.enqueue("key", target, "text", "agent")
    gateway = WebSocketGateway()
    failed = []

    class OfflineAdapter:
        is_running = False

        async def send_message(self, channel_id, text):
            failed.append(text)
            return False

    adapter = OfflineAdapter()
    gateway._channel_bots["relay"] = adapter
    await gateway._drain_scheduled_deliveries(handoff)
    assert handoff.status("key") == "pending"
    adapter.is_running = True
    await gateway._drain_scheduled_deliveries(handoff)
    await gateway._drain_scheduled_deliveries(handoff)
    assert failed == ["text"]
    assert handoff.status("key") == "failed"


@pytest.mark.asyncio
async def test_gateway_worker_settles_queued_delivery_after_restart(state_dir):
    handoff = ScheduledDeliveryHandoff(state_dir)
    target = DeliveryTarget(channel="relay", channel_id="room")
    handoff.enqueue("interrupted", target, "already attempted", "agent")
    assert handoff.claim_next(("relay",)).key == "interrupted"
    handoff.enqueue("pending", target, "still waiting", "agent")

    gateway = WebSocketGateway()
    adapter = Adapter()
    gateway._channel_bots["relay"] = adapter
    gateway._scheduled_delivery_task = asyncio.create_task(
        gateway._run_scheduled_delivery_handoff(),
    )
    async def wait_for_delivery():
        while await asyncio.to_thread(handoff.status, "pending") != "delivered":
            await asyncio.sleep(0.02)

    try:
        await asyncio.wait_for(wait_for_delivery(), timeout=5)
    finally:
        await gateway._cancel_scheduled_delivery_handoff()

    assert adapter.messages == [("room", "still waiting", None)]
    assert handoff.status("interrupted") == "unknown"
