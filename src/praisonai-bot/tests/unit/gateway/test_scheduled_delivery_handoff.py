"""Durable delivery between a standalone scheduler and the resident gateway."""

import asyncio
from types import SimpleNamespace

import pytest

from praisonaiagents.scheduler.models import DeliveryTarget
from praisonai_bot.gateway import port_utils
from praisonai_bot.gateway.server import WebSocketGateway
from praisonai_bot.scheduler import _standalone_sender
from praisonai_bot.scheduler._delivery_handoff import ScheduledDeliveryHandoff
from praisonai_bot.scheduler.executor import ScheduledAgentExecutor, _QueuedDelivery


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

    first = await executor._dispatch_delivery(target, "scheduled text", job=job)
    assert isinstance(first, _QueuedDelivery)
    assert await executor._dispatch_delivery(target, "repeat", job=job) == first

    gateway = WebSocketGateway()
    adapter = Adapter()
    gateway._channel_bots["relay"] = adapter
    handoff = ScheduledDeliveryHandoff(state_dir)
    await gateway._drain_scheduled_deliveries(handoff)
    assert await executor._dispatch_delivery(target, "repeat", job=job) is True

    job.last_run_at = 124
    second = await executor._dispatch_delivery(target, "scheduled text", job=job)
    assert isinstance(second, _QueuedDelivery)
    assert second.key != first.key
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
        ScheduledDeliveryHandoff(state_dir).publish_channels(lock.get_lock_info(), ("whatsapp",))
        assert isinstance(
            await executor._dispatch_delivery(target, "with gateway"), _QueuedDelivery,
        )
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
    lock = port_utils.state_lock(state_dir)
    assert lock.acquire_lock("127.0.0.1", 8765)
    gateway._state_lock = lock
    gateway._scheduled_delivery_task = asyncio.create_task(
        gateway._run_scheduled_delivery_handoff(),
    )

    async def wait_for_delivery():
        while await asyncio.to_thread(handoff.status, "pending") != "delivered":
            await asyncio.sleep(0.02)

    try:
        await asyncio.wait_for(wait_for_delivery(), timeout=5)
        assert handoff.gateway_owns(lock.get_lock_info(), "relay")
    finally:
        await gateway._cancel_scheduled_delivery_handoff()
        try:
            assert lock.get_lock_info()["is_running"]
            assert not handoff.gateway_owns(lock.get_lock_info(), "relay")
        finally:
            lock.release_lock()
    assert adapter.messages == [("room", "still waiting", None)]
    assert handoff.status("interrupted") == "unknown"


@pytest.mark.asyncio
async def test_unrelated_gateway_does_not_block_working_standalone_sender(monkeypatch, state_dir):
    sent = []

    async def standalone(target, text):
        sent.append((target.channel, text))

    monkeypatch.setattr(_standalone_sender, "resolve_standalone_sender", lambda _: standalone)
    lock = port_utils.state_lock(state_dir)
    assert lock.acquire_lock("127.0.0.1", 8765)
    try:
        ScheduledDeliveryHandoff(state_dir).publish_channels(lock.get_lock_info(), ("slack",))
        executor = ScheduledAgentExecutor(runner=None, agent_resolver=lambda _: None)
        target = DeliveryTarget(channel="telegram", channel_id="room")
        assert await executor._dispatch_delivery(target, "standalone result") is True
    finally:
        lock.release_lock()

    assert sent == [("telegram", "standalone result")]


@pytest.mark.asyncio
async def test_handoff_home_chat_preserves_thread(state_dir):
    handoff = ScheduledDeliveryHandoff(state_dir)
    handoff.enqueue("threaded", DeliveryTarget(channel="relay", thread_id="42"), "text", "agent")
    gateway = WebSocketGateway()
    adapter = Adapter()
    gateway._channel_bots["relay"] = adapter
    gateway.delivery_router.directory.set_home_channel("relay", "home")

    await gateway._drain_scheduled_deliveries(handoff)

    assert adapter.messages == [("home", "text", "42")]


@pytest.mark.asyncio
async def test_whatsapp_handoff_uses_connected_web_session(state_dir):
    from unittest.mock import AsyncMock
    from praisonai_bot.bots.whatsapp import WhatsAppBot

    handoff = ScheduledDeliveryHandoff(state_dir)
    handoff.enqueue(
        "web", DeliveryTarget(channel="whatsapp", channel_id="room"), "text", "agent",
    )
    gateway = WebSocketGateway()
    bot = WhatsAppBot(mode="web")
    bot._is_running = True
    bot._web_adapter = SimpleNamespace(is_connected=True, send_message=AsyncMock(return_value="id"))
    gateway._channel_bots["whatsapp"] = bot

    await gateway._drain_scheduled_deliveries(handoff)

    bot._web_adapter.send_message.assert_awaited_once_with("room", "text")
    assert handoff.status("web") == "delivered"

    bot._web_adapter.send_message.return_value = None
    handoff.enqueue(
        "failed-web", DeliveryTarget(channel="whatsapp", channel_id="room"), "text", "agent",
    )
    await gateway._drain_scheduled_deliveries(handoff)
    assert handoff.status("failed-web") == "failed"


@pytest.mark.asyncio
async def test_failed_handoff_does_not_create_adapter_replay(state_dir):
    from unittest.mock import AsyncMock
    from praisonai_bot.bots._resilience import BackoffPolicy, deliver_with_retry

    parked = SimpleNamespace(enqueue_outbound=AsyncMock())

    class TelegramLikeAdapter:
        async def send_message(self, channel_id, text):
            return await deliver_with_retry(
                AsyncMock(side_effect=RuntimeError("send failed")),
                policy=BackoffPolicy(max_attempts=1),
                parked_store=parked,
                reply_data={"channel_id": channel_id, "reply_text": text},
            )

    handoff = ScheduledDeliveryHandoff(state_dir)
    handoff.enqueue(
        "no-replay", DeliveryTarget(channel="telegram", channel_id="room"), "text", "agent",
    )
    gateway = WebSocketGateway()
    gateway._channel_bots["telegram"] = TelegramLikeAdapter()

    await gateway._drain_scheduled_deliveries(handoff)

    assert handoff.status("no-replay") == "failed"
    parked.enqueue_outbound.assert_not_awaited()

    assert await gateway.delivery_router.deliver("telegram:room", "direct") is False
    parked.enqueue_outbound.assert_awaited_once()


@pytest.mark.asyncio
async def test_gateway_retries_settlement_without_sending_again(monkeypatch, state_dir):
    handoff = ScheduledDeliveryHandoff(state_dir)
    handoff.enqueue("key", DeliveryTarget(channel="relay", channel_id="room"), "report", "agent")
    gateway = WebSocketGateway()
    adapter = Adapter()
    gateway._channel_bots["relay"] = adapter
    settle = handoff.settle
    attempts = []

    def flaky_settle(key, status):
        attempts.append(status)
        if len(attempts) == 1:
            raise OSError("temporary disk error")
        settle(key, status)

    monkeypatch.setattr(handoff, "settle", flaky_settle)
    with pytest.raises(OSError, match="temporary disk error"):
        await gateway._drain_scheduled_deliveries(handoff)
    assert handoff.status("key") == "claimed"
    await gateway._drain_scheduled_deliveries(handoff)
    assert handoff.status("key") == "delivered"
    assert attempts == ["delivered", "delivered"]
    assert adapter.messages == [("room", "report", None)]


@pytest.mark.asyncio
async def test_corrupt_handoff_db_allows_only_fresh_standalone_delivery(monkeypatch, state_dir):
    import sqlite3
    from praisonaiagents.scheduler import Schedule, ScheduleJob, ScheduleRunner
    from praisonaiagents.scheduler.config_store import ConfigYamlScheduleStore

    handoff = ScheduledDeliveryHandoff(state_dir)
    handoff.path.parent.mkdir(parents=True, exist_ok=True)
    handoff.path.write_bytes(b"not a SQLite database")
    sent = []
    monkeypatch.setattr(
        _standalone_sender, "resolve_standalone_sender",
        lambda _: lambda target, text: sent.append((target.channel, text)),
    )

    store = ConfigYamlScheduleStore(str(state_dir / "config.yaml"))
    target = DeliveryTarget(channel="relay", channel_id="room")
    job = ScheduleJob(
        name="report", schedule=Schedule(kind="every", every_seconds=60),
        message="report", delivery=target,
    )
    store.add(job)
    agent = SimpleNamespace(chat=lambda text: text)
    executor = ScheduledAgentExecutor(ScheduleRunner(store), lambda _: agent)

    result, = await executor.tick_all()
    assert result.delivered
    with pytest.raises(sqlite3.DatabaseError):
        await executor._dispatch_delivery(target, "replayed", job=result.job)
    # A retiring one-shot may be reclaimed with the original occurrence ID.
    result.job._run_counted = True
    result.job._retiring = 2
    retried = await executor._execute_one(result.job)
    assert not retried.delivered
    assert retried.delivery_error
    assert sent == [("relay", "report")]


@pytest.mark.asyncio
@pytest.mark.parametrize("release_fails_once", [False, True])
async def test_shutdown_returns_unattempted_claim_to_pending(monkeypatch, state_dir, release_fails_once):
    import threading

    handoff = ScheduledDeliveryHandoff(state_dir)
    handoff.enqueue("key", DeliveryTarget(channel="relay", channel_id="room"), "report", "agent")
    gateway = WebSocketGateway()
    adapter = Adapter()
    gateway._channel_bots["relay"] = adapter
    lock = port_utils.state_lock(state_dir)
    assert lock.acquire_lock("127.0.0.1", 8765)
    gateway._state_lock = lock
    claim = ScheduledDeliveryHandoff.claim_next
    claimed = threading.Event()
    release = threading.Event()

    def held_claim(self, channels):
        entry = claim(self, channels)
        claimed.set()
        assert release.wait(5)
        return entry

    release_claim = ScheduledDeliveryHandoff.release_unattempted_claim
    release_attempts = 0

    def release_unattempted(self, key):
        nonlocal release_attempts
        release_attempts += 1
        if release_fails_once and release_attempts == 1:
            raise OSError("temporary storage failure")
        release_claim(self, key)

    monkeypatch.setattr(ScheduledDeliveryHandoff, "claim_next", held_claim)
    monkeypatch.setattr(ScheduledDeliveryHandoff, "release_unattempted_claim", release_unattempted)
    gateway._scheduled_delivery_task = asyncio.create_task(
        gateway._drain_scheduled_deliveries(handoff),
    )
    try:
        assert await asyncio.to_thread(claimed.wait, 5)
        shutdown = asyncio.create_task(gateway._cancel_scheduled_delivery_handoff())
        await asyncio.sleep(0)
        release.set()
        await shutdown
        if release_fails_once:
            assert handoff.status("key") == "claimed"
            await gateway._cancel_scheduled_delivery_handoff()
        assert handoff.status("key") == "pending"
        assert handoff.recover_claims() == 0
        assert not adapter.messages
        await gateway._drain_scheduled_deliveries(handoff)
        assert adapter.messages == [("room", "report", None)]
    finally:
        release.set()
        await gateway._cancel_scheduled_delivery_handoff()
        lock.release_lock()
