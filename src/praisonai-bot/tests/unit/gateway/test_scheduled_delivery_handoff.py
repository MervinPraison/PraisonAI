"""Durable delivery between a standalone scheduler and the resident gateway."""

import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from praisonaiagents.scheduler.models import DeliveryTarget
from praisonai_bot.gateway import port_utils
from praisonai_bot.gateway.server import WebSocketGateway
from praisonai_bot.scheduler import _standalone_sender
from praisonai_bot.scheduler._delivery_handoff import ScheduledDeliveryHandoff
from praisonai_bot.scheduler.executor import JobResult, ScheduledAgentExecutor


@pytest.fixture(autouse=True)
def state_dir(monkeypatch, tmp_path):
    monkeypatch.setattr("praisonai_bot.gateway.pairing._DEFAULT_STORE_DIR", str(tmp_path / "pairing"))
    monkeypatch.setattr(_standalone_sender, "resolve_standalone_sender", lambda _: None)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("GATEWAY_AUTH_TOKEN", "isolated-test-token")
    return port_utils.resolve_state_dir()


class Adapter:
    is_running = True

    def __init__(self):
        self.messages = []

    async def send_message(self, channel_id, text, thread_id=None):
        self.messages.append((channel_id, text, thread_id))


@pytest.mark.asyncio
async def test_standalone_result_reaches_live_adapter(monkeypatch, state_dir):
    target = DeliveryTarget(channel="relay", channel_id="room:123", thread_id="thread")
    executor = ScheduledAgentExecutor(runner=None, agent_resolver=lambda _: None)
    job = SimpleNamespace(id="report", last_run_at=123, delivery=target, _run_counted=True)

    async def run():
        result = JobResult(job=job)
        await executor._deliver_result(result, "scheduled text")
        return result

    first = await run()
    assert first.delivery_queued and not first.delivered
    assert (await run()).delivery_handoff_id == first.delivery_handoff_id

    # The gateway may reclaim a one-shot that crashed after enqueue.
    live = AsyncMock()
    recovery = ScheduledAgentExecutor(runner=None, agent_resolver=lambda _: None, delivery_handler=live)
    job._retiring = 2
    recovered = JobResult(job=job)
    await recovery._deliver_result(recovered, "different retry output")
    assert recovered.delivery_handoff_id is None and not recovered.delivered
    live.assert_not_called()
    job._retiring = 0

    gateway = WebSocketGateway()
    adapter = Adapter()
    gateway._channel_bots["relay"] = adapter
    handoff = ScheduledDeliveryHandoff(state_dir)
    await gateway._drain_scheduled_deliveries(handoff)
    assert (await run()).delivered
    job._retiring = 2
    retried = await run()
    assert not retried.delivered and retried.delivery_handoff_id is None
    job._retiring = 0

    job.last_run_at = 124
    second = await run()
    assert second.delivery_queued
    assert second.delivery_handoff_id != first.delivery_handoff_id
    await gateway._drain_scheduled_deliveries(handoff)
    assert adapter.messages == [("room:123", "scheduled text", "thread")] * 2


@pytest.mark.asyncio
@pytest.mark.parametrize("token, thread", [("relay:new:17", "17"), ("relay:new", None), ("origin", "42")])
async def test_route_token_overrides_stale_destination(state_dir, token, thread):
    target = DeliveryTarget.from_dict({
        "channel": "telegram", "channel_id": "old", "thread_id": "stale", "deliver": token,
    })
    job = SimpleNamespace(id="report", delivery=target, origin=DeliveryTarget.parse("relay:new:42"))
    result = JobResult(job=job)
    executor = ScheduledAgentExecutor(runner=None, agent_resolver=lambda _: None)
    await executor._deliver_result(result, "report")
    gateway = WebSocketGateway()
    gateway._channel_bots["relay"] = adapter = Adapter()
    await gateway._drain_scheduled_deliveries(ScheduledDeliveryHandoff(state_dir))
    assert adapter.messages == [("new", "report", thread)]


@pytest.mark.asyncio
async def test_origin_requires_saved_destination(state_dir):
    result = JobResult(job=SimpleNamespace(id="report", delivery=DeliveryTarget.parse("origin")))
    executor = ScheduledAgentExecutor(runner=None, agent_resolver=lambda _: None)
    await executor._deliver_result(result, "report")
    assert "saved origin" in result.delivery_error
    assert not result.delivery_queued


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
    job = SimpleNamespace(id="report", delivery=target)
    result = JobResult(job=job)
    await executor._deliver_result(result, "no gateway")
    assert result.delivered

    lock = port_utils.state_lock(state_dir)
    assert lock.acquire_lock("127.0.0.1", 8765)
    try:
        ScheduledDeliveryHandoff(state_dir).publish_channels(lock.get_lock_info(), ("whatsapp",))
        queued = JobResult(job=job)
        await executor._deliver_result(queued, "with gateway")
        assert queued.delivery_queued
        monkeypatch.setenv("WHATSAPP_HOME_CHANNEL", "scheduler-home")
        job.delivery = DeliveryTarget.parse("whatsapp")
        await executor._deliver_result(JobResult(job=job), "bare target")
    finally:
        lock.release_lock()

    assert sent == [(target, "no gateway")]
    gateway = WebSocketGateway()
    gateway._channel_bots["whatsapp"] = adapter = Adapter()
    await gateway._drain_scheduled_deliveries(ScheduledDeliveryHandoff(state_dir))
    assert adapter.messages == [("room", "with gateway", None), ("scheduler-home", "bare target", None)]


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
@pytest.mark.parametrize("snapshot_writable", [True, False])
async def test_gateway_worker_settles_queued_delivery_after_restart(state_dir, snapshot_writable, monkeypatch):
    if not snapshot_writable:
        monkeypatch.setattr(ScheduledDeliveryHandoff, "publish_channels", Mock(side_effect=PermissionError))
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
        assert handoff.gateway_owns(lock.get_lock_info(), "relay") is snapshot_writable
    finally:
        await gateway._stop_scheduled_delivery_handoff()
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
        result = JobResult(job=SimpleNamespace(id="report", delivery=target))
        await executor._deliver_result(result, "standalone result")
        assert result.delivered
    finally:
        lock.release_lock()

    assert sent == [("telegram", "standalone result")]


@pytest.mark.asyncio
@pytest.mark.parametrize("home_key", ["relay", "personal"])
async def test_handoff_home_chat_preserves_thread(state_dir, home_key):
    handoff = ScheduledDeliveryHandoff(state_dir)
    handoff.enqueue("threaded", DeliveryTarget(channel="relay", thread_id="42"), "text", "agent")
    gateway = WebSocketGateway()
    adapter = Adapter()
    adapter.platform = "relay"
    gateway._channel_bots["personal"] = adapter
    gateway.delivery_router.directory.set_home_channel(home_key, "home")

    await gateway._drain_scheduled_deliveries(handoff)

    assert adapter.messages == [("home", "text", "42")]


@pytest.mark.asyncio
async def test_whatsapp_handoff_uses_connected_web_session(state_dir, monkeypatch):
    from praisonai_bot.bots.whatsapp import WhatsAppBot

    handoff = ScheduledDeliveryHandoff(state_dir)
    handoff.enqueue(
        "web", DeliveryTarget(channel="whatsapp", channel_id="room"), "text", "agent",
    )
    gateway = WebSocketGateway()
    bot = WhatsAppBot(mode="web")
    bot._is_running = True
    bot._web_adapter = SimpleNamespace(is_connected=True, send_message=AsyncMock(return_value="id"))
    gateway._channel_bots["personal"] = bot
    assert gateway._scheduled_channels()["whatsapp"] == "personal"
    with pytest.raises(ValueError, match="non-empty"):
        await bot.send_message("room", "")
    bot._web_adapter.send_message.assert_not_awaited()

    await gateway._drain_scheduled_deliveries(handoff)

    bot._web_adapter.send_message.assert_awaited_once_with("room", "text")
    assert handoff.status("web") == "delivered"

    bot._web_adapter.send_message.return_value = None
    handoff.enqueue(
        "failed-web", DeliveryTarget(channel="whatsapp", channel_id="room"), "text", "agent",
    )
    await gateway._drain_scheduled_deliveries(handoff)
    assert handoff.status("failed-web") == "failed"

    # Exercise the real Web adapter's exception handler without a live account.
    from praisonai_bot.bots._whatsapp_web_adapter import WhatsAppWebAdapter
    web = WhatsAppWebAdapter()
    web._is_connected = True
    web._client = SimpleNamespace(send_message=AsyncMock(side_effect=asyncio.TimeoutError))
    monkeypatch.setitem(sys.modules, "neonize.utils", SimpleNamespace(build_jid=lambda u, s: (u, s)))
    bot._web_adapter = web
    handoff.enqueue("timeout-web", DeliveryTarget(channel="whatsapp", channel_id="123"), "text", "agent")
    await gateway._drain_scheduled_deliveries(handoff)
    assert handoff.status("timeout-web") == "unknown"
    web._client.send_message.assert_awaited_once()


@pytest.mark.asyncio
async def test_failed_handoff_does_not_create_adapter_replay(state_dir):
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
    replay = JobResult(job=result.job)
    await executor._deliver_result(replay, "replayed")
    assert replay.delivery_error and not replay.delivered
    # A retiring one-shot may be reclaimed with the original occurrence ID.
    result.job._run_counted = True
    result.job._retiring = 2
    retried = await executor._execute_one(result.job)
    assert not retried.delivered
    assert retried.delivery_error
    assert sent == [("relay", "report")]

    # Legacy runners only set last_run_at after a run, never a claim marker.
    legacy_job = SimpleNamespace(id="legacy", delivery=target, last_run_at=123)
    fresh = JobResult(job=legacy_job)
    await executor._deliver_result(fresh, "next occurrence")
    assert fresh.delivered and sent[-1] == ("relay", "next occurrence")


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["shutdown", "reload", "expired", "disconnected", "paused", "cancelled"])
async def test_inflight_claim_finishes_before_channel_teardown(monkeypatch, state_dir, operation):
    import threading

    handoff = ScheduledDeliveryHandoff(state_dir)
    target = DeliveryTarget(channel="relay", channel_id="room")
    for key in ("first", "second"):
        handoff.enqueue(key, target, key, "agent")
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

    monkeypatch.setattr(ScheduledDeliveryHandoff, "claim_next", held_claim)
    gateway._scheduled_delivery_task = asyncio.create_task(gateway._run_scheduled_delivery_handoff())
    try:
        assert await asyncio.to_thread(claimed.wait, 5)
        if operation != "reload":
            if operation == "expired":
                gateway._shutdown_deadline_at = 0
            teardown = asyncio.create_task(gateway._stop_scheduled_delivery_handoff())
            await asyncio.wait_for(gateway._scheduled_delivery_stop.wait(), timeout=2)
        else:
            async def remove_channel(path):
                gateway._channel_bots.clear()

            monkeypatch.setattr(gateway, "_reload_config_locked", remove_channel)
            teardown = asyncio.create_task(gateway.reload_config("gateway.yaml"))
            await asyncio.sleep(0)
            assert not teardown.done()
        if operation == "disconnected":
            adapter.is_running = False
        if operation == "paused":
            monkeypatch.setattr(gateway._channel_supervisor, "get_status", lambda _: SimpleNamespace(manual_pause=True))
        if operation == "cancelled":
            teardown.cancel()
            await asyncio.sleep(0)
            assert not teardown.done()
        release.set()
        if operation == "cancelled":
            with pytest.raises(asyncio.CancelledError):
                await teardown
            assert gateway._scheduled_delivery_task is None
        else:
            await teardown
        await gateway._stop_scheduled_delivery_handoff()
        if operation in ("expired", "disconnected", "paused"):
            assert handoff.status("first") == "pending"
            assert not adapter.messages
            first = handoff.claim_next(("relay",))
            assert (first.key, first.text) == ("first", "first")
            return
        assert handoff.status("first") == "delivered"
        assert handoff.status("second") == "pending"
        assert adapter.messages == [("room", "first", None)]
    finally:
        release.set()
        await gateway._stop_scheduled_delivery_handoff()
        lock.release_lock()


@pytest.mark.asyncio
@pytest.mark.parametrize("supervisor", [True, False])
async def test_shutdown_deadline_interrupts_only_the_send(state_dir, supervisor):
    import time

    handoff = ScheduledDeliveryHandoff(state_dir)
    handoff.enqueue("slow", DeliveryTarget(channel="relay", channel_id="room"), "text", "agent")
    gateway = WebSocketGateway()
    gateway._channel_bots["relay"] = Adapter()
    started = asyncio.Event()

    async def slow_send(entry, channel):
        started.set()
        await asyncio.Event().wait()

    gateway._send_handoff = slow_send
    gateway._scheduled_delivery_task = asyncio.create_task(gateway._drain_scheduled_deliveries(handoff))
    await asyncio.wait_for(started.wait(), timeout=5)
    if supervisor:
        gateway._watchdog = SimpleNamespace(policy=SimpleNamespace(shutdown_grace_s=1))
    else:
        gateway._shutdown_deadline_at = time.monotonic() + 1
    await asyncio.wait_for(gateway._stop_scheduled_delivery_handoff(), timeout=2)
    assert handoff.status("slow") == "unknown"
    assert handoff.claim_next(("relay",)) is None


def test_ambiguous_platform_requires_explicit_channel_name():
    gateway = WebSocketGateway()
    gateway._channel_bots.update({
        "work": SimpleNamespace(platform="whatsapp"),
        "personal": SimpleNamespace(platform="whatsapp"),
    })
    assert gateway._scheduled_channels() == {"work": "work", "personal": "personal"}
    gateway._channel_bots["WhatsApp"] = SimpleNamespace(platform="whatsapp")
    assert gateway._scheduled_channels()["whatsapp"] == "WhatsApp"
    gateway._channel_bots = {"whatsapp": Adapter(), "WhatsApp": Adapter()}
    assert gateway._scheduled_channels()["whatsapp"] == "whatsapp"


@pytest.mark.asyncio
async def test_suppression_does_not_create_a_delivery_receipt_or_session(state_dir):
    handoff = ScheduledDeliveryHandoff(state_dir)
    handoff.enqueue("quiet", DeliveryTarget(channel="relay", channel_id="room"), "text", "agent")
    gateway = WebSocketGateway()
    adapter = Adapter()
    adapter.platform = "relay"
    gateway._channel_bots["personal"] = adapter
    gateway._seed_continuable_session = Mock()
    gateway.delivery_router.set_notifications({
        "defaults": {"categories": ["agent_finished"]},
        "recipients": {"relay:room": {"categories": []}},
    })

    await gateway._drain_scheduled_deliveries(handoff)

    assert handoff.status("quiet") == "suppressed"
    assert not adapter.messages
    gateway._seed_continuable_session.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("thread", [None, "42"])
async def test_saved_standalone_home_survives_handoff(state_dir, thread):
    path = state_dir / "state" / "home_channels.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{"telegram":{"chat_id":"saved","thread_id":"17"}}')
    handoff = ScheduledDeliveryHandoff(state_dir)
    handoff.enqueue("home", DeliveryTarget(channel="telegram", thread_id=thread), "report", "agent")
    gateway = WebSocketGateway()
    gateway._channel_bots["telegram"] = adapter = Adapter()
    await gateway._drain_scheduled_deliveries(handoff)
    assert adapter.messages == [("saved", "report", thread or "17")]


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout", [False, True])
@pytest.mark.parametrize("standalone", [False, True])
async def test_recovery_after_direct_one_shot_does_not_send_twice(monkeypatch, state_dir, timeout, standalone):
    job = SimpleNamespace(id="once", delivery=DeliveryTarget(channel="relay", channel_id="room"),
                          _retiring=1, last_run_at=123, _run_counted=True)
    handoff = ScheduledDeliveryHandoff(state_dir)

    async def send(target, text):
        # A concurrent gateway startup must not finalize the active direct send.
        assert handoff.recover_claims() == 0
        if timeout:
            raise asyncio.TimeoutError
        return True

    handler = AsyncMock(side_effect=send)
    if standalone:
        monkeypatch.setattr(_standalone_sender, "resolve_standalone_sender", lambda _: handler)
    executor = ScheduledAgentExecutor(None, lambda _: None, delivery_handler=None if standalone else handler)
    first = JobResult(job=job)
    await executor._deliver_result(first, "original")
    assert first.delivered is not timeout
    assert handoff.status("once:123:result") == ("unknown" if timeout else "delivered")

    # Crash after sending but before mark_run. A different process reclaims it.
    job._retiring = 2
    retry = JobResult(job=job)
    await ScheduledAgentExecutor(None, lambda _: None)._deliver_result(retry, "different")
    assert not retry.delivered and not retry.delivery_queued
    handler.assert_awaited_once()
    assert handoff.claim_next(("relay",)) is None


@pytest.mark.asyncio
async def test_transient_send_result_stays_uncertain(state_dir):
    from praisonaiagents.bots.base import SendErrorKind, SendResult

    handoff = ScheduledDeliveryHandoff(state_dir)
    handoff.enqueue("timeout", DeliveryTarget(channel="relay", channel_id="room"), "text", "agent")
    gateway = WebSocketGateway()
    gateway._channel_bots["relay"] = adapter = Adapter()
    adapter.send_message = AsyncMock(return_value=SendResult(ok=False, error_kind=SendErrorKind.TRANSIENT))
    await gateway._drain_scheduled_deliveries(handoff)
    assert handoff.status("timeout") == "unknown"
    adapter.send_message.assert_awaited_once()


@pytest.mark.asyncio
async def test_alias_stays_with_the_advertised_account(state_dir):
    gateway = WebSocketGateway()
    handoff = ScheduledDeliveryHandoff(state_dir)
    work, personal = Adapter(), Adapter()
    work.platform = personal.platform = "relay"
    gateway._channel_bots["work"] = work
    lock = port_utils.state_lock(state_dir)
    assert lock.acquire_lock("127.0.0.1", 8765)
    try:
        handoff.publish_channels(lock.get_lock_info(), gateway._scheduled_channels())
        target = DeliveryTarget(channel="relay", channel_id="room")
        handoff.route_result("job", target, "text", "agent", standalone=False, fresh=True)
    finally:
        lock.release_lock()
    gateway._channel_bots.clear()
    gateway._channel_bots["personal"] = personal
    await gateway._drain_scheduled_deliveries(handoff)
    assert not personal.messages and handoff.status("job") == "pending"
    gateway._channel_bots.clear()
    gateway._channel_bots["work"] = work
    await gateway._drain_scheduled_deliveries(handoff)
    assert work.messages == [("room", "text", None)]


@pytest.mark.asyncio
async def test_exact_case_and_cancellation_before_direct_send(state_dir, monkeypatch):
    import threading

    reserved, release = threading.Event(), threading.Event()
    original = ScheduledDeliveryHandoff._reserve_direct

    def reserve(self, *args):
        won = original(self, *args)
        reserved.set()
        assert release.wait(5)
        return won

    monkeypatch.setattr(ScheduledDeliveryHandoff, "_reserve_direct", reserve)
    target = DeliveryTarget(channel="Work", channel_id="room")
    job = SimpleNamespace(id="once", delivery=target, _retiring=1, last_run_at=123, _run_counted=True)
    handler = AsyncMock()
    executor = ScheduledAgentExecutor(None, lambda _: None, delivery_handler=handler)
    task = asyncio.create_task(executor._deliver_result(JobResult(job=job), "report"))
    try:
        assert await asyncio.to_thread(reserved.wait, 5)
        task.cancel()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    handler.assert_not_called()
    gateway = WebSocketGateway()
    gateway._channel_bots.update({"Work": Adapter(), "work": Adapter()})
    await gateway._drain_scheduled_deliveries(ScheduledDeliveryHandoff(state_dir))
    assert gateway._channel_bots["Work"].messages == [("room", "report", None)]
    assert not gateway._channel_bots["work"].messages
