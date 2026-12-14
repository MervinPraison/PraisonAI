"""Standalone scheduler to live gateway delivery (issue #6691)."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from praisonaiagents.scheduler.models import DeliveryTarget, Schedule, ScheduleJob
from praisonai_bot.gateway.port_utils import resolve_state_dir, state_lock
from praisonai_bot.gateway.server import WebSocketGateway
from praisonai_bot.scheduler import _standalone_sender
from praisonai_bot.scheduler._handoff import SQLiteHandoff
from praisonai_bot.scheduler.executor import ScheduledAgentExecutor


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ("HOME", "USERPROFILE", "PRAISONAI_HOME"):
        monkeypatch.setenv(name, str(tmp_path))
    monkeypatch.setenv("GATEWAY_AUTH_TOKEN", "test-only")
    monkeypatch.setattr("praisonai_bot.gateway.pairing._DEFAULT_STORE_DIR", str(tmp_path / "pairing"))
    return resolve_state_dir()


def job_for(destination):
    job = ScheduleJob(name="daily", schedule=Schedule(kind="every", every_seconds=60),
                      message="report", delivery=DeliveryTarget.parse(destination))
    job.last_run_at = 123.0
    job._run_counted = True
    return job


@pytest.mark.asyncio
async def test_offline_adapter_survives_tick_exit(home, monkeypatch):
    monkeypatch.setattr(_standalone_sender, "resolve_standalone_sender", lambda _: None)
    job = job_for("relay:room:42")
    executor = ScheduledAgentExecutor(Mock(), lambda _: SimpleNamespace(chat=lambda text: "news"))
    result = await executor._execute_one(job)
    assert not result.delivered and result.delivery_error is None

    gateway = WebSocketGateway()
    gateway._seed_continuable_session = Mock()
    gateway._channel_bots["relay"] = bot = Mock(send_message=AsyncMock(return_value=True))
    queue = SQLiteHandoff(home)
    await gateway._drain_handoff(queue)
    await gateway._drain_handoff(queue)
    bot.send_message.assert_awaited_once_with("room", "news", thread_id="42")
    assert queue.status(f"{job.id}:123.0") == "delivered"


@pytest.mark.asyncio
async def test_resident_gateway_beats_http_and_live_handler_still_wins(home, monkeypatch):
    sender = AsyncMock()
    monkeypatch.setattr(_standalone_sender, "resolve_standalone_sender", lambda _: sender)
    lock = state_lock(home)
    assert lock.acquire_lock("127.0.0.1", 8765)
    try:
        job = job_for("telegram:123")
        executor = ScheduledAgentExecutor(Mock(), lambda _: SimpleNamespace(chat=lambda text: "news"))
        result = await executor._execute_one(job)
        assert not result.delivered and result.delivery_error is None
        sender.assert_not_called()
        live = AsyncMock(return_value=True)
        direct = ScheduledAgentExecutor(
            Mock(), lambda _: SimpleNamespace(chat=lambda text: "news"), delivery_handler=live,
        )
        assert (await direct._execute_one(job_for("telegram:123"))).delivered
        live.assert_awaited_once()
    finally:
        lock.release_lock()
    # Replaying this occurrence after the gateway stops must not fall back to HTTP.
    await executor._execute_one(job)
    sender.assert_not_called()
    job.last_run_at = 124.0
    assert (await executor._execute_one(job)).delivered
    sender.assert_awaited_once()


@pytest.mark.asyncio
async def test_one_claim_across_connections_and_no_replay_after_crash(home):
    first, second = SQLiteHandoff(home), SQLiteHandoff(home)
    target = DeliveryTarget.parse("relay:room")
    first.enqueue(target, "first", idempotency_key="run")
    second.enqueue(target, "duplicate", idempotency_key="run")
    claims = await asyncio.gather(*(
        asyncio.to_thread(queue.claim_next, owner=owner, channels=("relay",))
        for queue, owner in ((first, "a"), (second, "b"))
    ))
    assert [row["text"] for row in claims if row] == ["first"]
    restarted = SQLiteHandoff(home)
    assert restarted.status("run") == "unknown"
    assert restarted.claim_next(owner="c", channels=("relay",)) is None
    restarted.settle("run", "delivered", owner="c")
    assert restarted.status("run") == "unknown"


@pytest.mark.asyncio
@pytest.mark.parametrize("accepted", [False, True])
async def test_adapter_outcome_and_media(home, accepted):
    queue = SQLiteHandoff(home)
    queue.enqueue(DeliveryTarget.parse("relay:room:17"), "report",
                  idempotency_key="run", media=["report.pdf"])
    gateway = WebSocketGateway()
    gateway._seed_continuable_session = Mock()
    gateway._channel_bots["relay"] = Mock(send_message=AsyncMock(return_value=accepted))
    router = gateway.delivery_router
    router.send_media = AsyncMock(return_value=True)
    await gateway._drain_handoff(queue)
    assert queue.status("run") == ("delivered" if accepted else "failed")
    if accepted:
        assert router.send_media.await_args.kwargs["origin"].thread_id == "17"
    else:
        router.send_media.assert_not_called()


@pytest.mark.asyncio
async def test_web_mode_uses_existing_session(home):
    from praisonai_bot.bots.whatsapp import WhatsAppBot

    gateway = WebSocketGateway()
    bot = WhatsAppBot(mode="web")
    bot._is_running = True
    bot._web_adapter = Mock(is_connected=False, send_message=AsyncMock(return_value="msg-id"))
    gateway._channel_bots["whatsapp"] = bot
    queue = SQLiteHandoff(home)
    queue.enqueue(DeliveryTarget.parse("whatsapp:123"), "report", idempotency_key="daily")
    await gateway._drain_handoff(queue)
    assert queue.status("daily") == "pending"
    bot._web_adapter.is_connected = True
    await gateway._drain_handoff(queue)
    bot._web_adapter.send_message.assert_awaited_once_with("123", "report")
    assert queue.status("daily") == "delivered"


@pytest.mark.asyncio
@pytest.mark.parametrize("token", ["origin", "relay:room:8"])
async def test_saved_route_reaches_named_adapter_after_temporary_drain(home, monkeypatch, token):
    job = job_for("relay:old")
    job.delivery.deliver = token
    job.delivery.continuable = False
    job.origin = DeliveryTarget.parse("relay:room:8")
    executor = ScheduledAgentExecutor(Mock(), lambda _: SimpleNamespace(chat=lambda text: "news"))
    await executor._execute_one(job)
    gateway = WebSocketGateway()
    gateway._is_running = gateway._draining = True
    gateway._channel_bots["work"] = bot = Mock(platform="relay", send_message=AsyncMock(return_value=True))
    gateway._seed_continuable_session = Mock()

    async def advance(_):
        if gateway._draining:
            gateway._draining = False
        else:
            gateway._is_running = False

    monkeypatch.setattr(asyncio, "sleep", advance)
    await gateway._run_handoff()
    bot.send_message.assert_awaited_once_with("room", "news", thread_id="8")
    target = gateway._seed_continuable_session.call_args.args[0]
    assert not target.continuable


@pytest.mark.asyncio
async def test_stop_joins_handoff_before_unlock(home):
    gateway = WebSocketGateway()
    task = asyncio.create_task(asyncio.Event().wait())
    gateway._is_running = True
    gateway._handoff_task = task
    released = []
    gateway._release_locks = lambda: released.append(task.done())
    try:
        await gateway.stop()
        assert released == [True]
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
