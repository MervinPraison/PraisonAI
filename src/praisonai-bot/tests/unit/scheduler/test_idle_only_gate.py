"""Scheduled turns with ``idle_only`` skip while the target session is active."""

from unittest.mock import Mock

import pytest

from praisonaiagents.scheduler.models import DeliveryTarget, ScheduleJob
from praisonai_bot.scheduler.executor import ScheduledAgentExecutor


class Probe:
    def __init__(self, busy=False, gap=None, error=None):
        self.busy, self.gap, self.error = busy, gap, error

    def is_session_busy(self, session_id, channel=None):
        if self.error:
            raise self.error
        return self.busy

    def seconds_since_activity(self, session_id, channel=None):
        return self.gap


def make_job(**overrides):
    fields = dict(
        name="digest", message="Summarise news", session_target="main",
        delivery=DeliveryTarget(channel="telegram", channel_id="1", session_id="live"),
        idle_only=True,
    )
    fields.update(overrides)
    return ScheduleJob(**fields)


@pytest.fixture(autouse=True)
def isolated_project(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))


@pytest.fixture
def run():
    async def _run(job, probe):
        # Exercise scheduling and delivery without creating a provider client.
        agent = Mock(spec=["chat", "tools"])
        agent.chat.return_value = "digest ready"
        agent.tools = []
        delivered = []
        runner = Mock(spec=["mark_run"])
        executor = ScheduledAgentExecutor(
            runner,
            agent_resolver=lambda agent_id: agent,
            delivery_handler=lambda target, text: delivered.append(text),
            session_activity=probe,
        )
        result = await executor._execute_one(job)
        return result, agent, delivered, runner

    return _run


@pytest.mark.asyncio
@pytest.mark.parametrize("probe", [Probe(busy=True), Probe(gap=10.0)])
async def test_active_session_skips_without_a_model_turn(run, probe):
    result, agent, delivered, runner = await run(make_job(), probe)

    assert result.status == "skipped"
    assert result.error == "session_active"
    assert agent.chat.call_count == 0
    assert delivered == []
    assert runner.mark_run.call_args.kwargs["status"] == "skipped"


@pytest.mark.asyncio
@pytest.mark.parametrize("job, probe", [
    (make_job(), Probe(gap=61.0)),
    (make_job(), Probe(gap=None)),
    (make_job(idle_threshold_seconds=5), Probe(gap=10.0)),
    (make_job(idle_only=False), Probe(busy=True)),
    (make_job(delivery=None), Probe(busy=True)),
    (make_job(), None),
    (make_job(), Probe(error=RuntimeError("probe down"))),
])
async def test_idle_or_unprovable_session_runs(run, job, probe):
    result, agent, delivered, _ = await run(job, probe)

    assert result.status == "succeeded"
    assert agent.chat.call_count == 1
    assert delivered == (["digest ready"] if job.delivery else [])


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", [None, "cli"])
async def test_turn_started_during_condition_is_respected(backend):
    from praisonaiagents.scheduler.protocols import GateResult

    probe = Probe()

    class Condition:
        def should_run(self, job):
            probe.busy = True
            return GateResult(run=True)

    agent = Mock()
    executor = ScheduledAgentExecutor(
        Mock(spec=["mark_run"]), agent_resolver=lambda _: agent,
        session_activity=probe, condition_resolver=lambda _: Condition(),
    )
    result = await executor._execute_one(make_job(backend=backend))
    assert (result.status, result.error) == ("skipped", "session_active")
    agent.chat.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("max_runs", [1, 2])
async def test_gateway_tick_observes_the_target_session(monkeypatch, tmp_path, max_runs):
    import asyncio

    import praisonaiagents.scheduler as scheduler
    from praisonaiagents.scheduler.store import FileScheduleStore
    from praisonai_bot.gateway.server import GatewaySession, WebSocketGateway
    from praisonai_bot.scheduler.config_loader import schedule_job_from_config

    store = FileScheduleStore(store_dir=str(tmp_path))
    monkeypatch.setattr(scheduler, "get_default_store", lambda: store)
    gateway = WebSocketGateway()
    gateway._sessions["live"] = GatewaySession("live", "agent", _is_executing=True)
    agent = Mock()
    agent.chat.return_value = "digest"
    gateway._agents["agent"] = agent
    job = schedule_job_from_config("digest", {
        "every": "10s", "prompt": "news", "agent": "agent",
        "session_target": "main", "idle_only": True, "idle_threshold_seconds": 0,
        "deliver": {"channel": "telegram", "channel_id": "1", "session_id": "live"},
    })
    assert job.session_target == "main"
    job.max_runs = max_runs
    store.add(job)
    finished = asyncio.Event()
    original = ScheduledAgentExecutor.tick_all

    async def tick_once(self):
        results = await original(self)
        finished.set()
        return results

    monkeypatch.setattr(ScheduledAgentExecutor, "tick_all", tick_once)
    gateway._start_scheduler_tick(interval=60)
    try:
        await asyncio.wait_for(finished.wait(), 5)
    finally:
        gateway._scheduler_task.cancel()
        await asyncio.gather(gateway._scheduler_task, return_exceptions=True)
    record, = store.get_history(job.id)
    assert (record.status, record.error) == ("skipped", "session_active")
    # A skipped slot is spent, never queued.
    if max_runs == 1:
        assert store.get(job.id) is None
    else:
        assert store.get(job.id).run_count == 1
    agent.chat.assert_not_called()


def test_activity_is_specific_to_the_target_session():
    from praisonaiagents.scheduler.due import is_session_idle
    from praisonai_bot.gateway.server import GatewaySession, WebSocketGateway

    gateway = WebSocketGateway()
    gateway._sessions["other"] = GatewaySession("other", "a", _is_executing=True)
    assert is_session_idle(make_job(), gateway)
    session = GatewaySession("live", "a")
    gateway._sessions["live"] = session
    assert not is_session_idle(make_job(), gateway)
    session._created_at -= 120
    assert is_session_idle(make_job(), gateway)
    session._inbox.put_nowait("waiting")
    assert not is_session_idle(make_job(), gateway)


def test_channel_bot_activity_is_observed_for_idle_gate():
    import time as _time
    from types import SimpleNamespace

    from praisonai_bot.bots._session import BotSessionManager
    from praisonai_bot.gateway.server import WebSocketGateway
    from praisonaiagents.scheduler.due import is_session_idle

    gateway = WebSocketGateway()
    manager = BotSessionManager(platform="telegram")
    gateway._channel_bots["telegram"] = SimpleNamespace(_session=manager)

    # An in-flight channel turn is busy even though no WebSocket session
    # carries this id -- native channel sessions must be observed too.
    manager._active_runs["live"] = object()
    assert not is_session_idle(make_job(), gateway)
    manager._active_runs.clear()

    # Recent channel conversation activity respects the idle threshold.
    manager._last_active["live"] = _time.monotonic() - 5
    assert not is_session_idle(make_job(), gateway)
    manager._last_active["live"] = _time.monotonic() - 120
    assert is_session_idle(make_job(), gateway)


def test_channel_bot_activity_is_specific_to_the_target_session():
    from types import SimpleNamespace

    from praisonai_bot.bots._session import BotSessionManager
    from praisonai_bot.gateway.server import WebSocketGateway
    from praisonaiagents.scheduler.due import is_session_idle

    gateway = WebSocketGateway()
    manager = BotSessionManager(platform="telegram")
    gateway._channel_bots["telegram"] = SimpleNamespace(_session=manager)
    manager._active_runs["other"] = object()

    assert is_session_idle(make_job(), gateway)


@pytest.mark.asyncio
async def test_channel_busy_session_skips_without_a_model_turn():
    from types import SimpleNamespace
    from unittest.mock import Mock

    from praisonai_bot.bots._session import BotSessionManager
    from praisonai_bot.gateway.server import WebSocketGateway

    gateway = WebSocketGateway()
    manager = BotSessionManager(platform="telegram")
    gateway._channel_bots["telegram"] = SimpleNamespace(_session=manager)
    manager._active_runs["live"] = object()

    agent = Mock(spec=["chat", "tools"])
    agent.tools = []
    runner = Mock(spec=["mark_run"])
    executor = ScheduledAgentExecutor(
        runner, agent_resolver=lambda _id: agent, session_activity=gateway,
    )
    result = await executor._execute_one(make_job())

    assert (result.status, result.error) == ("skipped", "session_active")
    agent.chat.assert_not_called()
    assert runner.mark_run.call_args.kwargs["status"] == "skipped"


def test_declarative_idle_gate_requires_a_session():
    from praisonai_bot.scheduler.config_loader import schedule_job_from_config

    spec = {"every": "5m", "prompt": "news", "agent": "agent"}
    with pytest.raises(ValueError, match="deliver.session_id"):
        schedule_job_from_config("digest", dict(spec, idle_only=True))
    assert not schedule_job_from_config("digest", dict(spec, idle_only="false")).idle_only


@pytest.mark.asyncio
async def test_delivery_keeps_channel_address_and_does_not_mark_gateway_active(monkeypatch):
    from unittest.mock import AsyncMock

    from praisonai_bot.gateway.server import GatewaySession, WebSocketGateway

    gateway = WebSocketGateway()
    gateway._sessions["live"] = session = GatewaySession("live", "a")
    session._created_at -= 120
    before = session.last_activity
    deliver = AsyncMock(return_value=True)
    monkeypatch.setattr(WebSocketGateway, "delivery_router", property(lambda self: Mock(deliver=deliver)))
    monkeypatch.setattr(WebSocketGateway, "scheduled_outbox", property(lambda self: None))
    job = make_job()

    for message in ("first digest", "second digest"):
        assert gateway.seconds_since_activity("live") >= 120
        assert await gateway._deliver_scheduled_result(job.delivery, message)
        assert session.last_activity == before
    assert [call.args[0] for call in deliver.await_args_list] == ["telegram:1", "telegram:1"]


@pytest.mark.asyncio
async def test_gateway_heartbeat_refreshes_connection_without_delaying_digest():
    from praisonai_bot.gateway.server import GatewayMessage, GatewaySession, WebSocketGateway

    gateway = WebSocketGateway()
    gateway._sessions["live"] = session = GatewaySession("live", "a")
    gateway._client_sessions["test-client"] = "live"
    timestamp = session.created_at - 120
    session.add_message(GatewayMessage("previous turn", "test-client", "live", timestamp=timestamp))

    await gateway._handle_client_message("test-client", {"type": "pong"})

    assert session.last_activity > timestamp + 60
    assert gateway.seconds_since_activity("live") >= 120
    session.add_message(GatewayMessage("new question", "test-client", "live"))
    assert gateway.seconds_since_activity("live") < 60


def test_another_channel_does_not_suppress_the_target_channel():
    import time as _time
    from types import SimpleNamespace

    from praisonai_bot.bots._session import BotSessionManager
    from praisonai_bot.gateway.server import WebSocketGateway
    from praisonaiagents.scheduler.due import is_session_idle

    gateway = WebSocketGateway()
    telegram = BotSessionManager(platform="telegram")
    slack = BotSessionManager(platform="slack")
    gateway._channel_bots["telegram"] = SimpleNamespace(_session=telegram)
    gateway._channel_bots["slack"] = SimpleNamespace(_session=slack)

    # Same raw session key on a different channel must not mark the target busy.
    slack._active_runs["live"] = object()
    slack._last_active["live"] = _time.monotonic()
    assert is_session_idle(make_job(), gateway)

    telegram._active_runs["live"] = object()
    assert not is_session_idle(make_job(), gateway)


@pytest.mark.asyncio
async def test_a_long_channel_turn_is_not_idle_when_it_finishes(monkeypatch):
    from unittest.mock import AsyncMock, MagicMock, patch

    from praisonai_bot.bots import _session as session_module
    from praisonai_bot.bots._session import BotSessionManager

    clock = {"now": 1000.0}
    monkeypatch.setattr(session_module.time, "monotonic", lambda: clock["now"])

    manager = BotSessionManager(platform="telegram")
    agent = MagicMock()
    agent.chat_history = []

    def slow_chat(*_args, **_kwargs):
        clock["now"] += 120.0
        return "ok"

    agent.chat = MagicMock(side_effect=slow_chat)

    async def fake_executor(_executor, func, *args):
        return func(*args)

    with patch.object(manager, "_load_history", return_value=[]), patch.object(manager, "_save_history"):
        with patch("asyncio.get_running_loop") as mock_loop:
            loop = MagicMock()
            loop.run_in_executor = AsyncMock(side_effect=fake_executor)
            mock_loop.return_value = loop
            await manager.chat(agent, "user1", "hello")

    agent.chat.assert_called_once()
    key = next(iter(manager._last_active))
    assert manager.seconds_since_activity(key) == 0.0


def test_group_per_chat_turn_suppresses_idle_only_job():
    import time as _time
    from types import SimpleNamespace

    from praisonai_bot.bots._session import BotSessionManager
    from praisonai_bot.gateway.server import WebSocketGateway
    from praisonaiagents.scheduler.due import is_session_idle

    gateway = WebSocketGateway()
    telegram = BotSessionManager(platform="telegram", session_scope="per_chat")
    gateway._channel_bots["telegram"] = SimpleNamespace(_session=telegram)
    key = telegram._storage_key(
        "-100123", account="default", chat_id="-100123", thread_id=""
    )
    assert key == "telegram:acct:default:chat:-100123:"
    telegram._active_runs[key] = object()
    job = make_job(
        delivery=DeliveryTarget(
            channel="telegram",
            channel_id="-100123",
            session_id="-100123",
            thread_id=None,
        )
    )
    assert not is_session_idle(job, gateway)

    telegram._active_runs.pop(key)
    telegram._last_active[key] = _time.monotonic()
    assert not is_session_idle(job, gateway)


def test_positional_only_channel_parameter_is_not_passed_as_keyword():
    from praisonaiagents.scheduler.due import is_session_idle

    class PositionalOnlyProbe:
        def __init__(self):
            self.calls = []

        def is_session_busy(self, session_id, channel=None, /):
            self.calls.append((session_id, channel))
            return False

        def seconds_since_activity(self, session_id, channel=None, /):
            self.calls.append((session_id, channel))
            return 120.0

    probe = PositionalOnlyProbe()
    assert is_session_idle(make_job(), probe)
    assert probe.calls == [("live", None), ("live", None)]


def test_configured_channel_name_resolves_its_registered_platform_manager():
    from types import SimpleNamespace

    from praisonai_bot.bots._session import BotSessionManager
    from praisonai_bot.gateway.server import WebSocketGateway
    from praisonaiagents.scheduler.due import is_session_idle

    gateway = WebSocketGateway()
    telegram = BotSessionManager(platform="telegram")
    gateway._channel_bots["work_chat"] = SimpleNamespace(_session=telegram)
    telegram._active_runs["live"] = object()
    job = make_job(
        delivery=DeliveryTarget(
            channel="work_chat", channel_id="1", session_id="live"
        )
    )
    assert not is_session_idle(job, gateway)


def test_profile_prefixed_activity_is_visible_to_the_probe():
    from types import SimpleNamespace

    from praisonai_bot.bots._session import BotSessionManager
    from praisonai_bot.gateway.server import WebSocketGateway
    from praisonaiagents.gateway import RouteBinding
    from praisonaiagents.scheduler.due import is_session_idle

    gateway = WebSocketGateway()
    telegram = BotSessionManager(platform="telegram", session_scope="per_chat")
    gateway._channel_bots["telegram"] = SimpleNamespace(_session=telegram)
    gateway._routing_bindings["telegram"] = [
        RouteBinding(agent="a", channel_id="-100123", profile="tenant-X")
    ]
    base = telegram._storage_key(
        "-100123", account="default", chat_id="-100123", thread_id=""
    )
    telegram._active_runs[f"profile:tenant-X:{base}"] = object()
    job = make_job(
        delivery=DeliveryTarget(
            channel="telegram", channel_id="-100123", session_id="-100123"
        )
    )
    assert not is_session_idle(job, gateway)


@pytest.mark.parametrize("condition", [
    {"peer": "user-7"},
    {"role": "admin"},
    {"guild_id": "guild-9"},
])
def test_inbound_only_route_condition_keeps_profile_active(condition):
    """A profile matched only by inbound facts must stay visible to the gate.

    ``peer`` / ``role`` / ``guild_id`` binding conditions describe the sender
    or the server, facts an outbound delivery cannot carry. The idle gate must
    therefore fall back to the binding's profile namespace instead of resolving
    nothing: the in-flight turn and its completion-time idle window both have
    to suppress ``idle_only`` jobs.
    """
    import time as _time
    from types import SimpleNamespace

    from praisonai_bot.bots._session import BotSessionManager
    from praisonai_bot.gateway.server import WebSocketGateway
    from praisonaiagents.gateway import RouteBinding
    from praisonaiagents.scheduler.due import is_session_idle

    gateway = WebSocketGateway()
    telegram = BotSessionManager(platform="telegram", session_scope="per_chat")
    gateway._channel_bots["telegram"] = SimpleNamespace(_session=telegram)
    gateway._routing_bindings["telegram"] = [
        RouteBinding(agent="a", profile="tenant-inbound", **condition)
    ]
    base = telegram._storage_key(
        "-100123", account="default", chat_id="-100123", thread_id=""
    )
    profiled_key = f"profile:tenant-inbound:{base}"
    job = make_job(
        delivery=DeliveryTarget(
            channel="telegram", channel_id="-100123", session_id="-100123"
        )
    )

    # In-flight turn under the inbound-matched profile: not idle.
    telegram._active_runs[profiled_key] = object()
    assert not is_session_idle(job, gateway)
    telegram._active_runs.pop(profiled_key)

    # Completion-time idle window: recent activity still suppresses the job.
    telegram._last_active[profiled_key] = _time.monotonic()
    assert not is_session_idle(job, gateway)

    # Once the idle window has passed, the job may run.
    telegram._last_active[profiled_key] = _time.monotonic() - 120
    assert is_session_idle(job, gateway)
