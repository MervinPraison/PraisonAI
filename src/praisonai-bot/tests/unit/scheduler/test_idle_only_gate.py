"""Scheduled turns with ``idle_only`` skip while the target session is active."""

import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from praisonaiagents.scheduler.models import DeliveryTarget, ScheduleJob
from praisonai_bot.scheduler.executor import ScheduledAgentExecutor


class Probe:
    def __init__(self, busy=False, gap=None, error=None):
        self.busy, self.gap, self.error = busy, gap, error

    def is_session_busy(self, session_id):
        if self.error:
            raise self.error
        return self.busy

    def seconds_since_activity(self, session_id):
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
    # A run without a live handler sends what waits in the outbox under the home directory.
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))


@pytest.fixture
def run():
    async def _run(job, probe, *, delivery_activity=None):
        # Exercise scheduling and delivery without creating a provider client.
        agent = Mock(spec=["chat", "tools"])
        agent.chat.return_value = "digest ready"
        agent.tools = []
        agent.session_id = job.session_id
        delivered = []
        runner = Mock(spec=["mark_run"])
        executor = ScheduledAgentExecutor(
            runner,
            agent_resolver=lambda agent_id: agent,
            delivery_handler=lambda target, text: delivered.append(text),
            session_activity=probe,
            _delivery_activity=delivery_activity,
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


@pytest.mark.asyncio
@pytest.mark.parametrize("activity", ["running", "recent", "idle"])
async def test_native_channel_gate_observes_only_the_delivery_route(run, activity):
    from praisonaiagents.gateway import RouteBinding
    from praisonai_bot.bots._session import BotSessionManager
    from praisonai_bot.gateway.server import WebSocketGateway

    gateway = WebSocketGateway()
    manager = BotSessionManager(platform="telegram", session_scope="per_chat")
    gateway._channel_bots["Work"] = SimpleNamespace(
        config=SimpleNamespace(account="work"), bot_user=SimpleNamespace(user_id=17),
        _session=manager,
    )
    gateway._channel_bots["Other"] = SimpleNamespace(
        _session=BotSessionManager(platform="telegram", session_scope="per_chat")
    )
    gateway._routing_bindings["Work"] = [
        RouteBinding(agent="first", profile="operations", role="admin", account="17",
                     channel_id="-42", thread_id="7"),
        RouteBinding(agent="second", profile="other-thread", channel_id="-42", thread_id="8"),
    ]

    def key(account, thread_id):
        return manager._storage_key(
            "user", chat_id="-42", account=account, thread_id=thread_id,
        )

    base = key("work", "7")
    active_key = f"profile:operations:{base}"
    manager._active_runs[f"profile:operations:{key('work', '8')}"] = object()
    manager._active_runs[f"profile:operations:{key('other', '7')}"] = object()
    manager._active_runs[f"profile:other-thread:{base}"] = object()
    gateway._channel_bots["Other"]._session._active_runs[base] = object()
    if activity == "running":
        manager._active_runs[active_key] = object()
    if activity == "recent":
        manager._last_active[active_key] = time.monotonic()

    target = DeliveryTarget(channel="WORK", channel_id="-42", thread_id="7", session_id="user")
    result, agent, _, _ = await run(
        make_job(delivery=target), gateway, delivery_activity=gateway._scheduled_delivery_activity
    )
    if activity == "idle":
        assert result.status == "succeeded"
        agent.chat.assert_called_once()
    else:
        assert (result.status, result.error) == ("skipped", "session_active")
        agent.chat.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("observed", [True, False])
async def test_explicit_session_never_asks_the_delivery_route_for_activity(run, observed):
    from praisonai_bot.gateway.server import GatewaySession, WebSocketGateway

    gateway = WebSocketGateway()
    if observed:
        execution = GatewaySession("execution", "a")
        execution._created_at -= 120
        gateway._sessions["execution"] = execution
    active_delivery = Mock(side_effect=AssertionError("explicit binding used delivery activity"))
    result, agent, _, _ = await run(
        make_job(session_id="execution"), gateway, delivery_activity=active_delivery
    )
    active_delivery.assert_not_called()
    if observed:
        assert result.status == "succeeded"
        agent.chat.assert_called_once()
    else:
        assert (result.status, result.error) == ("skipped", "session_active")
        agent.chat.assert_not_called()


@pytest.mark.asyncio
async def test_a_long_native_turn_starts_the_idle_window_when_it_finishes(monkeypatch):
    from unittest.mock import MagicMock

    from praisonai_bot.bots import _session as session_module
    from praisonai_bot.bots._session import BotSessionManager

    clock = Mock(wraps=time)
    clock.monotonic.side_effect = [1000.0, 1120.0, 1120.0]
    monkeypatch.setattr(session_module, "time", clock)

    manager = BotSessionManager(platform="telegram")
    agent = MagicMock()
    agent.chat_history = []
    agent.chat.return_value = "ok"
    monkeypatch.setattr(manager, "_load_history", lambda *args, **kwargs: [])
    monkeypatch.setattr(manager, "_save_history", lambda *args, **kwargs: None)

    await manager.chat(agent, "user", "hello")

    agent.chat.assert_called_once()
    assert manager._delivery_activity("user", "1", "", "default", set()) == (False, 0.0)


@pytest.mark.asyncio
async def test_legacy_delivery_keeps_observing_the_native_user_session(run):
    from praisonai_bot.bots._session import BotSessionManager
    from praisonai_bot.gateway.server import WebSocketGateway

    gateway = WebSocketGateway()
    manager = BotSessionManager(platform="discord", session_scope="per_chat")
    gateway._channel_bots["discord"] = SimpleNamespace(_session=manager)
    # A Discord delivery ID does not tell the scheduler whether the inbound
    # turn was a DM, so also read the user session named by this legacy job.
    dm_key = manager._storage_key("user", chat_id="123", chat_type="dm")
    manager._active_runs[dm_key] = object()
    target = DeliveryTarget(channel="discord", channel_id="123", session_id="user")

    result, agent, _, _ = await run(
        make_job(delivery=target), gateway, delivery_activity=gateway._scheduled_delivery_activity
    )

    assert (result.status, result.error) == ("skipped", "session_active")
    agent.chat.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("binding_account, skipped", [("work", False), (None, True)])
async def test_missing_inbound_identity_matches_only_unqualified_route(run, binding_account, skipped):
    from praisonaiagents.gateway import RouteBinding
    from praisonai_bot.bots._session import BotSessionManager
    from praisonai_bot.gateway.server import WebSocketGateway

    gateway = WebSocketGateway()
    manager = BotSessionManager(platform="telegram", session_scope="per_chat")
    gateway._channel_bots["telegram"] = SimpleNamespace(
        config=SimpleNamespace(account="work"), _session=manager
    )
    gateway._routing_bindings["telegram"] = [
        RouteBinding(agent="worker", account=binding_account, profile="operations"),
    ]
    key = manager._storage_key("writer", chat_id="-42", account="work")
    manager._active_runs[f"profile:operations:{key}"] = object()
    target = DeliveryTarget(channel="telegram", channel_id="-42", session_id="writer")

    result, agent, _, _ = await run(
        make_job(delivery=target), gateway, delivery_activity=gateway._scheduled_delivery_activity
    )
    assert result.status == ("skipped" if skipped else "succeeded")
    assert agent.chat.call_count == (0 if skipped else 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("platform", ["telegram", "discord", "slack"])
@pytest.mark.parametrize("active_target", [True, False])
async def test_threaded_delivery_observes_the_native_ingress_key(run, platform, active_target):
    from praisonaiagents.gateway import RouteBinding
    from praisonai_bot.bots._session import BotSessionManager
    from praisonai_bot.gateway.server import WebSocketGateway

    # Gateway-managed Telegram polling stores a chat-wide key. Discord
    # stores the thread as a channel. Slack stores a separate thread ID.
    class TelegramBot(SimpleNamespace):
        pass

    class DiscordBot(SimpleNamespace):
        pass

    adapter = {"telegram": TelegramBot, "discord": DiscordBot, "slack": SimpleNamespace}[platform]
    parent_id = "C42" if platform == "slack" else "-42"
    thread_id = "7"
    ingress_chat_id = thread_id if platform == "discord" else parent_id
    ingress_thread_id = thread_id if platform == "slack" else ""
    gateway = WebSocketGateway()
    manager = BotSessionManager(platform=platform, session_scope="per_chat")
    gateway._channel_bots[platform] = adapter(
        config=SimpleNamespace(account="work"), bot_user=SimpleNamespace(user_id=17),
        _session=manager,
    )
    gateway._routing_bindings[platform] = [
        RouteBinding(agent="worker", profile="operations", account="17",
                     channel_id=ingress_chat_id, thread_id=None if platform == "discord" else thread_id),
    ]
    if not active_target:
        if platform == "slack":
            ingress_thread_id = "8"
        else:
            ingress_chat_id = parent_id if platform == "discord" else "-43"
    key = manager._storage_key(
        "writer", chat_id=ingress_chat_id, thread_id=ingress_thread_id, account="work",
    )
    manager._active_runs[f"profile:operations:{key}"] = object()
    target = DeliveryTarget.from_dict({
        "channel": platform, "channel_id": -42 if platform != "slack" else parent_id,
        "thread_id": 7, "session_id": "writer",
    })

    result, agent, _, _ = await run(
        make_job(delivery=target), gateway, delivery_activity=gateway._scheduled_delivery_activity
    )
    assert result.status == ("skipped" if active_target else "succeeded")
    assert agent.chat.call_count == (0 if active_target else 1)
