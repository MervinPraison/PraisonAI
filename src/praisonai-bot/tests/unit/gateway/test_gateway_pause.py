"""``gateway.control`` holds new work on every route; running turns finish."""

import asyncio
import weakref
from types import SimpleNamespace

import pytest

import praisonaiagents.scheduler as sched_pkg
from praisonaiagents.gateway import EmergencyStopConfig, GatewayConfig, SessionConfig
from praisonaiagents.scheduler.store import FileScheduleStore
from praisonai_bot.bots._admission import (
    PAUSED_MESSAGE,
    AdmissionRejected,
    build_admission_gate,
)
from praisonai_bot.bots._session import BotSessionManager
from praisonai_bot.gateway import kanban_dispatcher
from praisonai_bot.gateway.api_endpoints import GatewayApiEndpoints
from praisonai_bot.gateway.server import WebSocketGateway
from praisonai_bot.scheduler.executor import ScheduledAgentExecutor


class _Agent:
    name = "a"

    def __init__(self):
        self.asked, self.chat_history = [], []

    def chat(self, prompt, **_kwargs):
        self.asked.append(prompt)
        return "ran"


@pytest.fixture
def paused_file(monkeypatch, tmp_path):
    for name in ("HOME", "USERPROFILE", "PRAISONAI_HOME", "GATEWAY_AUTH_TOKEN"):
        monkeypatch.setenv(name, str(tmp_path))
    monkeypatch.setenv("PRAISONAI_KANBAN_DB", str(tmp_path / "kanban.db"))
    monkeypatch.setattr(kanban_dispatcher, "_emergency_stops", weakref.WeakSet())
    return tmp_path / "gateway.pause"


@pytest.fixture
def gateway(paused_file):
    return WebSocketGateway(config=GatewayConfig(
        control=EmergencyStopConfig(backend="file", path=str(paused_file)),
        session_config=SessionConfig(persist=False),
    ))


async def _websocket(gateway, agent):
    sent = []

    async def send(frame):
        sent.append(frame)

    gateway._clients["c"] = SimpleNamespace(send_json=send)
    session = gateway.create_session("a", client_id="c")
    await session.queue_message("hi")
    await asyncio.wait_for(gateway._run_session_queue(session, agent, "c"), timeout=5)
    return next(f["content"] for f in sent if f.get("status") == "final")


async def _http(gateway, agent):
    api = GatewayApiEndpoints(gateway)
    reply, _usage = await api._dispatch(gateway.create_session("a"), agent, "hi")
    return reply


async def _channel(gateway, agent):
    bot = SimpleNamespace(_session=BotSessionManager())
    gateway._stamp_admission_gate(bot)
    return await bot._session.chat(agent, "user", "hi")


@pytest.mark.parametrize("ask", [_websocket, _http, _channel])
def test_a_turn_waits_until_the_pause_ends(gateway, paused_file, ask):
    agent = _Agent()
    gateway.register_agent(agent, agent_id="a")
    paused_file.touch()  # an empty file is enough
    assert asyncio.run(ask(gateway, agent)) == PAUSED_MESSAGE
    assert agent.asked == []

    paused_file.unlink()
    assert asyncio.run(ask(gateway, agent)) == "ran"
    assert len(agent.asked) == 1


def test_schedules_stay_due_while_paused(gateway, paused_file, monkeypatch, tmp_path):
    store = FileScheduleStore(store_dir=str(tmp_path / "jobs"))
    monkeypatch.setattr(sched_pkg, "get_default_store", lambda: store)
    ticks = []

    async def tick_all(self):
        ticks.append(1)
        return []

    monkeypatch.setattr(ScheduledAgentExecutor, "tick_all", tick_all)

    async def run():
        gateway._estop.engage(reason="cost")
        gateway._start_scheduler_tick(interval=0.01)
        await asyncio.sleep(0.2)
        while_paused = len(ticks)
        gateway._estop.disengage()
        for _ in range(500):
            if ticks:
                break
            await asyncio.sleep(0.01)
        gateway._scheduler_task.cancel()
        await asyncio.gather(gateway._scheduler_task, return_exceptions=True)
        return while_paused

    assert asyncio.run(run()) == 0
    assert ticks


@pytest.mark.parametrize("from_env", [False, True])
def test_kanban_tasks_stay_ready_while_paused(paused_file, monkeypatch, from_env):
    if from_env:  # a dispatcher in another process than the gateway
        monkeypatch.setenv("PRAISONAI_KANBAN_PAUSE_FILE", str(paused_file))
    else:
        estop = EmergencyStopConfig(backend="file", path=str(paused_file)).to_estop()
        kanban_dispatcher.add_emergency_stop(estop)
    dispatcher, asked = kanban_dispatcher.KanbanDispatcher(), []
    store = SimpleNamespace(list_tasks=lambda query: asked.append(query) or [])
    monkeypatch.setattr(dispatcher, "_get_kanban_store", lambda: store)
    for name in ("_cleanup_completed_tasks", "_heartbeat_children", "_reclaim_stale_claims", "_promote_ready"):
        monkeypatch.setattr(dispatcher, name, lambda _store: None)

    paused_file.touch()
    asyncio.run(dispatcher.dispatch_once())
    assert asked == []
    paused_file.unlink()
    asyncio.run(dispatcher.dispatch_once())
    assert asked == [{"status": "ready"}]


def test_each_gateway_holds_kanban_tasks_with_its_own_pause(gateway, paused_file, tmp_path):
    def gateway_with(control):
        return WebSocketGateway(config=GatewayConfig(control=control, session_config=SessionConfig(persist=False)))

    other = gateway_with(EmergencyStopConfig(backend="file", path=str(tmp_path / "other.pause")))
    gateway_with(EmergencyStopConfig())  # one without a pause lifts none
    paused_file.touch()
    assert kanban_dispatcher._new_work_is_paused()  # not only the last gateway counts
    gateway.config.control = EmergencyStopConfig()
    gateway._configure_emergency_stop()
    assert not kanban_dispatcher._new_work_is_paused()
    other._estop.engage()
    assert kanban_dispatcher._new_work_is_paused()


def test_a_running_turn_finishes_and_a_queued_one_is_refused(paused_file):
    estop = EmergencyStopConfig(backend="file", path=str(paused_file)).to_estop()
    gate = build_admission_gate(max_concurrent_runs=1, queue_depth=5, estop=estop)

    async def run():
        async with gate.admit(session_id="one"):
            waiting = asyncio.ensure_future(gate.admit(session_id="two").__aenter__())
            await asyncio.sleep(0)
            assert gate.queued == 1
            estop.engage()
        with pytest.raises(AdmissionRejected, match="paused"):
            await waiting
        estop.disengage()
        async with gate.admit(session_id="three"):  # the slot is free again
            return "ran"

    assert asyncio.run(asyncio.wait_for(run(), timeout=5)) == "ran"


def test_no_gate_and_no_health_entry_without_the_setting(paused_file):
    gateway = WebSocketGateway(config=GatewayConfig())
    assert getattr(gateway, "_admission_gate", None) is None
    assert "emergency_stop" not in gateway.health()


def test_health_names_who_paused_and_why(gateway):
    gateway._estop.engage(reason="cost spike", actor="ops")
    state = gateway.health()["emergency_stop"]
    assert (state["engaged"], state["reason"], state["actor"]) == (True, "cost spike", "ops")
