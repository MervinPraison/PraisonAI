#!/usr/bin/env python3
"""Tests for wiring the per-session turn-execution seam into the gateway (#4766).

The core seam (``TurnExecutorProtocol`` / ``InProcessTurnExecutor`` /
``TurnPlacement`` / ``WorkerWedgedError``) shipped and was unit-tested in
isolation, but nothing in the running gateway referenced it. These tests cover
``WebSocketGateway`` resolving ``GatewayConfig.executor`` and routing
``_drive_turn`` through ``place`` → ``execute_turn``, tearing down only the
offending session's worker on ``WorkerWedgedError`` instead of exiting the
whole process.
"""

import asyncio
import sys
import threading
import types
from contextlib import contextmanager
from contextvars import Context
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO_ROOT / "src" / "praisonai"))
sys.path.insert(0, str(REPO_ROOT / "src" / "praisonai-agents"))

from praisonaiagents.gateway import (
    GatewayConfig,
    InProcessTurnExecutor,
    TurnPlacement,
    WorkerWedgedError,
)
from praisonai_bot.bots._correlation import current_correlation_id, use_correlation_id
from praisonai_bot.gateway.server import GatewaySession, WebSocketGateway


class _Agent:
    """Minimal async agent whose turn returns a fixed reply."""

    def __init__(self, reply="ok"):
        self._reply = reply

    async def arun(self, content, cancel_token=None):
        return f"{self._reply}:{content}"


def _session(sid="sess-1"):
    return types.SimpleNamespace(session_id=sid)


def test_executor_defaults_to_inprocess():
    gw = WebSocketGateway()
    assert isinstance(gw._executor, InProcessTurnExecutor)


def test_explicit_executor_is_resolved():
    ex = InProcessTurnExecutor()
    gw = WebSocketGateway(config=GatewayConfig(executor=ex))
    assert gw._executor is ex


@pytest.mark.asyncio
async def test_drive_turn_routes_through_executor():
    """The turn must be dispatched via the executor's ``place``/``execute_turn``,
    not run directly on the loop as before."""

    calls = {"place": 0, "execute": 0}

    class _RecordingExecutor:
        async def place(self, session_id):
            calls["place"] += 1
            return TurnPlacement(session_id=session_id, worker_id="w", epoch=0)

        async def execute_turn(self, placement, turn, *, cancel_token=None, limits=None):
            calls["execute"] += 1
            assert isinstance(placement, TurnPlacement)
            return await turn()

        async def teardown(self, placement, *, reason):
            return None

    gw = WebSocketGateway(config=GatewayConfig(executor=_RecordingExecutor()))
    from praisonaiagents.agent.interrupt import InterruptController

    result = await gw._drive_turn(
        _session(), _Agent("hi"), "yo", InterruptController(), 0.0
    )
    assert result == "hi:yo"
    assert calls == {"place": 1, "execute": 1}


@pytest.mark.asyncio
async def test_wedged_worker_torn_down_not_process_exit():
    """A ``WorkerWedgedError`` tears down only that session's worker and returns
    a terminal message — no whole-process exit."""

    torn = []

    class _WedgingExecutor:
        async def place(self, session_id):
            return TurnPlacement(session_id=session_id, worker_id="w", epoch=0)

        async def execute_turn(self, placement, turn, *, cancel_token=None, limits=None):
            raise WorkerWedgedError("wedged")

        async def teardown(self, placement, *, reason):
            torn.append((placement.session_id, reason))

    gw = WebSocketGateway(config=GatewayConfig(executor=_WedgingExecutor()))
    from praisonaiagents.agent.interrupt import InterruptController

    result = await gw._drive_turn(
        _session("s9"), _Agent(), "hello", InterruptController(), 0.0
    )
    assert "wedged" in result.lower()
    assert torn == [("s9", "wedged")]
    # The turn must be cleared from the active registry after a wedge.
    assert "s9" not in gw._active_turns
    # A wedge is a failure, not a successful reply: the terminal turn must carry
    # a non-ok outcome so the session queue does not persist/deliver it as ok.
    assert getattr(result, "outcome_status", "ok") == "error"


@pytest.mark.asyncio
async def test_normal_turn_carries_no_failure_outcome():
    """A successful reply must not be tagged as a failure outcome."""

    gw = WebSocketGateway()
    from praisonaiagents.agent.interrupt import InterruptController

    result = await gw._drive_turn(
        _session(), _Agent("r"), "m", InterruptController(), 0.0
    )
    assert result == "r:m"
    # Plain replies carry no explicit outcome; the queue defaults them to ok.
    assert getattr(result, "outcome_status", "ok") == "ok"


@pytest.mark.asyncio
async def test_default_inprocess_still_runs_turn_on_loop():
    """Backward compatibility: with no executor configured the turn still runs
    and returns its result exactly as before."""

    gw = WebSocketGateway()
    from praisonaiagents.agent.interrupt import InterruptController

    result = await gw._drive_turn(
        _session(), _Agent("r"), "m", InterruptController(), 0.0
    )
    assert result == "r:m"


def test_trace_hook_defaults_to_null():
    """Issue #7127: no hook supplied keeps the zero-cost no-op default."""
    from praisonaiagents.gateway.protocols import NULL_GATEWAY_TRACE_HOOK

    assert WebSocketGateway()._trace is NULL_GATEWAY_TRACE_HOOK


class _TraceRecorder:
    def __init__(self):
        self.events = []

    @contextmanager
    def stage(self, name, *, correlation_id=None, parent_carrier=None, **attrs):
        self.events.append(("enter", name, correlation_id, attrs.get("session")))
        try:
            yield
        finally:
            self.events.append(("exit", name))

    def inject_context(self, carrier):
        return None

    def extract_carrier(self, carrier):
        return None


class _IsolatedExecutor(InProcessTurnExecutor):
    async def execute_turn(self, placement, turn, *, cancel_token=None, limits=None):
        # Emulate a worker that does not inherit the caller's context variables.
        return await Context().run(asyncio.create_task, turn())


@pytest.mark.asyncio
async def test_drive_turn_propagates_existing_correlation_into_executor():
    from praisonaiagents.agent.interrupt import InterruptController
    from praisonaiagents.gateway.protocols import GatewayTraceHook

    rec = _TraceRecorder()
    assert isinstance(rec, GatewayTraceHook)
    gw = WebSocketGateway(config=GatewayConfig(executor=_IsolatedExecutor()), trace_hook=rec)

    with use_correlation_id("cid-42"):
        result = await gw._drive_turn(
            _session("s7"), _Agent("r"), "m", InterruptController(), 0.0
        )

    assert result == "r:m"
    assert rec.events == [
        ("enter", "agent.run", "cid-42", "s7"),
        ("exit", "agent.run"),
    ]


@pytest.mark.asyncio
async def test_queued_turns_use_distinct_correlations_in_trace_and_agent():
    seen = []

    class Agent:
        async def arun(self, content, cancel_token=None):
            seen.append((content, current_correlation_id()))
            return content

    rec = _TraceRecorder()
    gw = WebSocketGateway(trace_hook=rec)
    session = GatewaySession(_session_id="s8", _agent_id="a")
    await session.queue_message("first")
    await session.queue_message("second")

    await gw._run_session_queue(session, Agent(), "")

    ids = [cid for _, cid in seen]
    assert [content for content, _ in seen] == ["first", "second"]
    assert all(ids) and ids[0] != ids[1]
    assert rec.events == [
        ("enter", "agent.run", ids[0], "s8"),
        ("exit", "agent.run"),
        ("enter", "agent.run", ids[1], "s8"),
        ("exit", "agent.run"),
    ]
    assert current_correlation_id() is None


@pytest.mark.asyncio
async def test_eventbus_trace_hook_emits_diagnostics_for_gateway_turn():
    """Issue #7293: the shipped core hook turns a gateway turn into events."""
    from praisonaiagents.agent.interrupt import InterruptController
    from praisonaiagents.bus import EventBus
    from praisonaiagents.gateway.trace_events import (
        GATEWAY_STAGE_ENDED,
        GATEWAY_STAGE_STARTED,
        EventBusGatewayTraceHook,
    )

    bus = EventBus()
    events = []
    bus.subscribe(events.append, [GATEWAY_STAGE_STARTED, GATEWAY_STAGE_ENDED])
    gw = WebSocketGateway(trace_hook=EventBusGatewayTraceHook(bus))

    with use_correlation_id("cid-7293"):
        result = await gw._drive_turn(
            _session("s-otel"), _Agent("r"), "m", InterruptController(), 0.0
        )

    assert result == "r:m"
    assert [e.type for e in events] == [GATEWAY_STAGE_STARTED, GATEWAY_STAGE_ENDED]
    end = events[-1].data
    assert end["stage"] == "agent.run"
    assert end["correlation_id"] == "cid-7293"
    assert end["attrs"]["session"] == "s-otel"
    assert end["outcome"] == "ok"


class _ChannelAgent:
    """An agent of a channel turn. It notes the trace context that it runs in."""

    name = "helper"

    def __init__(self, hook=None, error=None):
        self.chat_history = []
        self.hook, self.error, self.carrier = hook, error, {}

    def chat(self, prompt, **_):
        if self.hook is not None:
            self.hook.inject_context(self.carrier)
        if self.error is not None:
            raise self.error
        return f"r:{prompt}"

    async def astart(self, prompt, **_):
        return self.chat(prompt)


@pytest.fixture
def default_bus(monkeypatch, tmp_path):
    from praisonaiagents.bus import EventBus, get_default_bus, set_default_bus

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("GATEWAY_AUTH_TOKEN", "x" * 32)  # else a gateway saves a new one
    previous, bus = get_default_bus(), EventBus()
    set_default_bus(bus)
    yield bus
    set_default_bus(previous)


def _channel_bot(gateway):
    from praisonai_bot.bots import BotSessionManager

    bot = types.SimpleNamespace(_session=BotSessionManager(platform="telegram"))
    gateway._stamp_trace(bot)
    return bot


def _channel_turn(bot, agent, stream, prompt="m"):
    extra = {"stream_callback": lambda _event: None} if stream else {}
    return bot._session.chat(agent, "u", prompt, correlation_id="cid-8577", **extra)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_channel_turn_publishes_one_event_pair(default_bus, stream):
    """Issue #8577: a turn of a channel is traced like a WebSocket turn."""
    from praisonaiagents.gateway import EventBusGatewayTraceHook

    hook = EventBusGatewayTraceHook()
    agent = _ChannelAgent(hook)
    bot = _channel_bot(WebSocketGateway(trace_hook=hook))

    assert await _channel_turn(bot, agent, stream, "private words") == "r:private words"

    events = default_bus.get_history()
    assert [e.type for e in events] == ["gateway.stage.started", "gateway.stage.ended"]
    for event in events:
        assert event.data["stage"] == "agent.run"
        assert event.data["correlation_id"] == "cid-8577"
        assert event.data["attrs"]["platform"] == "telegram"
        assert event.data["attrs"]["agent"] == "helper"
        assert event.data["attrs"]["session"] == bot._session._storage_key("u")
        assert "private words" not in str(event.data)
    assert events[-1].data["outcome"] == "ok"
    # The agent, in its worker thread too, runs inside the stage.
    assert events[0].data["span_id"] in agent.carrier["traceparent"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_failed_channel_turn_is_traced_and_still_raises(default_bus, stream):
    from praisonaiagents.gateway import EventBusGatewayTraceHook

    error = RuntimeError("private words")
    bot = _channel_bot(WebSocketGateway(trace_hook=EventBusGatewayTraceHook()))

    with pytest.raises(RuntimeError) as caught:
        await _channel_turn(bot, _ChannelAgent(error=error), stream)

    assert caught.value is error
    events = default_bus.get_history()
    assert [e.type for e in events] == ["gateway.stage.started", "gateway.stage.ended"]
    assert events[-1].data["outcome"] == "error"
    assert events[-1].data["error_type"] == "RuntimeError"
    assert "private words" not in str(events[-1].data)


@pytest.mark.asyncio
async def test_cancelled_channel_turn_is_traced_and_stays_cancelled(default_bus):
    from praisonaiagents.gateway import EventBusGatewayTraceHook

    started = asyncio.Event()

    class Waiting(_ChannelAgent):
        async def astart(self, prompt, **_):
            started.set()
            await asyncio.Event().wait()

    bot = _channel_bot(WebSocketGateway(trace_hook=EventBusGatewayTraceHook()))
    turn = asyncio.create_task(_channel_turn(bot, Waiting(), True))
    await asyncio.wait_for(started.wait(), 5)
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn
    assert default_bus.get_history()[-1].data["outcome"] == "cancelled"


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_channel_turn_over_its_time_limit_is_a_traced_error(default_bus, stream):
    from praisonaiagents.gateway import EventBusGatewayTraceHook
    from praisonai_bot.bots._session import BotRunTimeout

    release = threading.Event()

    class Slow(_ChannelAgent):
        def chat(self, prompt, **_):
            release.wait(5)

        async def astart(self, prompt, **_):
            await asyncio.Event().wait()

    bot = _channel_bot(WebSocketGateway(trace_hook=EventBusGatewayTraceHook()))
    bot._session._run_timeout = 0.05
    try:
        with pytest.raises(BotRunTimeout):
            await _channel_turn(bot, Slow(), stream)
    finally:
        release.set()
    await asyncio.sleep(0.05)  # let the worker of the plain path clean up
    events = default_bus.get_history()
    assert [e.type for e in events] == ["gateway.stage.started", "gateway.stage.ended"]
    assert events[-1].data["outcome"] == "error"


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_channel_turn_without_a_hook_publishes_nothing(default_bus, stream):
    bot = _channel_bot(WebSocketGateway())
    assert bot._session._trace is None
    assert await _channel_turn(bot, _ChannelAgent(), stream) == "r:m"
    assert default_bus.get_history() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("attribute", ["_session", "_session_mgr"])
@pytest.mark.parametrize("restart", [False, True])
async def test_started_and_restarted_channels_get_the_hook(
    default_bus, monkeypatch, attribute, restart
):
    hook = _TraceRecorder()
    gw = WebSocketGateway(trace_hook=hook)
    gw._agents["default"] = _Agent()
    bot = types.SimpleNamespace(**{attribute: types.SimpleNamespace(_trace=None)})
    monkeypatch.setattr(gw, "_create_bot", lambda *_a, **_k: bot)

    async def run(*_a, **_k):
        return None

    monkeypatch.setattr(gw, "_run_bot_safe", run)
    if restart:
        await gw._start_single_channel("telegram", {"token": "t"})
    else:
        await gw.start_channels({"telegram": {"token": "t"}})
    assert getattr(bot, attribute)._trace is hook


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
