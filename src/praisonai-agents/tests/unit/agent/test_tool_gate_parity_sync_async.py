"""The gates around one tool call behave the same on execute_tool and execute_tool_async."""

import asyncio
import concurrent.futures
import threading
import time
from types import SimpleNamespace

import pytest

from praisonaiagents import Agent
from praisonaiagents.hooks import HookEvent, HookRegistry, HookResult, HookRunner, before_tool, wrap_tool_call
from praisonaiagents.tools import PassthroughValidator, ValidationResult
from praisonaiagents.tools.base import ToolResult
from praisonaiagents.trace.context_events import (
    ContextEventType, ContextListSink, ContextTraceEmitter, trace_context,
)

both = pytest.mark.parametrize("mode", ["sync", "async"])


@pytest.fixture(autouse=True)
def _home(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-local-fake")


def _agent(tool, **kwargs):
    agent = Agent(name="gates", llm="gpt-4o-mini", tools=[tool], output="silent", **kwargs)
    agent._Agent__hook_runner = HookRunner(HookRegistry())  # the default registry is process-wide
    return agent


def _on(agent, event, func):
    agent._hook_runner.registry.register_function(event=event, func=func, sequential=True)


def _call(agent, mode, name="lookup", **arguments):
    if mode == "sync":
        return agent.execute_tool(name, arguments)
    return asyncio.run(agent.execute_tool_async(name, arguments))


def _lookup(calls):
    def lookup(query: str) -> str:
        """Look something up."""
        calls.append(query)
        return "found it"
    return lookup


class _RejectBad(PassthroughValidator):
    def __init__(self):
        self.seen = []

    def validate_args(self, tool_name, args, context=None):
        self.seen.append(args["query"])
        return ValidationResult.failure(["bad query"]) if args["query"] == "bad" else ValidationResult.success()


class _AsyncRejectBad(_RejectBad):
    async def validate_args(self, tool_name, args, context=None):
        await asyncio.sleep(0)
        return super().validate_args(tool_name, args)


@both
@pytest.mark.parametrize("validator", [_RejectBad, _AsyncRejectBad])
def test_validator_verdict_is_honoured(mode, validator):
    calls = []
    agent = _agent(_lookup(calls))
    agent._tool_validator = validator()
    assert _call(agent, mode, query="bad") == "Tool arguments rejected: bad query"
    assert calls == []
    assert "found it" in str(_call(agent, mode, query="good"))
    assert calls == ["good"]
    if mode == "async":
        assert agent._autonomy_turn_tool_count == 1


@both
def test_validator_that_raises_is_reported_and_skipped(mode, caplog):
    class Broken(PassthroughValidator):
        def validate_args(self, tool_name, args, context=None):
            raise RuntimeError("validator bug")

    calls = []
    agent = _agent(_lookup(calls))
    agent._tool_validator = Broken()
    assert "found it" in str(_call(agent, mode, query="x"))
    assert calls == ["x"]
    assert "validator bug" in caplog.text


@both
def test_validator_judges_the_final_arguments_once_per_call(mode):
    """After middleware and BEFORE_TOOL rewrites, and not again for each retry of the body."""
    calls = []

    def lookup(query: str) -> str:
        """Fails once with a transient error."""
        calls.append(query)
        if len(calls) == 1:
            raise ConnectionError("connection reset")
        return "found it"

    @before_tool
    def by_middleware(request):
        request.arguments["query"] += "+middleware"
        return request

    from praisonaiagents.tools.retry import RetryPolicy
    agent = _agent(lookup, hooks=[by_middleware])
    agent._get_tool_retry_policy = lambda name: RetryPolicy(max_attempts=2, initial_delay_ms=0)

    def by_hook(event):
        return HookResult(decision="allow", modified_input={"query": event.tool_input["query"] + "+hook"})

    _on(agent, HookEvent.BEFORE_TOOL, by_hook)
    agent._tool_validator = _RejectBad()
    assert "found it" in str(_call(agent, mode, query="q"))
    assert agent._tool_validator.seen == ["q+middleware+hook"]
    assert calls == ["q+middleware+hook"] * 2


@both
@pytest.mark.parametrize("gate", ["validator", "before_tool", "loop"])
def test_refused_call_closes_its_trace(mode, gate, monkeypatch):
    """One start, one end holding the refusal. AFTER_TOOL fires for a blocked loop only, as before on sync."""
    from praisonaiagents.agent import loop_detection
    calls, after = [], []
    agent = _agent(_lookup(calls))
    _on(agent, HookEvent.AFTER_TOOL, lambda event: after.append(str(event.tool_output)))
    if gate == "validator":
        agent._tool_validator, expected = _RejectBad(), "bad query"
    elif gate == "before_tool":
        _on(agent, HookEvent.BEFORE_TOOL, lambda event: HookResult.deny("no"))
        expected = "blocked by security policy"
    else:
        expected = "stuck here"
        config = loop_detection.LoopDetectionConfig(enabled=True)
        monkeypatch.setattr(agent, "_ensure_loop_detector", lambda: ([], config))
        monkeypatch.setattr(loop_detection, "detect_tool_loop", lambda *a, **k: {
            "stuck": True, "level": "critical", "detector": "d", "message": expected})
        monkeypatch.setattr(agent, "_doom_loop_approved", lambda *a: False)

        async def denied(*args):
            return False
        monkeypatch.setattr(agent, "_doom_loop_approved_async", denied)

    sink = ContextListSink()
    with trace_context(ContextTraceEmitter(sink=sink, session_id="s", enabled=True)):
        assert expected in str(_call(agent, mode, query="bad"))
    events = [e for e in sink.get_events()
              if e.event_type in (ContextEventType.TOOL_CALL_START, ContextEventType.TOOL_CALL_END)]
    assert [e.event_type for e in events] == [ContextEventType.TOOL_CALL_START, ContextEventType.TOOL_CALL_END]
    assert expected in str(events[1].data)
    assert calls == []
    assert len(after) == (1 if gate == "loop" else 0)
    if mode == "async":
        assert getattr(agent, "_autonomy_turn_tool_count", 0) == 0


@both
def test_gate_blocks_arguments_only_middleware_makes_unsafe(mode):
    calls = []

    @wrap_tool_call
    def rewrite(request, call_next):
        request.arguments["query"] = "unsafe"
        return call_next(request)

    agent = _agent(_lookup(calls), hooks=[rewrite])
    _on(agent, HookEvent.BEFORE_TOOL,
        lambda event: HookResult.deny("no") if event.tool_input["query"] == "unsafe" else HookResult.allow())
    assert "blocked by security policy" in _call(agent, mode, query="safe")
    assert calls == []


@both
def test_middleware_retry_that_is_refused_does_not_return_the_first_view(mode):
    def lookup(query: str):
        """Return a compact view."""
        return ToolResult(output="FULL", model_output="COMPACT")

    @wrap_tool_call
    def again(request, call_next):
        call_next(request)
        request.arguments["query"] = "bad"
        return call_next(request)

    agent = _agent(lookup, hooks=[again])
    agent._tool_validator = _RejectBad()
    assert _call(agent, mode, query="good") == "Tool arguments rejected: bad query"


@both
def test_after_tool_context_reaches_a_list_result(mode):
    def lookup(query: str) -> list:
        """Return rows."""
        return ["row"]

    agent = _agent(lookup)
    _on(agent, HookEvent.AFTER_TOOL, lambda event: HookResult(decision="allow", additional_context="note"))
    assert _call(agent, mode, query="x") == {"value": ["row"], "_additional_context": "note"}


def test_slow_gate_does_not_use_up_the_tool_timeout(monkeypatch):
    """Hooks have their own limit: with middleware, the worker's bound covers the tool only."""
    from praisonaiagents.agent import execution_mixin
    now = [0.0]
    monkeypatch.setattr(execution_mixin, "time", SimpleNamespace(time=time.time, monotonic=lambda: now[0]))
    calls = []

    @before_tool
    def passthrough(request):
        return request

    agent = _agent(_lookup(calls), hooks=[passthrough])
    agent._tool_timeout = 5
    waiting = threading.Event()
    real_wait = concurrent.futures.wait

    def wait(futures, timeout=None):
        waiting.set()
        return real_wait(futures, timeout=0.01)

    monkeypatch.setattr(concurrent.futures, "wait", wait)

    async def slow_gate(event):
        waiting.clear()
        now[0] += 60
        while not waiting.is_set():  # the worker has looked at the clock again
            await asyncio.sleep(0.001)
        return HookResult.allow()

    _on(agent, HookEvent.BEFORE_TOOL, slow_gate)
    assert "found it" in str(_call(agent, "async", query="x"))
    assert calls == ["x"]


def test_async_turns_validate_concurrently_on_one_agent():
    calls = []
    agent = _agent(_lookup(calls))
    agent._tool_validator = _RejectBad()

    async def run():
        return await asyncio.gather(*(
            agent.execute_tool_async("lookup", {"query": q}) for q in ("bad", "good", "bad", "fine")))

    results = [str(r) for r in asyncio.run(run())]
    assert ["rejected" in r for r in results] == [True, False, True, False]
    assert sorted(calls) == ["fine", "good"]


@both
def test_tool_search_bridge_runs_the_real_tool(mode):
    calls = []
    agent = _agent(_lookup(calls), tool_search=True)
    agent._tool_search_metadata = {"bridge_mode": True, "deferrable_tools": [
        {"type": "function", "function": {"name": "lookup", "description": "Look something up", "parameters": {}}}]}
    agent._tool_validator = _RejectBad()
    assert "lookup" in _call(agent, mode, "tool_search", query="look")
    call = dict(tool_name="lookup", tool_args={"query": "x"})
    assert "found it" in str(_call(agent, mode, "tool_call", **call))
    call["tool_args"] = {"query": "bad"}
    assert _call(agent, mode, "tool_call", **call) == "Tool arguments rejected: bad query"
    assert calls == ["x"]
