"""Sync and async tool execution must emit the same TOOL_CALL_* stream events.

``achat()``/``astart()`` run tools through ``execute_tool_async``; before the
fix only the sync path emitted TOOL_CALL_START/RESULT/END, so AG-UI and other
``stream_emitter`` consumers never saw async tool calls complete.
"""
import asyncio
from collections import Counter

import pytest

from praisonaiagents import Agent
from praisonaiagents.streaming.events import StreamEventType

_TOOL_EVENTS = (
    StreamEventType.TOOL_CALL_START,
    StreamEventType.TOOL_CALL_RESULT,
    StreamEventType.TOOL_CALL_END,
)


def get_weather(city: str) -> str:
    """Get weather."""
    return f"sunny in {city}"


@pytest.fixture(autouse=True)
def _isolated_project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))


def _agent_and_events():
    agent = Agent(name="a", instructions="x", tools=[get_weather], output="silent")
    events = []
    agent.stream_emitter.add_callback(
        lambda ev: events.append(ev) if ev.type in _TOOL_EVENTS else None
    )
    return agent, events


def _summary(events):
    return [(e.type, e.tool_call["name"], e.tool_call["id"], e.tool_call.get("result"))
            for e in events]


def test_async_tool_execution_emits_same_stream_events_as_sync():
    sync_agent, sync_events = _agent_and_events()
    sync_agent.execute_tool("get_weather", {"city": "Paris"}, tool_call_id="call_1")

    async_agent, async_events = _agent_and_events()
    asyncio.run(async_agent.execute_tool_async(
        "get_weather", {"city": "Paris"}, tool_call_id="call_1"
    ))

    assert [e.type for e in async_events] == list(_TOOL_EVENTS)
    assert _summary(async_events) == _summary(sync_events)
    start, result, end = async_events
    assert start.tool_call["arguments"] == {"city": "Paris"}
    assert "sunny in Paris" in result.tool_call["result"]
    assert result.agent_id == "a"
    assert "duration_ms" in end.metadata


def test_async_tool_stream_events_reach_async_subscribers():
    agent, sync_events = _agent_and_events()
    async_events = []

    async def on_stream(event):
        if event.type in _TOOL_EVENTS:
            async_events.append(event)

    agent.stream_emitter.add_async_callback(on_stream)
    asyncio.run(agent.execute_tool_async(
        "get_weather", {"city": "Paris"}, tool_call_id="call_1"
    ))

    assert [e.type for e in async_events] == list(_TOOL_EVENTS)
    assert _summary(async_events) == _summary(sync_events)


@pytest.mark.parametrize("cancel_on", [StreamEventType.TOOL_CALL_START, StreamEventType.TOOL_CALL_RESULT])
def test_cancelled_delivery_closes_tool_event(cancel_on):
    agent, events = _agent_and_events()

    async def cancel_delivery(event):
        if event.type is cancel_on:
            raise asyncio.CancelledError

    agent.stream_emitter.add_async_callback(cancel_delivery)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(agent.execute_tool_async(
            "get_weather", {"city": "Paris"}, tool_call_id="call_1"
        ))

    assert events[0].type is StreamEventType.TOOL_CALL_START
    assert events[-1].type is StreamEventType.TOOL_CALL_END
    assert events[-1].tool_call["id"] == "call_1"


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("hook,shown,returned", [
    ("block", "not allowed", "not allowed"),
    ("rewrite", "clean", "clean"),
    ("context", "sunny in Paris", "sunny in Paris\n\nnote for the model"),
    ("raise", None, None),
])
def test_the_stream_gets_the_result_after_the_hook(is_async, hook, shown, returned):
    from praisonaiagents.hooks import HookEvent, HookRegistry, HookResult

    hooks, events = HookRegistry(), []

    def after_tool(data):
        assert [e.type for e in events] == [StreamEventType.TOOL_CALL_START]
        if hook == "block":
            return HookResult.deny("not allowed")
        if hook == "rewrite":
            data.tool_output = "clean"
        if hook == "raise":
            raise KeyboardInterrupt
        return HookResult(decision="allow", additional_context="note for the model" if hook == "context" else None)

    hooks.register_function(HookEvent.AFTER_TOOL, after_tool)
    agent = Agent(name="a", instructions="x", tools=[get_weather], output="silent", hooks=hooks)
    agent.stream_emitter.add_callback(lambda ev: events.append(ev) if ev.type in _TOOL_EVENTS else None)

    def run():
        if is_async:
            return asyncio.run(agent.execute_tool_async("get_weather", {"city": "Paris"}))
        return agent.execute_tool("get_weather", {"city": "Paris"})

    if hook == "raise":
        with pytest.raises(KeyboardInterrupt):
            run()
        assert [e.type for e in events] == [StreamEventType.TOOL_CALL_START, StreamEventType.TOOL_CALL_END]
        assert events[-1].error and events[-1].tool_call["result"] is None
        return
    assert run() == returned
    assert [e.type for e in events] == list(_TOOL_EVENTS)
    assert [e.tool_call["result"] for e in events[1:]] == [shown, shown]


def test_both_events_show_a_dict_without_the_hooks_note():
    from praisonaiagents.hooks import HookEvent, HookRegistry, HookResult

    def lookup() -> dict:
        """Look it up."""
        return Counter(ok=1)

    hooks, events = HookRegistry(), []
    hooks.register_function(
        HookEvent.AFTER_TOOL, lambda data: HookResult(decision="allow", additional_context="note"))
    agent = Agent(name="a", instructions="x", tools=[lookup], output="silent", hooks=hooks)
    agent.stream_emitter.add_callback(lambda ev: events.append(ev) if ev.type in _TOOL_EVENTS else None)
    assert asyncio.run(agent.execute_tool_async("lookup", {}))["_additional_context"] == "note"
    assert [e.tool_call["result"] for e in events[1:]] == ["Counter({'ok': 1})"] * 2


@pytest.mark.parametrize("stream_active", [False, True], ids=["no-subscribers", "subscribed"])
@pytest.mark.parametrize("hook_active", [False, True], ids=["no-hook", "with-hook"])
def test_async_tool_can_return_a_dict_subclass_that_requires_constructor_arguments(stream_active, hook_active):
    from praisonaiagents.hooks import HookEvent, HookRegistry, HookResult

    class NamedResult(dict):
        def __new__(cls, name):
            return super().__new__(cls)

        def __init__(self, name):
            super().__init__(name=name)

    original = NamedResult("lookup")

    def lookup() -> dict:
        """Return a named result."""
        return original

    hooks, events = HookRegistry(), []
    if hook_active:
        hooks.register_function(
            HookEvent.AFTER_TOOL, lambda data: HookResult(decision="allow", additional_context="note"))
    agent = Agent(name="a", instructions="x", tools=[lookup], output="silent", hooks=hooks)
    if stream_active:
        agent.stream_emitter.add_callback(lambda ev: events.append(ev) if ev.type in _TOOL_EVENTS else None)

    result = asyncio.run(agent.execute_tool_async("lookup", {}))

    assert result is original
    assert result["name"] == "lookup"
    assert result.get("_additional_context") == ("note" if hook_active else None)
    if stream_active:
        assert [e.type for e in events] == list(_TOOL_EVENTS)
        assert [e.tool_call["result"] for e in events[1:]] == ["{'name': 'lookup'}"] * 2
        assert [e.timestamp for e in events] == sorted(e.timestamp for e in events)
    else:
        assert events == []
