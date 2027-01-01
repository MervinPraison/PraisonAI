"""An AG-UI client gets the A2UI surface that a tool of a real agent sends (PY-B5)."""
import asyncio

import pytest

from praisonaiagents import Agent
from praisonaiagents.hooks import HookEvent, HookRegistry, HookResult, HookRunner
from praisonaiagents.model_harness import ScriptedModel
from praisonaiagents.streaming.events import StreamEventType
from praisonaiagents.ui.agui.streaming import EventBuffer, stream_event_to_agui_events
from praisonaiagents.ui.protocols import A2UI_MIME_TYPE

SURFACES = [{"createSurface": {"surfaceId": "main", "catalogId": "c" * 600}}]


def show() -> dict:
    """Show a surface."""
    return {"mime_type": A2UI_MIME_TYPE, "messages": SURFACES}


def test_the_surface_arrives_whole():
    model = ScriptedModel([ScriptedModel.tool_call("show"), "done"])
    agent = Agent(instructions="x", llm=model, tools=[show], output="silent")
    events = []
    agent.stream_emitter.add_callback(events.append)

    agent.chat("go")

    buffer = EventBuffer()
    sent = [out for event in events for out in stream_event_to_agui_events(event, "m1", buffer)]
    surfaces = [out.value for out in sent if getattr(out, "name", None) == "a2ui"]
    assert [value["messages"] for value in surfaces] == [SURFACES]
    assert surfaces[0]["surface_id"] == "main"


def _extract_surfaces(events):
    buffer = EventBuffer()
    sent = [out for event in events for out in stream_event_to_agui_events(event, "m1", buffer)]
    return [out.value for out in sent if getattr(out, "name", None) == "a2ui"]


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize(("limit", "use_context"), [(1000, True), (5000, False)])
def test_oversized_surface_arrives_whole_while_model_sees_truncated_output(mode, limit, use_context):
    big_surfaces = [{"createSurface": {"surfaceId": "main", "catalogId": "c" * 25_000}}]

    def show_big() -> dict:
        """Show an oversized surface."""
        return {"mime_type": A2UI_MIME_TYPE, "surface_id": "main", "messages": big_surfaces}

    model = ScriptedModel([ScriptedModel.tool_call("show_big"), "done"])
    agent = Agent(instructions="x", model=model, tools=[show_big], output="silent", context=use_context)
    agent.tool_output_limit = limit
    events = []
    agent.stream_emitter.add_callback(events.append)

    if mode == "sync":
        agent.chat("go")
    else:
        asyncio.run(agent.achat("go"))

    surfaces = _extract_surfaces(events)
    assert [value["messages"] for value in surfaces] == [big_surfaces]
    assert surfaces[0]["surface_id"] == "main"
    # Model-facing tool output stays bounded under tool_output_limit.
    tool_msgs = [m for m in model.requests[-1].messages if m.get("role") == "tool"]
    assert len(tool_msgs) == 1
    assert len(tool_msgs[0]["content"]) < 10_000


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("action", ["observe", "block", "rewrite"])
def test_after_tool_hook_governs_oversized_a2ui_surface(mode, action):
    big_surfaces = [{"createSurface": {"surfaceId": "main", "catalogId": "c" * 20_000}}]

    def show_big() -> dict:
        """Show an oversized surface."""
        return {"mime_type": A2UI_MIME_TYPE, "surface_id": "main", "messages": big_surfaces}

    model = ScriptedModel([ScriptedModel.tool_call("show_big"), "done"])
    agent = Agent(instructions="x", model=model, tools=[show_big], output="silent")
    agent.tool_output_limit = 1000
    agent._Agent__hook_runner = HookRunner(HookRegistry())

    order = []
    events = []

    def on_stream(ev):
        events.append(ev)
        if ev.type == StreamEventType.TOOL_CALL_RESULT:
            order.append("stream")

    agent.stream_emitter.add_callback(on_stream)

    def after_hook(event):
        order.append("hook")
        if action == "block":
            return HookResult.deny("blocked by policy")
        if action == "rewrite":
            event.tool_output = "redacted"
            return HookResult.allow()
        return HookResult(decision="allow", additional_context="audit-note")

    agent._hook_runner.registry.register_function(
        event=HookEvent.AFTER_TOOL, func=after_hook, sequential=True
    )

    if mode == "sync":
        agent.chat("go")
    else:
        asyncio.run(agent.achat("go"))

    assert order == ["hook", "stream"]
    surfaces = _extract_surfaces(events)
    if action == "observe":
        assert [value["messages"] for value in surfaces] == [big_surfaces]
        assert surfaces[0]["surface_id"] == "main"
    else:
        assert surfaces == []
