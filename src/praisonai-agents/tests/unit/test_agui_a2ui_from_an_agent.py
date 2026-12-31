"""An AG-UI client gets the A2UI surface that a tool of a real agent sends (PY-B5)."""
from praisonaiagents import Agent, tool
from praisonaiagents.model_harness import ScriptedModel
from praisonaiagents.ui.agui.streaming import EventBuffer, stream_event_to_agui_events
from praisonaiagents.ui.protocols import A2UI_MIME_TYPE

SURFACES = [{"createSurface": {"surfaceId": "main", "catalogId": "c" * 600}}]


@tool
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
