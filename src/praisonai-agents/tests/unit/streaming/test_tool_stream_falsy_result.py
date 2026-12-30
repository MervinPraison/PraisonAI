"""A tool that returns 0 or False must still report that value to stream consumers."""
import asyncio

import pytest

from praisonaiagents import Agent
from praisonaiagents.streaming.events import StreamEvent, StreamEventType
from praisonaiagents.ui.agui.streaming import EventBuffer, stream_event_to_agui_events


def count_open_tickets() -> int:
    """Count open tickets."""
    return 0


def is_overdue() -> bool:
    """Check whether the invoice is overdue."""
    return False


@pytest.fixture(autouse=True)
def _isolated_project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))


def _result_events(tool, run_async):
    agent = Agent(name="a", instructions="x", tools=[tool], output="silent")
    events = []
    agent.stream_emitter.add_callback(
        lambda ev: events.append(ev) if ev.type == StreamEventType.TOOL_CALL_RESULT else None
    )
    if run_async:
        asyncio.run(agent.execute_tool_async(tool.__name__, {}, tool_call_id="call_1"))
    else:
        agent.execute_tool(tool.__name__, {}, tool_call_id="call_1")
    return events


@pytest.mark.parametrize("run_async", [False, True])
@pytest.mark.parametrize(("tool", "expected"), [(count_open_tickets, "0"), (is_overdue, "False")])
def test_falsy_tool_result_reaches_stream_event(tool, expected, run_async):
    (event,) = _result_events(tool, run_async)
    assert event.tool_call["result"] == expected


@pytest.mark.parametrize("raw", [0, False])
def test_agui_tool_result_keeps_falsy_value(raw):
    event = StreamEvent(
        type=StreamEventType.TOOL_CALL_RESULT,
        tool_call={"id": "tc-1", "name": "count", "result": raw},
    )
    (result_event,) = [e for e in stream_event_to_agui_events(event, "msg-1", EventBuffer())
                       if e.type == "TOOL_CALL_RESULT"]
    assert result_event.content == str(raw)
