"""A tool call that ends with an exception still closes its TOOL_CALL_* stream events.

A loop-guard HALT raises ``ToolExecutionError`` after TOOL_CALL_START was sent;
stream consumers (AG-UI, progress UIs) must still get TOOL_CALL_END for it, on
the sync and the async path.
"""
import asyncio

import pytest

import praisonaiagents.escalation.loop_guard as lg
from praisonaiagents import Agent
from praisonaiagents.config.feature_configs import ExecutionConfig
from praisonaiagents.errors import ToolExecutionError
from praisonaiagents.model_harness import ScriptedModel
from praisonaiagents.streaming.events import StreamEventType
from praisonaiagents.streaming.progress import STATE_DONE, STATE_ERROR, merge_progress_line


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))


@pytest.fixture
def clock(monkeypatch):
    state = {"t": 1_000_000.0}

    class FakeTime:
        @staticmethod
        def time():
            return state["t"]

    monkeypatch.setattr(lg, "time", FakeTime)
    return state


@pytest.mark.parametrize("use_async", [False, True])
def test_halted_tool_call_gets_tool_call_end(clock, use_async):
    def run_tests(suite: str) -> str:
        """Run a test suite."""
        clock["t"] += 130.0
        return f"{suite}: ok"

    model = ScriptedModel([
        ScriptedModel.tool_call("run_tests", {"suite": "unit"}),
        ScriptedModel.tool_call("run_tests", {"suite": "integration"}),
        "done",
    ])
    agent = Agent(name="coder", instructions="Run the tests.", llm=model, tools=[run_tests],
                  output="silent", execution=ExecutionConfig(max_execution_time=60))
    events = []
    agent.stream_emitter.add_callback(events.append)

    with pytest.raises(ToolExecutionError, match="Turn time limit exceeded"):
        if use_async:
            asyncio.run(agent.achat("Run both suites"))
        else:
            agent.chat("Run both suites")

    starts = [event for event in events if event.type is StreamEventType.TOOL_CALL_START]
    ends = [event for event in events if event.type is StreamEventType.TOOL_CALL_END]
    assert len(starts) == len(ends) == 2
    assert [event.tool_call["id"] for event in starts] == [event.tool_call["id"] for event in ends]
    assert ends[0].error is None
    assert ends[1].error
    assert ends[1].tool_call["result"] is None

    lines = []
    for event in events:
        lines = merge_progress_line(lines, event)
    states = {line.id: line.state for line in lines}
    assert [states[event.tool_call["id"]] for event in ends] == [STATE_DONE, STATE_ERROR]
