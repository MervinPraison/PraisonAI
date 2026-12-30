"""An idempotent tool that times out in every attempt does not end the turn."""
import threading

import pytest

from praisonaiagents import Agent
from praisonaiagents.config.feature_configs import ToolConfig
from praisonaiagents.tools.retry import RetryPolicy


@pytest.fixture(autouse=True)
def _own_home(monkeypatch, tmp_path):
    """No settings of the developer. Not imported: that module needs litellm."""
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def slow():
    release, runs = threading.Event(), []

    def lookup_price(item: str) -> str:
        """Look up a price."""
        runs.append(item)
        release.wait(20)
        return "9.99"

    lookup_price.idempotent = True
    yield lookup_price, runs, release
    release.set()


def make(tool):
    return Agent(name="a", instructions="x", llm="gpt-4o-mini", output="silent", tools=[tool],
                 tool_config=ToolConfig(timeout=0.2, retry_policy=RetryPolicy(max_attempts=2, initial_delay_ms=1)))


def test_the_model_gets_the_timeout_after_the_last_attempt(slow):
    tool, runs, _ = slow
    result = make(tool).execute_tool("lookup_price", {"item": "pen"})
    assert result["timeout"] is True and "timed out" in result["error"]
    assert runs == ["pen", "pen"]


def test_a_second_attempt_in_time_still_wins(slow):
    tool, runs, release = slow
    agent = make(tool)
    wait = agent._wait_in_turn
    agent._wait_in_turn = lambda seconds: (release.set(), wait(seconds))
    assert agent.execute_tool("lookup_price", {"item": "pen"}) == "9.99"
    assert runs == ["pen", "pen"]


def test_the_events_of_the_call_end_as_an_error(slow):
    tool, _, _ = slow
    agent = make(tool)
    events = []
    agent.stream_emitter.add_callback(events.append)
    agent.execute_tool("lookup_price", {"item": "pen"})
    ends = [event for event in events if event.type.name == "TOOL_CALL_END"]
    assert len(ends) == 1 and "timed out" in ends[0].error

