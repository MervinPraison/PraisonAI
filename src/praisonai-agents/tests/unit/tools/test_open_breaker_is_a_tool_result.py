"""An open circuit breaker refuses a tool call; it does not end the turn."""
import asyncio

import pytest

from praisonaiagents import Agent
from praisonaiagents.config.feature_configs import ToolConfig
from praisonaiagents.tools.retry import RetryPolicy


@pytest.fixture(autouse=True)
def _own_home(monkeypatch, tmp_path):
    """No settings of the developer. Not imported: that module needs litellm."""
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)

FAST = ToolConfig(retry_policy=RetryPolicy(max_attempts=3, initial_delay_ms=1, max_delay_ms=1, jitter=False))


def call(agent, mode, name, **arguments):
    if mode == "sync":
        return agent.execute_tool(name, arguments)
    return asyncio.run(agent.execute_tool_async(name, arguments))


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_the_refusal_is_the_result_of_the_call(mode, monkeypatch):
    runs, waits = [], []

    def flaky(q: int) -> str:
        """Fail."""
        runs.append(q)
        raise RuntimeError("glitch")

    agent = Agent(instructions="x", tools=[flaky], tool_config=FAST)
    for q in range(5):
        assert "glitch" in call(agent, mode, "flaky", q=q)["error"]
    monkeypatch.setattr(agent, "_wait_in_turn", waits.append)
    result = call(agent, mode, "flaky", q=5)
    assert result["circuit_open"] is True
    assert "circuit breaker open" in result["error"]
    assert runs == [0, 1, 2, 3, 4]
    assert waits == [], "the breaker stays open for a minute: waiting a second is no use"


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("flag", ["circuit_open", "approval_denied", "permission_denied", "approval_error",
                                  "policy_denied", "guardrail_denied", "loop_blocked", "timeout"])
def test_a_tool_may_use_the_name_of_a_flag(mode, flag):
    runs = []

    def fuse_status(room: str) -> dict:
        """Read the state of a fuse."""
        runs.append(room)
        return {"error": "fuse 3 has tripped", flag: True, "fuse": 3}

    agent = Agent(instructions="x", tools=[fuse_status], tool_config=FAST)
    result = call(agent, mode, "fuse_status", room="x")
    assert runs == ["x"]
    assert result["error"] == "fuse 3 has tripped"
    assert result[flag] is True and result["fuse"] == 3
