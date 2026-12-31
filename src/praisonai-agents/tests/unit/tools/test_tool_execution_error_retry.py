"""A ToolExecutionError raised by a tool is retried by one rule in chat() and achat()."""
import asyncio
import copy
import pickle

import pytest

from praisonaiagents import Agent
from praisonaiagents.config.feature_configs import ToolConfig
from praisonaiagents.errors import ToolExecutionError
from praisonaiagents.tools import tool
from praisonaiagents.tools.retry import RetryPolicy


@pytest.fixture(autouse=True)
def _own_home(monkeypatch, tmp_path):
    """No settings of the developer. Not imported: that module needs litellm."""
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)

both_paths = pytest.mark.parametrize("mode", ["sync", "async"])


def policy(attempts=3, **kw):
    return ToolConfig(retry_policy=RetryPolicy(
        max_attempts=attempts, initial_delay_ms=1, max_delay_ms=1, jitter=False, **kw))


def call(agent, mode, name="fetch"):
    if mode == "sync":
        return agent.execute_tool(name, {})
    return asyncio.run(agent.execute_tool_async(name, {}))


def runs(error, mode, config=None, wrap=None):
    count = []

    def fetch() -> str:
        """Fetch something."""
        count.append(1)
        raise error

    agent = Agent(instructions="x", tools=[wrap(fetch) if wrap else fetch], tool_config=config or policy())
    result = call(agent, mode)
    assert error.message in result["error"]
    assert not [key for key in result if key.startswith("_")]
    return len(count)


@both_paths
@pytest.mark.parametrize("given, text, expected", [
    ({"is_retryable": True}, "busy", 3),
    ({"is_retryable": True}, "connection refused", 3),  # known to both loops: still 3 runs, not 9
    ({"is_retryable": False}, "declined", 1),
    ({"is_retryable": False}, "connection refused", 1),
    ({}, "declined", 1),
    ({}, "connection refused", 3),
])
def test_how_often_the_tool_runs(mode, given, text, expected):
    assert runs(ToolExecutionError(text, **given), mode) == expected


@both_paths
def test_two_kinds_of_error_share_one_budget(mode):
    errors = [ToolExecutionError("busy", is_retryable=True)]
    count = []

    def fetch() -> str:
        """Fetch something."""
        count.append(1)
        raise errors.pop() if errors else ToolExecutionError("connection refused", is_retryable=True)

    agent = Agent(instructions="x", tools=[fetch], tool_config=policy())
    assert "connection refused" in call(agent, mode)["error"]
    assert len(count) == 3


@both_paths
def test_the_policy_limits_the_runs(mode):
    assert runs(ToolExecutionError("busy", is_retryable=True), mode, policy(2)) == 2
    assert runs(ToolExecutionError("busy", is_retryable=True), mode, policy(1)) == 1


@both_paths
def test_unknown_in_retry_on_also_covers_an_error_without_the_argument(mode):
    assert runs(ToolExecutionError("declined"), mode, policy(retry_on={"unknown"})) == 3
    assert runs(ToolExecutionError("declined", is_retryable=False), mode, policy(retry_on={"unknown"})) == 1


@both_paths
def test_a_tool_that_must_not_run_twice_runs_once(mode):
    once = tool(restart_safe=False)
    assert runs(ToolExecutionError("busy", is_retryable=True), mode, wrap=once) == 1


@both_paths
def test_a_final_error_does_not_open_the_breaker(mode):
    count = []

    def fetch() -> str:
        """Fetch something."""
        count.append(1)
        raise ToolExecutionError("card declined", is_retryable=False)

    agent = Agent(instructions="x", tools=[fetch], tool_config=policy())
    for _ in range(7):
        assert "card declined" in call(agent, mode)["error"]
    assert len(count) == 7


@both_paths
def test_an_error_that_the_agent_made_itself_is_not_the_word_of_the_author(mode, monkeypatch):
    """A tool that calls an agent whose tool step broke must not run that agent again."""
    inner = Agent(instructions="x", tools=[])
    monkeypatch.setattr(inner, "_execute_tool_with_circuit_breaker",
                        lambda *a: (_ for _ in ()).throw(RuntimeError("glitch")))
    monkeypatch.setattr(inner, "_wait_in_turn", lambda seconds: None)
    count = []

    def fetch() -> str:
        """Ask another agent."""
        count.append(1)
        return inner.execute_tool("anything", {})

    agent = Agent(instructions="x", tools=[fetch], tool_config=policy())
    assert "glitch" in call(agent, mode)["error"]
    assert len(count) == 1


@both_paths
def test_a_nested_agent_that_its_loop_guard_stops_counts_as_a_failure(mode):
    """Otherwise the outer agent starts the stuck agent again and again."""
    count = []

    def fetch() -> str:
        """Ask another agent, which gets stuck."""
        count.append(1)
        raise Agent(instructions="x")._turn_error("[loop-guard] stuck", "look_up", False)

    agent = Agent(instructions="x", tools=[fetch], tool_config=policy())
    results = [call(agent, mode) for _ in range(7)]
    assert len(count) == 5
    assert "stuck" in results[4]["error"] and results[5]["circuit_open"] is True


def test_the_attribute_is_what_callers_know():
    assert ToolExecutionError("x").is_retryable is True
    assert ToolExecutionError("x", is_retryable=True).is_retryable is True
    assert ToolExecutionError("x", is_retryable=False).is_retryable is False


@pytest.mark.parametrize("clone", [copy.copy, lambda e: pickle.loads(pickle.dumps(e))])
def test_a_copy_keeps_the_word_of_the_author(clone):
    assert runs(clone(ToolExecutionError("busy", is_retryable=True)), "sync") == 3
    assert runs(clone(ToolExecutionError("busy")), "sync") == 1
