"""Only ``retry_on`` repeats a timeout or connection error, and an error always has a name."""
import asyncio

import pytest

from praisonaiagents import Agent, ToolConfig
from praisonaiagents.errors import ToolExecutionError
from praisonaiagents.tools.retry import RetryPolicy


def _runs(retry_on, error, use_async):
    runs = []

    def bad() -> str:
        """Fail."""
        runs.append(1)
        raise error

    agent = Agent(instructions="t", tools=[bad], approval=True, tool_config=ToolConfig(
        retry_policy=RetryPolicy(max_attempts=3, retry_on=set(retry_on), initial_delay_ms=1)))
    if use_async:
        asyncio.run(agent.execute_tool_async("bad", {}))
    else:
        agent.execute_tool("bad", {})
    return len(runs)


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("error", [TimeoutError("it timed out"), ConnectionError("connection reset"),
                                   TimeoutError("boom"), ConnectionError("boom")])
@pytest.mark.parametrize("retry_on, runs", [
    ({"rate_limit"}, 1), (set(), 1), ({"timeout", "connection_error"}, 3),
])
def test_retry_on_decides_whether_a_raised_error_is_repeated(retry_on, runs, error, use_async):
    assert _runs(retry_on, error, use_async) == runs


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("message", ["timeout", "busy"])
def test_an_author_who_asks_for_a_retry_gets_it(message, use_async):
    assert _runs(set(), ToolExecutionError(message, is_retryable=True), use_async) == 3
