"""Once a turn is cancelled, no further tool call of the same reply starts, not even its hooks."""

import threading

import pytest

from praisonaiagents.hooks import wrap_tool_call
from tests.unit.contract.test_chat_path_contract import (  # noqa: F401  (fixture)
    REQUESTS, STATE, USAGE_IN, USAGE_OUT, _agent, _cells, _turn, stub,
)
from tests.unit.contract.test_failure_contract import _history


def _run(agent, mode, token):
    try:
        return _turn(agent, mode, cancel_token=token)
    except InterruptedError:
        return None


@pytest.mark.parametrize("asynchronous", [False, True], ids=["tool", "async_tool"])
@pytest.mark.parametrize("mode,route", _cells())
def test_no_tool_starts_after_the_cancel(stub, mode, route, asynchronous):  # noqa: F811
    STATE["tool_batch"] = 3
    token, ran, wrapped = threading.Event(), [], []

    def work(query: str) -> str:
        """Do some work; the first call cancels the turn."""
        ran.append(query)
        token.set()
        return "done"

    async def work_async(query: str) -> str:
        """Do some work; the first call cancels the turn."""
        return work(query)

    @wrap_tool_call
    def around(request, call_next):  # it may do the work itself, so it must not be asked
        wrapped.append(request.tool_name)
        return call_next(request)

    agent = _agent(route, stub, tools=[work_async if asynchronous else work], hooks=[around])
    assert _run(agent, mode, token) != "hello"
    assert (len(ran), len(wrapped), len(REQUESTS)) == (1, 1, 1)
    assert agent.last_stop_reason == "cancelled"
    totals = agent.cost_summary
    assert (totals["tokens_in"], totals["tokens_out"], totals["llm_calls"]) == (USAGE_IN, USAGE_OUT, 1)

    # The next turn works and sends no tool call without its reply.
    token.clear()
    STATE["tool_batch"] = 1
    REQUESTS.clear()
    agent.tools = []
    assert _run(agent, mode, None) == "hello"
    calls, results, _ = _history(REQUESTS[0][1])
    assert calls == results
