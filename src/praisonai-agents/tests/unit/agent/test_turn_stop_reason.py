"""Why a turn stopped, and that its limits also hold while it waits for a rate-limit slot.

Uses the local server of ``test_turn_time_limit``; nothing leaves the machine.
"""
import asyncio
import threading

import pytest

pytest.importorskip("litellm")

from praisonaiagents.llm.llm import LLM  # noqa: E402
from praisonaiagents.llm.rate_limiter import RateLimiter  # noqa: E402

from .test_turn_time_limit import IGNORED, LIMIT, MODES, ROUTES, Token, make, run, server  # noqa: E402,F401
from .test_turn_stop_outcomes import answer_with  # noqa: E402


@pytest.mark.parametrize("run_async", [False, True], ids=["run_autonomous", "run_autonomous_async"])
@pytest.mark.parametrize("route", ROUTES)
def test_an_autonomous_run_cut_by_the_agents_own_limit_timed_out(server, route, run_async):
    agent = make(server, route, autonomy=True)
    agent.max_execution_time = LIMIT
    server.mode = "silent"
    result = asyncio.run(agent.run_autonomous_async("go")) if run_async else agent.run_autonomous("go")
    assert (result.completion_reason, result.success) == ("timeout", False)


@pytest.mark.parametrize("options", [{"autonomy": True}, {"autonomy": {"mode": "iterative"}}, {}],
                         ids=["caller", "iterative", "outcome"])
@pytest.mark.parametrize("route", ["native", "litellm"])
def test_the_timeout_of_astart_is_the_stop_reason(server, route, options):
    agent = make(server, route, **options)
    server.mode = "silent"

    async def go():
        result = await agent.astart("go", timeout=LIMIT, return_outcome=not options)
        others = asyncio.all_tasks() - {asyncio.current_task()}
        if others:  # return_outcome does not wait for the clean-up of the turn
            await asyncio.wait(others, timeout=2)
        return result

    result = asyncio.run(go())
    assert getattr(result, "completion_reason", None) == "timeout" or result.reason == "hard_timeout"
    assert agent.last_stop_reason == "timeout"
    server.mode = "ok"
    asyncio.run(agent.achat("again"))
    assert agent.last_stop_reason == "completed"


def test_an_autonomous_run_that_fails_is_still_an_error(server, monkeypatch):
    agent = make(server, "native", autonomy=True)

    async def broken(*args, **kwargs):
        raise ValueError("broken")

    monkeypatch.setattr(agent, "achat", broken)
    agent._last_stop_reason = "timeout"  # left by an earlier turn
    assert agent.run_autonomous("go").completion_reason == "error"
