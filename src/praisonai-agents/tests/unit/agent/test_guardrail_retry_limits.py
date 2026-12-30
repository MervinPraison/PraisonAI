"""A guardrail retry obeys the limits of its turn: time, cancel and budget."""
import asyncio
import time

import pytest

pytest.importorskip("litellm")

from praisonaiagents.config.feature_configs import ExecutionConfig  # noqa: E402
from praisonaiagents.errors import BudgetExceededError  # noqa: E402
from tests.unit.agent.test_turn_time_limit import Token, _own_home, assert_stopped, make, run, server  # noqa: E402,F401  (fixtures)

LIMIT = 0.6  # the first answer and the guardrail must fit in, on a slow machine too
WAIT = 5.0  # a retry that ignores the limit waits at least this long
both = [pytest.mark.parametrize("route", ["native", "litellm"]), pytest.mark.parametrize("mode", ["chat", "achat"])]


def on_both(test):
    for mark in both:
        test = mark(test)
    return test


def agent_with_guardrail(server, route, wait, seen):
    """An agent whose guardrail refuses every answer, with a wait of ``wait`` seconds before a retry."""
    agent = make(server, route, execution=ExecutionConfig(
        retry_initial_delay=wait, retry_backoff_factor=1.0, retry_jitter=0.0))

    def refuse(output):
        seen.append(output.raw)
        return False, "say it better"

    agent._guardrail_fn = refuse
    return agent


@on_both
def test_time_limit_ends_the_wait_before_a_retry(server, route, mode):
    seen = []
    agent = agent_with_guardrail(server, route, WAIT, seen)
    agent.max_execution_time = LIMIT
    out, elapsed = run(agent, mode)
    assert seen == ["late"]
    assert server.requests == 1, "no request may start after the limit"
    assert agent.last_stop_reason == "timeout"
    agent._guardrail_fn = None
    assert_stopped(agent, server, out, elapsed, route, "timeout")


@on_both
def test_cancel_ends_the_wait_before_a_retry(server, route, mode):
    seen = []
    agent = agent_with_guardrail(server, route, WAIT, seen)
    out, elapsed = run(agent, mode, cancel_token=Token().later(LIMIT))
    assert seen == ["late"]
    assert server.requests == 1
    agent._guardrail_fn = None
    assert_stopped(agent, server, out, elapsed, route, "user")


@on_both
def test_time_limit_ends_a_silent_retry_request(server, route, mode):
    agent = agent_with_guardrail(server, route, 0.0, [])
    refuse = agent._guardrail_fn

    def refuse_then_go_silent(output):
        server.mode = "silent"  # the retry gets no answer
        return refuse(output)

    agent._guardrail_fn = refuse_then_go_silent
    agent.max_execution_time = LIMIT
    out, elapsed = run(agent, mode)
    assert agent.last_stop_reason == "timeout"
    agent._guardrail_fn = None
    assert_stopped(agent, server, out, elapsed, route, "timeout")


@on_both
def test_budget_that_ends_during_a_retry_reaches_the_caller(server, monkeypatch, route, mode):
    agent = agent_with_guardrail(server, route, 0.0, [])
    refuse = agent._guardrail_fn

    def out_of_budget(*args, **kwargs):
        raise BudgetExceededError("t", 1.0, 0.5)

    async def aout_of_budget(*args, **kwargs):
        out_of_budget()

    def refuse_and_spend(output):
        monkeypatch.setattr(agent, "_chat_completion", out_of_budget)
        monkeypatch.setattr(agent, "_execute_unified_achat_completion", aout_of_budget)
        return refuse(output)

    agent._guardrail_fn = refuse_and_spend
    with pytest.raises(BudgetExceededError):
        run(agent, mode)
    assert agent.chat_history == []


@on_both
def test_a_refusal_still_gives_the_fixed_text(server, route, mode):
    agent = agent_with_guardrail(server, route, 0.0, [])
    out, _ = run(agent, mode)
    assert "did not pass the safety guardrail" in out
    assert server.requests == 1 + agent.max_guardrail_retries


@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_a_refusal_after_a_failed_reflection_gives_the_fixed_text(server, mode):
    agent = make(server, "native", reflection=True)
    agent._guardrail_fn = lambda output: (False, "say it better")
    agent.max_guardrail_retries = 0
    out, _ = run(agent, mode)  # "late" is no reflection, so the loop gives up and checks the answer
    assert "did not pass the safety guardrail" in out


def test_the_event_loop_is_free_while_a_retry_waits(server):
    agent = agent_with_guardrail(server, "native", 0.5, [])
    agent.max_guardrail_retries = 1

    async def main():
        beats, turn = 0, asyncio.create_task(agent.achat("go"))
        started = time.monotonic()
        while not turn.done() and time.monotonic() - started < 10:
            beats += 1
            await asyncio.sleep(0.02)
        await turn
        return beats

    assert asyncio.run(main()) > 5
