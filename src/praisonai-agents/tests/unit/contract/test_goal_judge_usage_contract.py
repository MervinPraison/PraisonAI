"""The goal judge's paid replies count once in the agent's totals and budget.

Same stub as test_chat_path_contract; every reply costs ``USAGE_IN`` and ``USAGE_OUT`` tokens.
"""

import json

import pytest

from praisonaiagents.config.feature_configs import ExecutionConfig
from praisonaiagents.goal.models import GoalState
from praisonaiagents.hooks import ModelResponse, wrap_model_call
from praisonaiagents.utils.cost_utils import calculate_llm_cost
from tests.unit.contract import test_chat_path_contract as contract
from tests.unit.contract.test_chat_path_contract import (  # noqa: F401  (fixture)
    REQUESTS, USAGE_IN, USAGE_OUT, _agent, stub,
)


def _assert_counted(agent, replies):
    assert len(REQUESTS) == replies
    assert (agent._llm_call_count, agent._total_tokens_in, agent._total_tokens_out) == (
        replies, replies * USAGE_IN, replies * USAGE_OUT)


def _cost(model):
    return calculate_llm_cost(USAGE_IN, USAGE_OUT, model=model)


@pytest.fixture
def verdict(monkeypatch):
    answer = {"verdict": "done", "reason": "ok"}
    monkeypatch.setattr(contract, "_chat_reply", lambda req: ({"role": "assistant", "content": (
        json.dumps(answer) if '"verdict"' in str(req["messages"]) else "working")}, "stop"))
    return answer


def _judged(base, **kwargs):
    agent = _agent("openai_client", base, **kwargs)
    agent._goal_judge_model = "openai/gpt-4o"
    agent._goal_state = GoalState(goal="ship it")
    return agent


@pytest.mark.parametrize("asks", [None, 0, 1, 2], ids=["no-hooks", "skipped", "asked", "asked-twice"])
def test_goal_judge_replies_are_counted(stub, verdict, asks):  # noqa: F811
    @wrap_model_call
    def ask(request, call_next):
        response = ModelResponse(content=json.dumps(verdict), model=request.model)
        for _ in range(asks):
            response = call_next(request)
        return response

    agent = _judged(stub, hooks=None if asks is None else [ask])
    assert agent._goal_gate("working") == ("done", "ok")
    replies = 1 if asks is None else asks
    _assert_counted(agent, replies)
    assert agent._total_cost == pytest.approx(replies * _cost("openai/gpt-4o"))


@pytest.mark.parametrize("outcome", ["done", "continue"])
def test_goal_judge_replies_spend_the_budget(stub, verdict, outcome):  # noqa: F811
    verdict["verdict"] = outcome
    # Enough for the turn, not for the judge as well.
    budget = _cost("gpt-4o-mini") + _cost("openai/gpt-4o") / 2
    agent = _agent("openai_client", stub, execution=ExecutionConfig(max_budget=budget))
    agent._estimate_min_call_cost = lambda *a, **k: 0.0
    result = agent.run_goal("go", goal="ship it", judge_model="openai/gpt-4o")
    _assert_counted(agent, 2)  # no request after the judge's
    if outcome == "done":  # the verdict was paid for
        assert result.success and result.completion_reason == "goal_met"
    else:
        assert not result.success and "budget" in result.error


def test_wrap_model_call_cannot_repeat_goal_judge_after_budget_is_spent(stub, verdict):  # noqa: F811
    @wrap_model_call
    def ask_twice(request, call_next):
        call_next(request)
        return call_next(request)

    budget = _cost("openai/gpt-4o") / 2
    agent = _judged(stub, hooks=[ask_twice], execution=ExecutionConfig(max_budget=budget))
    outcome, _ = agent._goal_gate("working")
    _assert_counted(agent, 1)  # second paid request refused once budget is spent
    assert outcome == "continue"
