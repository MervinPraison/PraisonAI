"""The research agent of ``PlanningConfig(tools=...)`` uses the parent's model hooks, totals and budget."""

import json

import pytest

from praisonaiagents.config.feature_configs import ExecutionConfig, PlanningConfig
from praisonaiagents.errors import BudgetExceededError
from praisonaiagents.hooks import after_model, before_model, wrap_model_call
from praisonaiagents.utils.cost_utils import calculate_llm_cost
from tests.unit.contract import test_chat_path_contract as contract
from tests.unit.contract.test_chat_path_contract import (  # noqa: F401  (fixture)
    REQUESTS, ROUTES, USAGE_IN, USAGE_OUT, _agent, stub,
)
from tests.unit.contract.test_model_middleware_paths_contract import redact

SECRET = "my key is s3cret"
PLAN = json.dumps({"name": "p", "description": "d", "steps": [{"description": "do it"}]})


def lookup(query: str) -> str:
    """Look something up."""
    return "found s3cret"


@pytest.fixture(autouse=True)
def replies(monkeypatch, stub):  # noqa: F811
    """The research agent calls its tool, then plans; the parent answers."""
    chat, responses = contract._chat_reply, contract._responses_output

    def text(request):
        return PLAN if "expert planning specialist" in str(request) else "answer"

    def chat_reply(request):
        message, finish = chat(request)
        return (message if message.get("tool_calls") else dict(message, content=text(request))), finish

    def output(request):
        items = responses(request)
        if items[0]["type"] == "message":
            items[0]["content"][0]["text"] = text(request)
        return items
    monkeypatch.setattr(contract, "_chat_reply", chat_reply)
    monkeypatch.setattr(contract, "_responses_output", output)


@pytest.mark.parametrize("own_model", [None, "openai/local-model"], ids=["agent-model", "planner-model"])
@pytest.mark.parametrize("route", ROUTES)
def test_research_requests_pass_through_the_hooks(stub, route, own_model):  # noqa: F811
    seen = []

    @after_model
    def observe(response):
        seen.append(response.model)
        return response

    agent = _agent(route, stub, hooks=[redact, observe], planning=PlanningConfig(tools=[lookup], llm=own_model))
    assert agent.start(SECRET) == "answer"
    assert len(REQUESTS) == 3  # tool call, plan, answer
    assert "s3cret" not in str(REQUESTS)
    assert seen == [own_model or agent.llm] * 2 + [agent.llm]


@pytest.mark.parametrize("wraps", [False, True], ids=["after_model", "wrap_model_call"])
def test_editing_answers_does_not_change_the_plan(stub, wraps):  # noqa: F811
    def sign(response):
        response.content = f"{{Bot}} {response.content}"
        return response

    hook = wrap_model_call(lambda request, call_next: sign(call_next(request))) if wraps else after_model(sign)
    agent = _agent("openai_client", stub, hooks=[hook], planning=PlanningConfig(tools=[lookup]))
    assert agent.start("go") == "{Bot} answer"
    assert "do it" in str(REQUESTS[-1])


def test_hooks_can_tell_a_research_request(stub):  # noqa: F811
    internal = []

    @before_model
    def note(request):
        internal.append(bool(request.context.metadata.get("internal")))
        return request

    agent = _agent("openai_client", stub, hooks=[note], planning=PlanningConfig(tools=[lookup]))
    assert agent.start("go") == "answer"
    assert internal == [True, True, False]


@pytest.mark.parametrize("tools", [None, [lookup]], ids=["planner", "research-agent"])
@pytest.mark.parametrize("route", ROUTES)
def test_failing_hook_is_reported_and_sends_no_request(stub, route, tools):  # noqa: F811
    @before_model
    def refuse(request):
        raise ValueError("not allowed")

    agent = _agent(route, stub, hooks=[refuse], planning=PlanningConfig(tools=tools))
    with pytest.raises(Exception, match="not allowed"):
        agent.start("go")
    assert not REQUESTS


def _count_is(agent, replies):
    return len(REQUESTS) == replies and (agent._llm_call_count, agent._total_tokens_in, agent._total_tokens_out) == (
        replies, replies * USAGE_IN, replies * USAGE_OUT)


# Without tools, only a planner with a model of its own sends requests that are not the agent's.
HELPERS = pytest.mark.parametrize("tools,own_model,sent", [
    ([lookup], None, 3), ([lookup], "openai/gpt-4o", 3), (None, "openai/gpt-4o", 2),
], ids=["research-agent", "research-agent-own-model", "planner-own-model"])


@HELPERS
@pytest.mark.parametrize("asks", [1, 2], ids=["asked", "asked-twice"])
@pytest.mark.parametrize("route", ROUTES)
def test_planning_replies_count_once_at_their_own_price(stub, route, asks, tools, own_model, sent):  # noqa: F811
    @wrap_model_call
    def ask(request, call_next):
        for _ in range(asks):
            response = call_next(request)
        return response

    agent = _agent(route, stub, hooks=[ask] if asks > 1 else None, planning=PlanningConfig(tools=tools, llm=own_model))
    assert agent.start("go") == "answer"
    assert _count_is(agent, sent * asks)
    plan, answer = (calculate_llm_cost(USAGE_IN, USAGE_OUT, model=model) for model in (own_model or agent.llm, agent.llm))
    assert agent._total_cost == pytest.approx(((sent - 1) * plan + answer) * asks)


@HELPERS
@pytest.mark.parametrize("spent", [False, True], ids=["planning-spends-it", "spent-before"])
@pytest.mark.parametrize("route", ROUTES)
def test_planning_stops_at_the_budget(stub, monkeypatch, route, spent, tools, own_model, sent):  # noqa: F811
    from praisonaiagents import Agent
    monkeypatch.setattr(Agent, "_calculate_llm_cost", lambda *a, response=None, **k: 0.01 if response else 0.0)
    agent = _agent(route, stub, execution=ExecutionConfig(max_budget=0.005),
                   planning=PlanningConfig(tools=tools, llm=own_model))
    agent._total_cost = 0.01 if spent else 0.0
    with pytest.raises(BudgetExceededError):
        agent.start("go")
    assert len(REQUESTS) == 0 if spent else len(REQUESTS) < sent  # the answer is not asked for
