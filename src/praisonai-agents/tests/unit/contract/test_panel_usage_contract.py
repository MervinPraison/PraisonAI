"""Each paid panel reference reply counts once in the owning agent's totals and budget."""

import contextlib

import pytest

from praisonaiagents.config.feature_configs import ExecutionConfig
from praisonaiagents.errors import BudgetExceededError
from praisonaiagents.hooks import wrap_model_call
from praisonaiagents.utils.cost_utils import calculate_llm_cost
from tests.unit.contract.test_chat_path_contract import (  # noqa: F401  (fixture)
    REQUESTS, USAGE_IN, USAGE_OUT, _agent, _turn, stub,
)

# One reference per LiteLLM endpoint: gpt-4o goes to the Responses API.
PRICEY, CHEAP, UNPRICED = "openai/gpt-4o", "openai/gpt-4.1-mini", "openai/local-model"


def _panel(base, *references, aggregator=UNPRICED, **kwargs):
    return _agent("litellm_chat", base, llm={
        "provider": "panel", "references": list(references), "aggregator": aggregator,
        "base_url": base, "api_key": "sk-local-fake"}, **kwargs)


def _cost(*models):
    return sum(calculate_llm_cost(USAGE_IN, USAGE_OUT, model=model) for model in models)


def _assert_counted(agent, replies, *models):
    assert len(REQUESTS) == replies
    assert (agent._llm_call_count, agent._total_tokens_in, agent._total_tokens_out) == (
        replies, replies * USAGE_IN, replies * USAGE_OUT)
    assert agent._total_cost == pytest.approx(_cost(*models))


@pytest.mark.parametrize("asks", [0, 1, 2], ids=["no-hooks", "hook", "hook-asks-twice"])
@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_reference_replies_are_counted_at_their_own_price(stub, mode, asks):  # noqa: F811
    @wrap_model_call
    def ask(request, call_next):
        for _ in range(asks):
            response = call_next(request)
        return response

    agent = _panel(stub, PRICEY, CHEAP, UNPRICED, aggregator=PRICEY, hooks=[ask] if asks else None)
    assert _turn(agent, mode) == "hello"
    times = asks or 1
    _assert_counted(agent, 4 * times, *[PRICEY, CHEAP, UNPRICED, PRICEY] * times)


@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_reference_replies_spend_the_budget(stub, mode):  # noqa: F811
    """The turn stops, instead of going on as after a reference that failed."""
    agent = _panel(stub, PRICEY, execution=ExecutionConfig(max_budget=_cost(PRICEY) / 2))
    with pytest.raises(BudgetExceededError):
        _turn(agent, mode)
    _assert_counted(agent, 1, PRICEY)  # the aggregator is not asked
    with pytest.raises(BudgetExceededError):
        _turn(agent, mode)
    assert len(REQUESTS) == 1


@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_a_panel_that_checks_a_text_guardrail_asks_its_references(stub, mode):  # noqa: F811
    agent = _panel(stub, CHEAP, guardrails="Answer politely.")
    with contextlib.suppress(Exception):  # the stub's answer does not pass the check
        _turn(agent, mode)
    assert "reference call failed" not in str(REQUESTS)
    references = sum(path == "/responses" for path, _ in REQUESTS)
    assert references > 1 and agent._llm_call_count == len(REQUESTS)
    others = len(REQUESTS) - references
    assert agent._total_cost == pytest.approx(references * _cost(CHEAP) + others * _cost(UNPRICED))


def test_a_reference_llm_outside_the_turn_is_not_counted(stub):  # noqa: F811
    agent = _panel(stub, UNPRICED)
    assert _turn(agent, "chat") == "hello"
    assert agent.llm_instance._get_reference_llm(UNPRICED).get_response("again", verbose=False, stream=False)
    assert len(REQUESTS) == 3 and agent._llm_call_count == 2
