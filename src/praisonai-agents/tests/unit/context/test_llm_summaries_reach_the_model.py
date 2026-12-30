"""ContextConfig(llm_summarize=True) asks the agent's own model for summaries (#7479)."""
import json
import logging

import pytest

from praisonaiagents.config import loader
from praisonaiagents.context import ContextConfig
from tests.unit.contract.test_chat_path_contract import (  # noqa: F401
    REQUESTS, STATE, _agent, _turn, stub,
)

TOOL_TEXT = "word " * 150_000  # more than the history budget of the model
ROUTES = ["openai_client", "litellm_chat"]


def _long_agent(route, base, hooks=None, **context):
    """An agent with a long history: a fact, a very long tool output, a few short messages."""
    agent = _agent(route, base, hooks=hooks, context=ContextConfig(llm_summarize=True, compact_threshold=0.01, **context))
    agent.chat_history = [
        {"role": "user", "content": "the code is 4711"},
        {"role": "assistant", "content": "ok", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "name": "lookup", "content": TOOL_TEXT},
        {"role": "assistant", "content": "noted"},
        {"role": "user", "content": "more"},
        {"role": "assistant", "content": "fine"},
    ]
    return agent


@pytest.fixture
def small_model(monkeypatch):
    """Set ``defaults.small_model``."""
    monkeypatch.setattr(loader, "_agent_section_value", lambda key: None)

    def configure(name):
        monkeypatch.setattr(loader, "get_default",
                            lambda key, default=None: name if key == "small_model" else default)
    configure(None)
    return configure


@pytest.mark.parametrize("route", ROUTES)
def test_old_messages_are_summarized_by_the_model(stub, small_model, route):  # noqa: F811
    agent = _long_agent(route, stub, strategy="summarize", keep_recent_turns=2)
    assert _turn(agent, "chat") == "hello"
    (_, asked), (_, turn) = REQUESTS
    assert "the code is 4711" in asked["messages"][-1]["content"]
    assert not asked.get("tools")
    assert asked["max_tokens"] == 500 and "store" not in asked  # the test server is not OpenAI
    assert "[Previous conversation summary]\nhello" in [m["content"] for m in turn["messages"]]
    assert agent.cost_summary["llm_calls"] == 2


@pytest.mark.parametrize("route", ROUTES)
def test_a_long_tool_output_is_summarized_by_the_model(stub, small_model, route):  # noqa: F811
    agent = _long_agent(route, stub, keep_recent_turns=0)
    assert _turn(agent, "chat") == "hello"
    (_, asked), (_, turn) = REQUESTS
    asked_text = asked["messages"][-1]["content"]
    assert "Summarize the following tool output" in asked_text and "word word word" in asked_text
    assert [m["content"] for m in turn["messages"] if m["role"] == "tool"] == ["hello"]


@pytest.mark.parametrize("route", ROUTES)
def test_the_small_model_is_asked_at_the_same_endpoint(stub, small_model, route):  # noqa: F811
    small_model("cheap-model")
    agent = _long_agent(route, stub, strategy="summarize", keep_recent_turns=2)
    assert _turn(agent, "chat") == "hello"
    assert [request["model"] for _, request in REQUESTS] == ["cheap-model", agent.llm.removeprefix("openai/")]


@pytest.mark.parametrize("route", ROUTES)
def test_a_failed_summary_is_logged_and_the_tool_output_stays_real(stub, small_model, route, caplog):  # noqa: F811
    agent = _long_agent(route, stub, keep_recent_turns=0)
    summarize = agent.context_manager._llm_summarize_fn
    STATE["fail"] = True
    with caplog.at_level(logging.WARNING), pytest.raises(Exception):
        summarize(TOOL_TEXT, 100)
    assert "The model gave no summary" in caplog.text
    optimized = agent.context_manager.process(agent.chat_history)["messages"]
    assert "messages]" not in json.dumps(optimized)


def test_a_spent_budget_asks_for_no_summary(stub, small_model):  # noqa: F811
    agent = _long_agent("openai_client", stub, strategy="summarize", keep_recent_turns=2)
    agent._max_budget, agent._on_budget_exceeded, agent._total_cost = 0.5, "stop", 0.6
    from praisonaiagents.errors import BudgetExceededError
    with pytest.raises(BudgetExceededError):
        _turn(agent, "chat")
    assert REQUESTS == []


def test_the_conversation_analyzer_sends_its_prompt_as_it_is(stub, small_model):  # noqa: F811
    agent = _long_agent("openai_client", stub, strategy="conversation", conversation_compaction=True,
                        keep_recent_turns=2)
    _turn(agent, "chat")
    asked = REQUESTS[0][1]["messages"][-1]["content"]
    assert asked.strip().startswith("Analyze this conversation")


@pytest.mark.parametrize("route", ROUTES)
def test_hooks_see_a_summary_as_an_internal_request(stub, small_model, route):  # noqa: F811
    from praisonaiagents.hooks import before_model

    internal = []

    @before_model
    def watch(request):
        internal.append(request.context.metadata.get("internal", False))
        return request

    agent = _long_agent(route, stub, hooks=[watch], strategy="summarize", keep_recent_turns=2)
    assert _turn(agent, "chat") == "hello"
    assert internal == [True, False]


def test_context_true_makes_no_paid_request(stub, small_model):  # noqa: F811
    agent = _long_agent("openai_client", stub)
    agent.context_manager = None
    agent._context_param, agent._context_manager_initialized = True, False
    assert _turn(agent, "chat") == "hello"
    assert len(REQUESTS) == 1
