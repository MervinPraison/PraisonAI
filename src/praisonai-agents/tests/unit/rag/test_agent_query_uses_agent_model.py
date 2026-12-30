"""An agent's own RAG answers on the agent's model route, not on a default model."""

import asyncio
from types import SimpleNamespace

import pytest

from praisonaiagents import Agent
from praisonaiagents.errors import BudgetExceededError
from praisonaiagents.rag import RAG


class Store:
    def search(self, query, **options):
        return [{"id": "1", "text": "Refunds take 14 days.", "score": 1.0, "metadata": {}}]

    def add(self, *args, **kwargs):
        return None


def reply(text="14 days"):
    message = SimpleNamespace(content=text, tool_calls=None, refusal=None)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        model="gpt-5.5",
    )


def lookup(city: str) -> str:
    """Look up a city."""
    return city


@pytest.fixture
def calls(monkeypatch):
    """Every dispatched model call as (model, messages, options); no network."""
    seen = []

    def dispatch(self, messages, temperature=None, tools=None, stream=None, *args, **kwargs):
        seen.append((self.llm, [dict(m) for m in messages], {"tools": tools, "stream": stream}))
        return reply()

    monkeypatch.setattr(Agent, "_execute_unified_chat_completion", dispatch)
    return seen


def make_agent(model="gpt-5.5", **options):
    return Agent(instructions="Be short.", model=model, api_key="key-of-agent", knowledge=Store(),
                 output="silent", **options)


async def _collect(stream):
    return "".join([part async for part in stream])


@pytest.mark.parametrize("model", ["gpt-5.5", "openai/gpt-5.5"])
@pytest.mark.parametrize("ask", [
    lambda a: a.query("Refunds?").answer,
    lambda a: asyncio.run(a.rag.aquery("Refunds?")).answer,
    lambda a: "".join(a.rag.stream("Refunds?")),
    lambda a: asyncio.run(_collect(a.rag.astream("Refunds?"))),
], ids=["query", "aquery", "stream", "astream"])
def test_every_call_style_uses_the_agent(calls, model, ask):
    agent = make_agent(model, tools=[lookup])
    assert ask(agent) == "14 days"
    assert len(calls) == 1
    used, messages, options = calls[0]
    assert used == model
    assert "Refunds take 14 days." in messages[-1]["content"]
    assert not options["tools"], "a retrieval answer must not offer the agent's tools"
    assert agent.chat_history == []


def test_tokens_are_counted(calls):
    agent = make_agent()
    agent.query("Refunds?")
    summary = agent.cost_summary
    assert (summary["tokens_in"], summary["tokens_out"]) == (10, 5)


def test_a_model_changed_later_is_used(calls):
    agent = make_agent()
    agent.query("Refunds?")
    agent.switch_model("openai/gpt-5.6")
    agent.query("Refunds?")
    assert [model for model, _, _ in calls] == ["gpt-5.5", "openai/gpt-5.6"]


def test_a_spent_budget_is_an_error_and_not_an_answer(calls, monkeypatch):
    agent = make_agent()

    def spent(*args, **kwargs):
        raise BudgetExceededError("over budget", budget_type="cost")

    monkeypatch.setattr(agent, "_chat_completion", spent)
    with pytest.raises(BudgetExceededError):
        agent.query("Refunds?")
    with pytest.raises(BudgetExceededError):
        list(agent.rag.stream("Refunds?"))
    with pytest.raises(BudgetExceededError):
        asyncio.run(_collect(agent.rag.astream("Refunds?")))


def test_a_rag_without_an_agent_keeps_its_default_model():
    from praisonaiagents.llm.model_providers import DEFAULT_MODEL

    assert RAG(Store()).llm.model == DEFAULT_MODEL


def test_a_backend_without_a_model_name_answers():
    class Backend:
        def get_response(self, prompt=None, **options):
            return "14 days" if "Refunds take 14 days." in str(prompt) else "no context"

    agent = Agent(instructions="Be short.", model=Backend(), knowledge=Store(), output="silent")
    assert agent.query("Refunds?").answer == "14 days"
