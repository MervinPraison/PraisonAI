"""OpenAI-client chat must stop paying once the budget is spent and raise BudgetExceededError."""
import asyncio
from threading import Event
from types import SimpleNamespace
from unittest.mock import AsyncMock, PropertyMock, patch

import pytest

from praisonaiagents import Agent, BudgetExceededError, ExecutionConfig
from praisonaiagents.llm.openai_client import OpenAIClient


def test_sync_chat_reraises_budget_error(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")  # client is built lazily; no request is sent
    agent = Agent(
        name="b", instructions="x", llm="gpt-4o-mini", output="silent",
        execution=ExecutionConfig(max_budget=0.01),
    )
    with patch.object(
        agent, "_chat_completion",
        side_effect=BudgetExceededError("b", 0.02, 0.01),
    ):
        with pytest.raises(BudgetExceededError):
            agent.chat("hello")


COST = 0.02
ENTRIES = {
    "chat": lambda agent, **kw: agent.chat("go", **kw),
    "chat-stream": lambda agent, **kw: agent.chat("go", **{**kw, "stream": True}),
    "start": lambda agent, **kw: agent.start("go", **kw),
    "achat": lambda agent, **kw: asyncio.run(agent.achat("go", **kw)),
    "astart": lambda agent, **kw: asyncio.run(agent.astart("go", **kw)),
}


def _reply(finish_reason):
    call = SimpleNamespace(id="c1", type="function", function=SimpleNamespace(name="work", arguments="{}"))
    message = SimpleNamespace(content="part", tool_calls=[call] if finish_reason == "tool_calls" else None)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason=finish_reason)],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=3),
    )


def _run(monkeypatch, entry, finish_reason, budget, work=lambda: "ok", **kwargs):
    """Run one turn against a client that never gives a final answer; return agent, client call and error."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    create = AsyncMock(side_effect=lambda **_: _reply(finish_reason))
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    def tool():
        """Do some work."""
        return work()
    tool.__name__ = "work"
    agent = Agent(name="b", instructions="x", llm="gpt-4o-mini", output="silent", tools=[tool],
                  execution=ExecutionConfig(max_budget=budget))
    monkeypatch.setattr(agent, "_calculate_llm_cost", lambda *_, response=None, **__: COST if response else 0.0)
    with (
        patch.object(OpenAIClient, "_use_responses_api", return_value=False),
        patch.object(OpenAIClient, "async_client", new_callable=PropertyMock, return_value=client),
        patch.object(OpenAIClient, "process_stream_response_async", create),
        pytest.raises((BudgetExceededError, InterruptedError)) as stopped,
    ):
        ENTRIES[entry](agent, stream=False, **kwargs)
    return agent, create, stopped.value


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("finish_reason", ["tool_calls", "length"])  # both make the loop ask again
@pytest.mark.parametrize("paid", [1, 2])
def test_no_request_is_sent_once_the_budget_is_spent(monkeypatch, entry, finish_reason, paid):
    agent, create, error = _run(monkeypatch, entry, finish_reason, budget=COST * paid)
    assert isinstance(error, BudgetExceededError)
    assert create.await_count == paid
    assert agent.cost_summary["llm_calls"] == paid
    assert agent.total_cost == pytest.approx(COST * paid)


@pytest.mark.parametrize("entry", ["achat", "astart"])
def test_async_budget_stop_leaves_no_unanswered_prompt(monkeypatch, entry):
    agent, _, error = _run(monkeypatch, entry, "stop", budget=COST)
    assert isinstance(error, BudgetExceededError)
    assert not agent.chat_history


@pytest.mark.parametrize("entry", ["chat", "achat"])
def test_a_cancel_over_budget_stays_a_cancel_and_is_paid_once(monkeypatch, entry):
    cancel = Event()
    agent, create, error = _run(monkeypatch, entry, "tool_calls", COST, work=cancel.set, cancel_token=cancel)
    assert isinstance(error, InterruptedError) and isinstance(error.__cause__, BudgetExceededError)
    assert create.await_count == agent.cost_summary["llm_calls"] == 1
