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


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("parallel", [False, True])
async def test_task_cancel_while_tool_is_pending_keeps_billed_completion(monkeypatch, stream, parallel):
    """Cancellation during a tool await still accounts for the completed model request."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    tools_started = asyncio.Event()
    started = 0
    response = _reply("tool_calls")
    if parallel:
        response.choices[0].message.tool_calls.append(
            SimpleNamespace(id="c2", type="function", function=SimpleNamespace(name="work", arguments="{}"))
        )
    create = AsyncMock(return_value=response)
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    async def work():
        """Wait until the surrounding turn is cancelled."""
        nonlocal started
        started += 1
        if started == (2 if parallel else 1):
            tools_started.set()
        await asyncio.Future()

    agent = Agent(name="budget", instructions="Test", model="gpt-4o-mini", output="silent",
                  tools=[work], execution=ExecutionConfig(max_budget=COST, parallel_tool_calls=parallel))
    monkeypatch.setattr(agent, "_calculate_llm_cost", lambda *_, response=None, **__: COST if response else 0.0)

    with (
        patch.object(OpenAIClient, "_use_responses_api", return_value=False),
        patch.object(OpenAIClient, "async_client", new_callable=PropertyMock, return_value=client),
        patch.object(OpenAIClient, "process_stream_response_async", create),
    ):
        turn = asyncio.create_task(agent.achat("go", stream=stream))
        try:
            await asyncio.wait_for(tools_started.wait(), timeout=2)
        finally:
            turn.cancel()
            with pytest.raises(asyncio.CancelledError) as stopped:
                await turn

    assert isinstance(stopped.value.__cause__, BudgetExceededError)
    create.assert_awaited_once()
    assert agent.cost_summary["llm_calls"] == 1
    assert agent.total_cost == pytest.approx(COST)


from tests.unit.contract.test_chat_path_contract import (  # noqa: E402, F401
    MODES, REQUESTS, _agent, _turn, stub,
)


@pytest.mark.parametrize("route", ["openai_client", "litellm_chat"])
@pytest.mark.parametrize("mode", MODES)
def test_a_spent_budget_raises_and_pays_for_nothing_more(stub, mode, route):  # noqa: F811
    agent = _agent(route, stub, execution=ExecutionConfig(max_budget=0.5))
    assert _turn(agent, mode) == "hello"
    history = list(agent.chat_history)
    agent._total_cost = 0.6
    REQUESTS.clear()
    for _ in range(2):
        with pytest.raises(BudgetExceededError):
            _turn(agent, mode)
    assert REQUESTS == []
    if mode != "chat":
        assert agent.chat_history == history


@pytest.mark.parametrize("mode", MODES)
def test_the_estimate_of_the_next_request_counts_too(stub, monkeypatch, mode):  # noqa: F811
    agent = _agent("openai_client", stub, execution=ExecutionConfig(max_budget=0.5))
    monkeypatch.setattr(agent, "_estimate_min_call_cost", lambda messages, max_tokens=None: 0.6)
    with pytest.raises(BudgetExceededError, match="would exceed budget before call"):
        _turn(agent, mode)
    assert REQUESTS == []


@pytest.mark.parametrize("mode", MODES)
def test_warn_mode_goes_on(stub, mode):  # noqa: F811
    agent = _agent("openai_client", stub, execution=ExecutionConfig(max_budget=0.5, on_budget_exceeded="warn"))
    agent._total_cost = 0.6
    assert _turn(agent, mode) == "hello"
