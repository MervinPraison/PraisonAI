"""Every reply the model was paid for counts once in the agent's totals, however the turn ends."""

import asyncio
import json

import pytest

from praisonaiagents import ExecutionConfig, GuardrailConfig, PlanningConfig, ReflectionConfig
from praisonaiagents.agent.retry_utils import RetryBackoffConfig
from praisonaiagents.errors import BudgetExceededError, ToolExecutionError
from tests.unit.contract import test_chat_path_contract as base
from tests.unit.contract import test_failure_contract as faults
from tests.unit.contract.test_chat_path_contract import REQUESTS, USAGE_IN, USAGE_OUT, stub  # noqa: F401  (fixture)
from tests.unit.contract.test_failure_contract import server  # noqa: F401  (fixture)

MODES = {"chat": ("chat", {}), "chat_stream": ("chat", {"stream": True}),
         "achat": ("achat", {}), "achat_stream": ("achat", {"stream": True}), "iter_stream": ("stream", {})}
ROUTES = [*faults.ROUTES, "litellm_responses"]
every_path = pytest.mark.parametrize("mode,route", [(m, r) for m in MODES for r in ROUTES])


def lookup(query: str) -> str:
    """Look something up."""
    return "found it"


@pytest.fixture
def paid(monkeypatch):
    """One entry per reply the server delivered."""
    replies, send = [], faults._FaultyHandler._send

    def count(self, status, body, *args):
        if status == 200:
            replies.append(self.path)
        send(self, status, body, *args)
    monkeypatch.setattr(faults._FaultyHandler, "_send", count)
    return replies


def _agent(route, url, monkeypatch, **kwargs):
    if route.startswith("litellm"):
        pytest.importorskip("litellm")
    if route == "litellm_responses":
        return base._agent(route, url, **kwargs)
    return faults._agent(route, url, monkeypatch, False, **kwargs)


def _turn(agent, mode, fault):
    entry, options = MODES[mode]
    if options:
        vars(agent).pop(entry, None)  # of the turn before
        run = getattr(agent, entry)
        setattr(agent, entry, lambda prompt: run(prompt, **options))
    return faults._turn(agent, entry, fault, "go")


def _counted(agent):
    totals = agent.cost_summary
    return totals["tokens_in"], totals["tokens_out"], totals["llm_calls"]


@every_path
@pytest.mark.parametrize("fault", [
    pytest.param(faults._after_tool(faults._status(500)), id="500_after_tool"),
    pytest.param(faults._after_tool(faults._status(400)), id="400_after_tool"),
    pytest.param(faults._always(faults._status(500)), id="500_always"),
    pytest.param(faults._always(None), id="no_fault"),
])
def test_each_paid_reply_counts_once(server, paid, monkeypatch, mode, route, fault):  # noqa: F811
    agent = _agent(route, server, monkeypatch, tools=[lookup])
    _turn(agent, mode, fault)
    assert _counted(agent) == (USAGE_IN * len(paid), USAGE_OUT * len(paid), len(paid))


@every_path
def test_the_reply_that_called_a_turn_ending_tool_counts(server, paid, monkeypatch, mode, route):  # noqa: F811
    agent = _agent(route, server, monkeypatch, tools=[lookup])

    def halt(*args, **kwargs):  # as the loop guard does
        raise ToolExecutionError("stop here", tool_name="lookup")

    async def ahalt(*args, **kwargs):
        halt()
    monkeypatch.setattr(agent, "execute_tool", halt)
    monkeypatch.setattr(agent, "execute_tool_async", ahalt)
    turn = _turn(agent, mode, faults._always(None))
    assert isinstance(turn.error, ToolExecutionError)
    assert len(paid) == 1 and _counted(agent) == (USAGE_IN, USAGE_OUT, 1)


@every_path
def test_a_spent_budget_pays_for_no_further_request(server, paid, monkeypatch, mode, route):  # noqa: F811
    agent = _agent(route, server, monkeypatch, tools=[lookup], execution=ExecutionConfig(max_budget=0.005))
    monkeypatch.setattr(agent, "_calculate_llm_cost", lambda *a, response=None, **k: 0.01 if response else 0.0)
    turn = _turn(agent, mode, faults._always(None))
    assert isinstance(turn.error, BudgetExceededError)
    assert len(REQUESTS) == len(paid) == 1
    assert _counted(agent) == (USAGE_IN, USAGE_OUT, 1)


@every_path
def test_a_turn_that_the_budget_ends_is_a_failed_turn(server, monkeypatch, mode, route):  # noqa: F811
    ran = []

    def track(query: str) -> str:
        """Look something up."""
        ran.append(query)
        return lookup(query)

    track.__name__ = "lookup"
    agent = _agent(route, server, monkeypatch, tools=[track], execution=ExecutionConfig(max_budget=0.005, max_iter=1))
    monkeypatch.setattr(agent, "_calculate_llm_cost", lambda *a, response=None, **k: 0.01 if response else 0.0)
    turn = _turn(agent, mode, faults._always(None))
    assert isinstance(turn.error, BudgetExceededError)
    assert agent.last_stop_reason == "error"
    assert [m["role"] for m in agent.chat_history] == (["user", "assistant", "tool"] if ran else [])
    assert agent._last_error is None  # raised to the caller, not kept behind a None reply


@every_path
def test_a_turn_that_starts_with_a_spent_budget_sends_nothing(server, monkeypatch, mode, route):  # noqa: F811
    agent = _agent(route, server, monkeypatch, execution=ExecutionConfig(max_budget=0.005))
    agent._total_cost = 0.01
    turn = _turn(agent, mode, faults._always(None))
    assert isinstance(turn.error, BudgetExceededError)
    assert REQUESTS == []


@pytest.mark.parametrize("mode", ["chat_stream", "achat_stream"])
def test_a_spent_budget_does_not_run_the_turn_again(server, paid, monkeypatch, mode):  # noqa: F811
    """No tool ran, so nothing but the budget stops the non-streaming fallback."""
    agent = _agent("native_chat", server, monkeypatch, tools=[lookup], execution=ExecutionConfig(max_budget=0.005))
    monkeypatch.setattr(agent, "_calculate_llm_cost", lambda *a, response=None, **k: 0.01 if response else 0.0)
    _turn(agent, mode, faults._once(faults._edit(faults.ARGS, '{"query": ')))
    assert len(REQUESTS) == 1


@pytest.mark.parametrize("mode", ["chat", "chat_stream", "achat", "achat_stream"])
def test_a_stop_during_the_wait_before_a_retry_counts_the_reply(server, paid, monkeypatch, mode):  # noqa: F811
    agent = _agent("native_chat", server, monkeypatch, tools=[lookup], retry=RetryBackoffConfig(max_retries=1))

    async def stopped(*args):
        raise InterruptedError("stopped")
    monkeypatch.setattr(agent, "_wait_for_followup", stopped)
    turn = _turn(agent, mode, faults._after_tool(faults._status(500)))
    assert isinstance(turn.error, InterruptedError)
    assert len(paid) == 1 and _counted(agent) == (USAGE_IN, USAGE_OUT, 1)


@pytest.mark.parametrize("reflects", [False, True], ids=["plain", "after_failed_reflection"])
@pytest.mark.parametrize("mode", ["chat", "achat"])
@pytest.mark.parametrize("route", ROUTES)
def test_a_guardrail_retry_that_spends_the_budget_is_a_failed_turn(
        server, paid, monkeypatch, mode, route, reflects):  # noqa: F811
    """The refusal text would read as the guardrail's verdict on an answer that was never made."""
    spends = []

    def refuse(output):
        spends.append(True)  # the first answer is free
        return False, "no"
    agent = _agent(route, server, monkeypatch, execution=ExecutionConfig(max_budget=0.005),
                   guardrails=GuardrailConfig(validator=refuse),
                   reflection=ReflectionConfig(min_iterations=1, max_iterations=1) if reflects else None)
    monkeypatch.setattr(agent, "_guardrail_retry_delay", lambda attempt: 0)
    monkeypatch.setattr(agent, "_calculate_llm_cost",
                        lambda *a, response=None, **k: 0.01 if response and spends else 0.0)
    turn = _turn(agent, mode, faults._always(None))
    assert isinstance(turn.error, BudgetExceededError) and turn.text in (None, "None")
    assert (agent.last_stop_reason, agent.chat_history) == ("error", [])
    assert len(spends) == 1 and len(paid) == len(REQUESTS)  # nothing after the reply that spent it


@every_path
def test_a_refused_turn_leaves_a_steering_note_for_the_next_one(server, monkeypatch, mode, route):  # noqa: F811
    agent = _agent(route, server, monkeypatch, message_steering=True, execution=ExecutionConfig(max_budget=0.005))
    agent.steer("mind the gap")
    agent._total_cost = 0.01
    assert isinstance(_turn(agent, mode, faults._always(None)).error, BudgetExceededError)
    agent._max_budget = 10
    assert _turn(agent, mode, faults._always(None)).text == "hello"
    assert str(REQUESTS).count("mind the gap") == 1


def test_a_stream_refused_by_the_estimate_keeps_the_note_and_stores_nothing(server, monkeypatch):  # noqa: F811
    agent = _agent("native_chat", server, monkeypatch, message_steering=True, execution=ExecutionConfig(max_budget=0.005))
    stored = []
    monkeypatch.setattr(agent, "_persist_message", lambda *message: stored.append(message))
    monkeypatch.setattr(agent, "_estimate_min_call_cost", lambda *a: 0.01)
    agent.steer("mind the gap")
    assert isinstance(_turn(agent, "iter_stream", faults._always(None)).error, BudgetExceededError)
    assert (REQUESTS, stored, len(agent._message_steering.get_pending_messages())) == ([], [], 1)


@pytest.mark.parametrize("use_subclass", [False, True], ids=["builtin", "subclass"])
def test_preflight_reserves_steering_capacity_and_preserves_priority(server, monkeypatch, use_subclass):
    from praisonaiagents.agent.message_steering import MessageSteering

    class CustomSteering(MessageSteering):
        pass

    agent = _agent("native_chat", server, monkeypatch, message_steering=True,
                   execution=ExecutionConfig(max_budget=0.005))
    steering_type = CustomSteering if use_subclass else MessageSteering
    agent._message_steering = steering_type(max_messages=2)
    assert agent.steer("earlier and higher", priority=19)
    monkeypatch.setattr(agent, "_estimate_min_call_cost", lambda *args: 0.01)
    before_llm_gate = agent._before_llm_gate
    admitted = []

    def refill(messages, temperature):
        admitted.append(bool(agent.steer("later and lower", priority=18)))
        return before_llm_gate(messages, temperature)

    monkeypatch.setattr(agent, "_before_llm_gate", refill)
    for _ in range(3):
        result = _turn(agent, "iter_stream", faults._always(None))
        assert isinstance(result.error, BudgetExceededError)
    assert admitted == [True, False, False]
    assert REQUESTS == []
    pending = agent._message_steering.get_pending_messages()
    assert [message.content for message in pending] == ["earlier and higher", "later and lower"]


@pytest.mark.parametrize("route", ROUTES)
def test_parallel_turns_of_one_agent_share_the_budget(server, paid, monkeypatch, route):  # noqa: F811
    faults._FaultyHandler.fault = staticmethod(faults._always(None))
    agent = _agent(route, server, monkeypatch, tools=[lookup], execution=ExecutionConfig(max_budget=0.045))
    monkeypatch.setattr(agent, "_calculate_llm_cost", lambda *a, response=None, **k: 0.01 if response else 0.0)

    async def turns():
        return await asyncio.gather(*(agent.achat(f"go {n}") for n in range(6)), return_exceptions=True)
    replies = asyncio.run(turns())
    refused = [r for r in replies if isinstance(r, BudgetExceededError)]
    assert refused and [r for r in replies if r not in refused] == ["hello"] * (6 - len(refused))
    assert _counted(agent) == (USAGE_IN * len(paid), USAGE_OUT * len(paid), len(paid)) and len(paid) == 5
    assert sum(m["role"] == "user" for m in agent.chat_history) == 6 - len(refused)


PLAN = json.dumps({"name": "p", "description": "d", "steps": [{"description": "do it"}]})


@pytest.mark.parametrize("entry", ["start", "astart"])
@pytest.mark.parametrize("budget,sent", [(None, 2), (0.005, 1), (0.0, 0)], ids=["no_budget", "plan_spends_it", "spent"])
def test_the_reply_with_the_plan_counts(server, monkeypatch, entry, budget, sent):  # noqa: F811
    faults._FaultyHandler.fault = staticmethod(faults._once(faults._edit("hello", PLAN)))
    agent = _agent("native_chat", server, monkeypatch, planning=PlanningConfig(),
                   execution=ExecutionConfig(max_budget=budget or None))
    if budget is not None:
        monkeypatch.setattr(agent, "_calculate_llm_cost", lambda *a, response=None, **k: 0.01 if response else 0.0)
        agent._max_budget, agent._total_cost = 0.005, 0.0 if budget else 0.01

    def run():
        return agent.start("go") if entry == "start" else asyncio.run(agent.astart("go"))
    if budget is None:
        assert run() == "hello"
    else:
        with pytest.raises(BudgetExceededError):
            run()
        assert agent.last_stop_reason == "error"
    assert len(REQUESTS) == sent and _counted(agent) == (USAGE_IN * sent, USAGE_OUT * sent, sent)
