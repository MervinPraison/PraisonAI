"""The budget counts what an ``Agent`` spends, although it answers with plain text."""

import asyncio

import pytest
from praisonaiagents import Agent

from praisonai.scheduler import AgentScheduler
from praisonai.scheduler.agent_scheduler import BlueprintAgent
from praisonai.scheduler.async_agent_scheduler import AsyncAgentScheduler, AsyncBlueprintAgent


class Spender(Agent):
    """A real agent whose every run is one $0.15 model call."""

    fails = False
    runs = 0

    async def astart(self, prompt=None, **kwargs):
        Spender.runs += 1
        self._record_llm_usage(1_000_000, 0, 0.15)
        if self.fails:
            raise RuntimeError("the answer was unusable")
        return "hello"


@pytest.fixture(params=[AgentScheduler, AsyncAgentScheduler])
def schedule(request, monkeypatch):
    """Run a job ``times`` times with a $0.20 budget and return its scheduler."""
    monkeypatch.setattr(Spender, "runs", 0)

    def run(agent, times):
        scheduler = request.param(agent=agent, task="hi", max_cost=0.2)

        async def repeat():
            for _ in range(times):
                await scheduler._execute_with_retry(1)

        if request.param is AsyncAgentScheduler:
            asyncio.run(repeat())
        else:
            for _ in range(times):
                scheduler._execute_with_retry(1)
        return scheduler

    return run


@pytest.mark.parametrize("fails", [False, True])
def test_the_budget_stops_further_runs(schedule, monkeypatch, fails):
    monkeypatch.setattr(Spender, "fails", fails)
    scheduler = schedule(Spender(instructions="x"), times=4)
    assert Spender.runs == 2
    assert scheduler._total_cost == pytest.approx(0.3)


def test_spending_from_before_the_scheduler_does_not_count(schedule):
    agent = Spender(instructions="x")
    agent._record_llm_usage(1_000_000, 0, 5.0)
    assert schedule(agent, times=1)._total_cost == pytest.approx(0.15)


@pytest.mark.parametrize("wrapper", [BlueprintAgent, AsyncBlueprintAgent])
def test_a_blueprint_reports_what_its_agents_spent(schedule, monkeypatch, wrapper):
    monkeypatch.setattr("praisonaiagents.Agent", Spender)
    assert schedule(wrapper("Say hi", "greeter"), times=4)._total_cost == pytest.approx(0.3)
    assert Spender.runs == 2


@pytest.mark.parametrize("wrapper", [BlueprintAgent, AsyncBlueprintAgent])
def test_a_blueprint_counts_a_call_that_ends_after_its_run(wrapper):
    blueprint = wrapper("Say hi", "greeter")
    for run in range(20):
        agent = blueprint._watch(Agent(instructions="x"))
        assert blueprint.total_cost == pytest.approx(0.15 * run)
        agent._record_llm_usage(1_000_000, 0, 0.15)
    assert blueprint.total_cost == pytest.approx(3.0)


@pytest.fixture(params=[AgentScheduler, AsyncAgentScheduler])
def run_once(request, monkeypatch):
    """Call ``execute_once()`` ``times`` times with a $0.20 budget; return the scheduler and the answers."""
    monkeypatch.setattr(Spender, "runs", 0)

    def run(agent, times, **options):
        scheduler = request.param(agent=agent, task="hi", max_cost=0.2, **options)

        def once():
            try:
                if request.param is AsyncAgentScheduler:
                    return asyncio.run(scheduler.execute_once())
                return scheduler.execute_once()
            except RuntimeError as error:
                return str(error)

        return scheduler, [once() for _ in range(times)]

    return run


def test_execute_once_counts_its_cost_and_stops_at_the_budget(run_once):
    agent = Spender(instructions="x")
    scheduler, answers = run_once(agent, times=4)
    assert answers == ["hello", "hello", None, None]
    assert scheduler._total_cost == pytest.approx(agent.total_cost) == pytest.approx(0.3)
    stats = scheduler.get_stats()
    stats = asyncio.run(stats) if asyncio.iscoroutine(stats) else stats
    assert stats["total_cost_usd"] == pytest.approx(0.3)


def test_a_failed_execute_once_is_billed_too(run_once, monkeypatch):
    monkeypatch.setattr(Spender, "fails", True)
    scheduler, answers = run_once(Spender(instructions="x"), times=3)
    assert [bool(answer) for answer in answers] == [True, True, False]  # an error text, then no run
    assert (Spender.runs, scheduler._total_cost) == (2, pytest.approx(0.3))


def test_an_execute_once_that_cannot_be_delivered_is_billed_too(run_once, monkeypatch):
    from praisonai.scheduler._base_scheduler import _BaseAgentScheduler

    monkeypatch.setattr(_BaseAgentScheduler, "_finalize_delivery", lambda self, result: False)
    scheduler, _ = run_once(Spender(instructions="x"), times=1, deliver="telegram:1")
    assert scheduler._total_cost == pytest.approx(0.15)
