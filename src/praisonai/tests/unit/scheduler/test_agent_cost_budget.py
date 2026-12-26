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
