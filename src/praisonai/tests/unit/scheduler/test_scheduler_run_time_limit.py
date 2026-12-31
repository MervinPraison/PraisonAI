"""A scheduled run is cut by the scheduler's own ``timeout`` and by nothing else."""

import asyncio
import time
from types import SimpleNamespace

import pytest

from praisonai.scheduler import AgentScheduler, AsyncAgentScheduler
from praisonai.scheduler.agent_scheduler import BlueprintAgent
from praisonai.scheduler.async_agent_scheduler import AsyncBlueprintAgent


pytestmark = pytest.mark.allow_sleep


class SlowAgent:
    name = "a"

    def __init__(self, seconds):
        self.seconds, self.cancelled = seconds, False

    async def astart(self, task):
        try:
            await asyncio.sleep(self.seconds)
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        return "done"


@pytest.fixture(autouse=True)
def short_default(monkeypatch):
    monkeypatch.setenv("PRAISONAI_RUN_SYNC_TIMEOUT", "0.2")  # stands for the default of 300 s


@pytest.mark.parametrize("timeout", [None, 5])
def test_a_long_run_is_not_cut_early(timeout):
    assert AgentScheduler(SlowAgent(0.5), "x", timeout=timeout).execute_once() == "done"

    answers = []
    AgentScheduler(SlowAgent(0.5), "x", timeout=timeout, on_success=answers.append)._execute_with_retry(1)
    assert answers == ["done"]


def test_a_run_that_passes_its_limit_is_cut_and_cancelled():
    agent, errors = SlowAgent(30), []
    AgentScheduler(agent, "x", timeout=0.3, on_failure=errors.append)._execute_with_retry(1)
    assert len(errors) == 1
    end = time.monotonic() + 5
    while not agent.cancelled:  # the abandoned run does not go on
        assert time.monotonic() < end
        time.sleep(0.01)

    with pytest.raises(TimeoutError):
        AgentScheduler(SlowAgent(30), "x", timeout=0.3).execute_once()


def test_the_async_scheduler_limits_a_single_run_too():
    async def main():
        assert await AsyncAgentScheduler(SlowAgent(0.1), "x").execute_once() == "done"
        with pytest.raises(asyncio.TimeoutError):
            await AsyncAgentScheduler(SlowAgent(30), "x", timeout=0.1).execute_once()

    asyncio.run(asyncio.wait_for(main(), 10))


@pytest.mark.parametrize("wrapper", [BlueprintAgent, AsyncBlueprintAgent])
def test_a_blueprint_is_not_cut_early(monkeypatch, wrapper):
    monkeypatch.setattr("praisonaiagents.Agent", lambda instructions: SimpleNamespace(
        name="a", total_cost=0.0, astart=SlowAgent(0.5).astart))
    assert wrapper("say hi", "b").start("x") == "done"


@pytest.mark.parametrize("scheduler, wrapper", [
    (AgentScheduler, BlueprintAgent), (AsyncAgentScheduler, AsyncBlueprintAgent),
])
def test_a_blueprint_run_ends_at_the_schedulers_limit(scheduler, wrapper):
    agent = wrapper("do it", "morning-brief")
    scheduler(agent, "x", timeout=7)
    assert agent.run_limit == 7
