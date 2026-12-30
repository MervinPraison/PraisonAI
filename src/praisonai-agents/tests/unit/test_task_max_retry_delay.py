"""Task(max_retry_delay=...) caps the wait between two retries of a team."""
import asyncio

import pytest

from praisonaiagents import Agent, AgentTeam, Task
import praisonaiagents.agents.agents as agents_module


@pytest.fixture(autouse=True)
def own_home(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


def _team(monkeypatch, **task_kwargs):
    agent = Agent(name="Worker", instructions="Work", output="silent")
    monkeypatch.setattr(agent, "chat", lambda *a, **k: "")

    async def achat(*a, **k):
        return ""

    monkeypatch.setattr(agent, "achat", achat)
    task = Task(
        description="Work", agent=agent, max_retries=4, retry_delay=10,
        on_error="continue", **task_kwargs,
    )
    return AgentTeam(agents=[agent], tasks=[task], output="silent")


@pytest.mark.parametrize("task_kwargs, expected", [
    ({"max_retry_delay": 15}, [10, 15, 15]),
    ({}, [10, 20, 40]),
])
def test_wait_is_capped(monkeypatch, task_kwargs, expected):
    waits = []
    monkeypatch.setattr(agents_module.time, "sleep", waits.append)
    _team(monkeypatch, **task_kwargs).start()
    assert waits == expected


def test_wait_is_capped_async(monkeypatch):
    waits = []

    async def sleep(seconds, *args):
        waits.append(seconds)

    team = _team(monkeypatch, max_retry_delay=15)
    monkeypatch.setattr(agents_module.asyncio, "sleep", sleep)
    asyncio.run(team.arun_task(next(iter(team.tasks))))
    assert waits == [10, 15, 15]


def test_default_is_five_minutes():
    assert Task(description="x").max_retry_delay == 300


def test_a_planned_task_keeps_the_waits_of_the_task_it_replaces(monkeypatch):
    from praisonaiagents.planning import Plan, PlanStep

    team = _team(monkeypatch, max_retry_delay=15)
    plan = Plan(name="Plan", steps=[PlanStep(description="Do it", agent="Worker")])
    planned, = team._build_plan_tasks(plan, dict(team.tasks))
    assert (planned.retry_delay, planned.max_retry_delay) == (10, 15)
