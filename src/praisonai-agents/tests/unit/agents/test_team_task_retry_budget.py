"""An explicit zero-retry task still gets its initial attempt."""

import asyncio

import pytest

from praisonaiagents import Agent, AgentTeam, Task
from praisonaiagents.model_harness import ScriptedModel


@pytest.mark.parametrize("entry", ["start", "astart"])
@pytest.mark.parametrize("accepts", [True, False])
def test_zero_retry_task_calls_the_model_once(monkeypatch, tmp_path, entry, accepts):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "praisonai"))
    monkeypatch.chdir(tmp_path)

    model = ScriptedModel(["Stock counted"])
    agent = Agent(instructions="Count stock", llm=model, output="silent")
    task = Task(
        name="stock",
        description="Count stock",
        agent=agent,
        max_retries=0,
        async_execution=(entry == "astart"),
    )
    team = AgentTeam(
        agents=[agent],
        tasks=[task],
        output="silent",
        hooks={"completion_checker": lambda task, output: accepts},
    )

    if entry == "astart":
        asyncio.run(team.astart())
    else:
        team.start()

    assert len(model.requests) == 1
    assert task.status == ("completed" if accepts else "failed")
    assert task.max_retries == 0
