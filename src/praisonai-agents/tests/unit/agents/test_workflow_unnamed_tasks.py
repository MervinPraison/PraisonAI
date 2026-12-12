"""Inferred workflow edges must route through every unnamed task."""

import asyncio

import pytest

from praisonaiagents import Agent, AgentTeam, Task


@pytest.mark.parametrize("entry", ["start", "astart"])
def test_unnamed_workflow_tasks_run_once_in_order(monkeypatch, tmp_path, entry):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    calls = []

    def reply(self, prompt, **kwargs):
        calls.append(self.name)
        return f"done {self.name}"

    async def areply(self, prompt, **kwargs):
        return reply(self, prompt, **kwargs)

    monkeypatch.setattr(Agent, "chat", reply)
    monkeypatch.setattr(Agent, "achat", areply)
    monkeypatch.setattr(Agent, "_default_model", "gpt-4o-mini")
    monkeypatch.setattr(Agent, "_default_model_checked", True)
    agents = [
        Agent(name=name, instructions="Follow the task.", output="silent")
        for name in ("first", "second", "third")
    ]
    tasks = [
        Task(description="First task", agent=agents[0]),
        Task(description="Second task", agent=agents[1]),
        Task(name="task_0", description="Third task", agent=agents[2]),
    ]
    team = AgentTeam(agents=agents, tasks=tasks, process="workflow")
    if entry == "astart":
        asyncio.run(team.astart())
    else:
        team.start()
    assert calls == ["first", "second", "third"]
    assert tasks[-1].name == "task_0"
    assert len({task.name for task in tasks}) == 3
