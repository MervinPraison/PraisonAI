"""A task with ``agent_config`` and no agent runs on an agent made from it."""
import asyncio

import pytest

from praisonaiagents import Agent, AgentTeam, Task
from praisonaiagents.model_harness import ScriptedModel


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("memory", [False, True])
def test_a_task_runs_on_the_agent_of_its_config(is_async, memory):
    model = ScriptedModel(["done"])
    config = {"name": "Editor", "role": "Editor", "goal": "Short texts", "backstory": "Ten years", "llm": model}
    task = Task(description="Shorten the text", agent_config=config)
    other = Agent(name="Other", instructions="x", llm=ScriptedModel([]))
    team = AgentTeam(agents=[other], tasks=[task], memory=memory, output="silent")

    result = asyncio.run(team.astart()) if is_async else team.start()

    assert result == "done"
    assert task.agent.name == "Editor"
    assert "Short texts" in str(model.requests[0].messages)
