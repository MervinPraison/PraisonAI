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


def test_the_agent_of_a_config_takes_the_team_model():
    team = AgentTeam(agents=[Agent(name="Other", instructions="x")], tasks=[Task(description="x")],
                     model="team-model", output="silent")

    assert team._create_agent_from_config({"name": "Editor"}).llm == "team-model"
    assert team._create_agent_from_config({"name": "Own", "llm": "own-model"}).llm == "own-model"


def test_the_tools_of_a_config_agent_run_where_the_team_runs(monkeypatch):
    model = ScriptedModel(["done", "done"])
    task = Task(description="x", agent_config={"name": "Editor", "llm": model})
    other = Agent(name="Other", instructions="x", llm=ScriptedModel(["done", "done"]))
    team = AgentTeam(agents=[other], tasks=[task], output="silent", tools_run_on="subprocess")

    for _ in range(2):  # the second run finds task.agent already made
        team.start()
        offered = {t["function"]["name"] for t in model.requests[-1].tools}
        assert {"read_file", "write_file", "list_files"} <= offered


def test_the_agent_of_a_config_takes_the_team_user():
    other = Agent(name="Other", instructions="x")
    team = AgentTeam(agents=[other], tasks=[Task(description="x")], memory={"user_id": "bob"}, output="silent")

    agent = team._create_agent_from_config({"name": "Editor"})

    assert (agent.user_id, agent._team_named_user) == ("bob", True)
