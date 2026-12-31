"""The hierarchical manager accepts a JSON reply wrapped in a ```json fence."""

from unittest.mock import patch

import pytest

from praisonaiagents import Agent, AgentTeam, Task
from praisonaiagents.llm import LLM
from praisonaiagents.process.manager_schema import ManagerInstructions
from praisonaiagents.process.process import Process


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


def _process():
    worker = Agent(name="Writer", role="Writer", goal="Write", llm="ollama/llama3.1")
    task = Task(
        name="greet",
        description="Say hello",
        expected_output="A greeting",
        agent=worker,
    )
    return Process(
        tasks={0: task}, agents=[worker], manager_llm="ollama/llama3.1"
    ), task


def test_fenced_reply_is_parsed():
    process, _ = _process()
    reply = '```json\n{"task_id": 0, "agent_name": "Writer", "action": "execute"}\n```'

    parsed = process._parse_manager_instructions(reply, ManagerInstructions)

    assert parsed == ManagerInstructions(
        task_id=0, agent_name="Writer", action="execute"
    )


def test_hierarchical_team_runs_the_task_on_fenced_replies():
    worker = Agent(name="Writer", role="Writer", goal="Write", llm="ollama/llama3.1")
    task = Task(
        name="greet",
        description="Say hello",
        expected_output="A greeting",
        agent=worker,
    )
    team = AgentTeam(
        agents=[worker],
        tasks=[task],
        process="hierarchical",
        manager_llm="ollama/llama3.1",
    )
    replies = iter(
        ['```json\n{"task_id": 0, "agent_name": "Writer", "action": "execute"}\n```']
        + ['```json\n{"task_id": 0, "agent_name": "Writer", "action": "stop"}\n```'] * 3
    )

    with (
        patch.object(LLM, "get_response", lambda self, prompt, **kw: next(replies)),
        patch.object(Agent, "chat", lambda self, *a, **k: "Hello."),
    ):
        team.start()

    assert task.status == "completed"
