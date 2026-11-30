"""AgentTeam(memory=True) assigns the shared store to every task (#6671)."""

import pytest

from praisonaiagents import Agent, Task
from praisonaiagents.agents.agents import AgentTeam


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path, monkeypatch):
    # AGENTS.md 9.4: never read the developer's machine or write into the checkout.
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)


class _FakeMemory:
    def __init__(self, config=None, verbose=0):
        self.config = config


def test_team_memory_replaces_task_memory(monkeypatch):
    monkeypatch.setattr("praisonaiagents.memory.memory.Memory", _FakeMemory)
    agent = Agent(
        name="writer", instructions="write", llm="gpt-4o-mini", api_key="sk-test"
    )
    task_without_memory = Task(
        description="uses the team store", expected_output="text", agent=agent
    )
    explicit_memory = _FakeMemory()
    task_with_memory = Task(
        description="starts with its own store",
        expected_output="text",
        agent=agent,
        memory=explicit_memory,
    )
    assert task_with_memory.memory is explicit_memory

    team = AgentTeam(
        agents=[agent], tasks=[task_without_memory, task_with_memory], memory=True
    )

    assert isinstance(team.shared_memory, _FakeMemory)
    assert task_without_memory.memory is team.shared_memory
    assert task_with_memory.memory is team.shared_memory
