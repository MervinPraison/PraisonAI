"""AgentTeam(memory=True) gives the shared memory to its tasks (#6671).

#6671 removes a redundant first assignment loop. This pins the behavior the
issue keeps: a task without memory of its own receives the team's shared
memory, from the single remaining assignment.
"""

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


def test_task_without_memory_gets_shared_memory(monkeypatch):
    monkeypatch.setattr("praisonaiagents.memory.memory.Memory", _FakeMemory)
    agent = Agent(name="writer", instructions="write", llm="gpt-4o-mini")
    task = Task(description="uses the team store", expected_output="text", agent=agent)

    team = AgentTeam(agents=[agent], tasks=[task], memory=True)

    assert isinstance(team.shared_memory, _FakeMemory)
    assert task.memory is team.shared_memory
