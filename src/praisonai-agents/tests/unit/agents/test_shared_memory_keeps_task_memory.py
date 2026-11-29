"""Team shared memory fills in for tasks without one; it never replaces a task's own (#6671).

``AgentTeam(memory=True)`` builds one shared ``Memory`` and gives it to every
task that has no memory of its own. A second loop used to run right after and
overwrite *every* task's memory, so a task built with its own store silently
read and wrote the team's store instead.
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


def test_task_keeps_its_own_memory(monkeypatch):
    monkeypatch.setattr("praisonaiagents.memory.memory.Memory", _FakeMemory)
    agent = Agent(name="writer", instructions="write", llm="gpt-4o-mini")
    own = object()
    keeps = Task(description="uses its own store", expected_output="text", agent=agent)
    keeps.memory = own
    shares = Task(description="uses the team store", expected_output="text", agent=agent)

    team = AgentTeam(
        agents=[agent], tasks=[keeps, shares],
        memory=True,
    )

    assert isinstance(team.shared_memory, _FakeMemory)
    assert shares.memory is team.shared_memory
    assert keeps.memory is own, "shared memory must not overwrite a task's own memory"
