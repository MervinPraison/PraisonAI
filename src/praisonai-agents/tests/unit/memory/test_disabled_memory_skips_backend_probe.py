"""``Agent(memory=False)`` must not probe the memory backend it will never build.

``resolve_agent_memory()`` maps ``None`` and ``False`` to "no memory", so neither
value ever constructs a backend. The availability probe in ``Agent.__init__``
therefore has nothing to check for them, and importing the heavy
``memory.memory`` stack for a disabled agent inverts the intended cost model:
the explicit opt-out was heavier than the default.
"""
import sys

import pytest

from praisonaiagents import Agent

PROBE_TARGET = "praisonaiagents.memory.memory"


@pytest.fixture
def block_memory_backend(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    # Fail the import even if an earlier test loaded the backend.
    monkeypatch.setitem(sys.modules, PROBE_TARGET, None)


def make_agent(memory):
    """Construct a minimal offline agent for the memory probe checks."""
    return Agent(
        name="memory-probe",
        instructions="Return a short answer.",
        api_key="synthetic-offline-fixture",
        reflection=False,
        knowledge=False,
        memory=memory,
    )


@pytest.mark.parametrize("memory", [None, False])
def test_no_memory_does_not_probe_the_backend(block_memory_backend, memory):
    """Both "no memory" forms construct without importing the backend."""
    agent = make_agent(memory=memory)
    assert agent.memory is None


@pytest.mark.parametrize("memory", ["sqlite", {"learn": True}])
def test_requested_memory_still_fails_fast_without_dependencies(block_memory_backend, memory):
    """A real memory request keeps the install-hint ImportError."""
    with pytest.raises(ImportError, match="pip install"):
        make_agent(memory=memory)
