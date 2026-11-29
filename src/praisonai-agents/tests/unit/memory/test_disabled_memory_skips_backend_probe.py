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


def make_agent(**kwargs):
    """Construct a minimal offline agent for the memory probe checks."""
    return Agent(
        name="memory-probe",
        instructions="Return a short answer.",
        api_key="synthetic-offline-fixture",
        reflection=False,
        knowledge=False,
        **kwargs,
    )


@pytest.mark.parametrize("memory", [None, False])
def test_no_memory_does_not_probe_the_backend(monkeypatch, memory):
    """Both "no memory" forms construct without importing the backend."""
    # A blocked import makes the probe observable even when an earlier test in
    # the session already imported this module.
    monkeypatch.setitem(sys.modules, PROBE_TARGET, None)
    agent = make_agent(memory=memory)
    assert agent.memory is None


@pytest.mark.parametrize("memory", ["sqlite", {"learn": True}])
def test_requested_memory_still_fails_fast_without_dependencies(monkeypatch, memory):
    """A real memory request keeps the install-hint ImportError."""
    monkeypatch.setitem(sys.modules, PROBE_TARGET, None)
    with pytest.raises(ImportError, match="pip install"):
        make_agent(memory=memory)


def test_disabled_memory_leaves_the_backend_stack_unimported():
    """``memory=False`` adds no ``praisonaiagents.memory`` modules."""
    before = {name for name in sys.modules if name.startswith("praisonaiagents.memory")}
    make_agent(memory=False)
    newly_imported = {
        name for name in sys.modules if name.startswith("praisonaiagents.memory")
    } - before
    assert newly_imported == set()
