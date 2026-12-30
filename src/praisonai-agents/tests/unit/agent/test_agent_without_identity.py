"""Agent(tools=[...]) or Agent(model=...) alone builds a plain assistant."""
import pytest

from praisonaiagents import Agent
from praisonaiagents.agent import RouterAgent

DEFAULT = "You are a helpful assistant."


def lookup(word: str) -> str:
    """Look up a word."""
    return word


@pytest.mark.parametrize("kwargs", [{}, {"model": "gpt-6-luna"}, {"tools": [lookup]}])
def test_no_identity_gets_the_default_instructions(kwargs):
    agent = Agent(**kwargs)
    assert agent.instructions == DEFAULT
    assert agent.role == "Assistant"
    assert DEFAULT in agent._build_system_prompt()


def test_router_agent_needs_no_name():
    assert RouterAgent(models=["gpt-6-luna"]).instructions == DEFAULT


@pytest.mark.parametrize("field", ["name", "role", "goal", "backstory"])
def test_one_field_keeps_its_own_defaults(field):
    assert Agent(**{field: "Accountant"}).instructions is None
