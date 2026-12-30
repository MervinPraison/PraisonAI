"""What can be set as ``agent.policy``."""
import asyncio

import pytest

from praisonaiagents import Agent
from praisonaiagents.policy import PolicyConfig, PolicyEngine, create_deny_tools_policy

CONFIG = PolicyConfig(rules=[{"resource": "tool:fetch_*", "action": "deny"}])


def fetch_price(item: str) -> str:
    """Price of an item."""
    return "3 pounds"


def list_items() -> str:
    """All items."""
    return "tea"


@pytest.fixture
def agent(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    return Agent(name="shop", instructions="x", model="gpt-4o-mini", tools=[fetch_price, list_items])


def test_a_config_becomes_an_engine_that_applies_its_rules(agent):
    agent.policy = CONFIG
    assert isinstance(agent.policy, PolicyEngine) and agent.policy.config is CONFIG
    assert agent.execute_tool("fetch_price", {"item": "tea"})["policy_denied"]
    assert asyncio.run(agent.execute_tool_async("fetch_price", {"item": "tea"}))["policy_denied"]
    assert agent.execute_tool("list_items", {}) == "tea"


def test_an_engine_is_kept_and_none_removes_it(agent):
    engine = PolicyEngine(CONFIG)
    agent.policy = engine
    assert agent.policy is engine
    agent.policy = None
    assert agent.policy is None


def test_an_engine_of_the_user_only_needs_its_check(agent):
    class Own:
        def check_tool(self, tool_name, tool_input=None):
            raise RuntimeError("no answer")

    agent.policy = Own()
    assert agent.execute_tool("list_items", {})["policy_denied"]


@pytest.mark.parametrize("value", ["strict", {"rules": []}, PolicyConfig, create_deny_tools_policy(["fetch_price"])])
def test_another_type_is_refused(agent, value):
    with pytest.raises(TypeError, match="PolicyEngine or a PolicyConfig"):
        agent.policy = value
    assert agent.policy is None
