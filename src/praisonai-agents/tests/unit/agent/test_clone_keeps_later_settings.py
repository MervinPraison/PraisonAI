"""clone_for_channel() keeps what was set on the agent after it was built."""
import asyncio

import pytest

from praisonaiagents import Agent
from praisonaiagents.permissions import PermissionMode
from praisonaiagents.policy import PolicyConfig, PolicyEngine

RULES = PolicyConfig(rules=[{"resource": "tool:fetch_*", "action": "deny"}])


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


def _agent(**kwargs):
    calls = []

    def fetch_price(item: str) -> str:
        """Price of an item."""
        calls.append(item)
        return "3"

    return Agent(name="shop", instructions="x", model="gpt-4o-mini", tools=[fetch_price], **kwargs), calls


@pytest.mark.parametrize("is_async", [False, True])
def test_a_denied_tool_stays_denied_on_the_clone(is_async):
    agent, calls = _agent()
    agent.policy = PolicyEngine(RULES)
    clone = agent.clone_for_channel()
    call = ("fetch_price", {"item": "tea"})
    result = asyncio.run(clone.execute_tool_async(*call)) if is_async else clone.execute_tool(*call)
    assert result["policy_denied"] and not calls
    assert clone.policy is agent.policy


def test_a_clone_without_a_policy_runs_its_tools():
    agent, calls = _agent()
    clone = agent.clone_for_channel()
    clone.execute_tool("fetch_price", {"item": "tea"})
    assert clone.policy is None and calls == ["tea"]


def test_the_policies_of_plugins_stay_when_the_agent_has_none(monkeypatch):
    agent, _calls = _agent()
    engine = PolicyEngine(RULES)
    monkeypatch.setattr(Agent, "_merge_plugin_subsystems", lambda self: setattr(self, "_policy", engine))
    assert agent.policy is None and agent.clone_for_channel().policy is engine


@pytest.mark.parametrize("name, value", [
    ("auto_memory", True), ("output_style", "brief"), ("reasoning_effort", "high"), ("thinking_budget", 2048),
])
def test_a_property_set_later_is_kept(name, value):
    agent, _calls = _agent()
    setattr(agent, name, value)
    clone = agent.clone_for_channel()
    assert getattr(clone, name) == getattr(agent, name) == value
    assert clone._llm_init_params == agent._llm_init_params


def test_reasoning_effort_of_the_constructor_is_kept():
    agent, _calls = _agent(reasoning_effort="high")
    assert agent.clone_for_channel().reasoning_effort == "high"


def test_rules_that_are_off_stay_off(tmp_path):
    (tmp_path / "AGENTS.md").write_text("Answer in French.")
    agent, _calls = _agent(rules=False)
    assert agent.clone_for_channel()._rules_enabled is False


def test_a_stricter_permission_mode_is_kept():
    agent, _calls = _agent()
    agent._permission_mode = PermissionMode.PLAN
    assert agent.clone_for_channel()._permission_mode is PermissionMode.PLAN
