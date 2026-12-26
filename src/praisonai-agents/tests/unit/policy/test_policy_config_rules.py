"""``PolicyEngine(config=PolicyConfig(rules=...))`` enforces the configured rules."""

import json

import pytest

from praisonaiagents.policy import (
    Policy,
    PolicyAction,
    PolicyConfig,
    PolicyEngine,
    PolicyRule,
)
from praisonaiagents.policy.engine import create_deny_tools_policy


def test_inline_and_learned_rules_are_enforced(tmp_path):
    rules_file = tmp_path / "policy.rules"
    rules_file.write_text(
        json.dumps({"rules": [{"action": "deny", "resource": "tool:delete_file"}]})
    )
    engine = PolicyEngine(
        PolicyConfig(
            rules=[{"action": "deny", "resource": "tool:run_shell"}],
            rules_file=str(rules_file),
            learn=True,
        )
    )

    assert engine.check_tool("run_shell").allowed is False
    assert engine.check_tool("delete_file").allowed is False
    assert engine.check_tool("read_file").allowed is True


def test_inline_rule_wins_over_learned_rule(tmp_path):
    rules_file = tmp_path / "policy.rules"
    rules_file.write_text(
        json.dumps({"rules": [{"action": "allow", "resource": "tool:run_shell"}]})
    )
    engine = PolicyEngine(
        PolicyConfig(
            rules=[{"action": "deny", "resource": "tool:run_shell"}],
            rules_file=str(rules_file),
            learn=True,
        )
    )

    assert engine.check_tool("run_shell").allowed is False


def test_policy_rule_objects_keep_their_condition():
    rule = PolicyRule(
        action=PolicyAction.DENY,
        resource="tool:run_shell",
        condition=lambda ctx: ctx["tool_input"].get("sudo", False),
    )
    engine = PolicyEngine(PolicyConfig(rules=[rule]))

    assert engine.check_tool("run_shell", {"sudo": True}).allowed is False
    assert engine.check_tool("run_shell", {"sudo": False}).allowed is True


def test_learned_allow_never_overrides_a_deny_policy(tmp_path):
    config = PolicyConfig(rules_file=str(tmp_path / "policy.rules"), learn=True, strict_mode=True)
    config.save_learned_rule("tool:run_shell")
    config.save_learned_rule("tool:read_file")
    engine = PolicyEngine(config)
    assert engine.check_tool("run_shell").allowed is True

    engine.add_policy(create_deny_tools_policy(["run_*"]))
    assert engine.check_tool("run_shell").allowed is False
    assert engine.check_tool("read_file").allowed is True


@pytest.mark.parametrize("priority", [5, 0, -1])
def test_inline_allow_never_overrides_a_deny_policy(priority):
    engine = PolicyEngine(PolicyConfig(rules=[
        {"action": "allow", "resource": "tool:*"},
    ]))
    engine.add_policy(Policy(name="p", priority=priority, rules=[
        PolicyRule(action="deny", resource="tool:run_shell"),
    ]))
    assert engine.check_tool("run_shell").allowed is False
    assert engine.check_tool("read_file").allowed is True


@pytest.mark.parametrize("rule", [
    {"action": "allow", "resouce": "tool:read_file"},
    {"action": "allow", "resource": ""},
    {"action": "allow", "match": None},
])
def test_rule_without_a_resource_is_rejected(rule):
    with pytest.raises(ValueError, match="resource"):
        PolicyEngine(PolicyConfig(strict_mode=True, rules=[rule]))


def test_match_key_and_priority_are_honoured():
    engine = PolicyEngine(PolicyConfig(rules=[
        {"action": "allow", "match": "tool:*"},
        {"action": "deny", "match": "tool:run_shell", "priority": 5},
    ]))
    assert engine.check_tool("run_shell").allowed is False
    assert engine.check_tool("read_file").allowed is True


@pytest.mark.parametrize("action, allowed", [("allow", True), ("deny", False), ("ask", False)])
def test_rule_action_may_be_a_string(action, allowed):
    engine = PolicyEngine(PolicyConfig(
        log_decisions=True, rules=[PolicyRule(action=action, resource="tool:read_file")],
    ))
    result = engine.check_tool("read_file")
    assert result.allowed is allowed
    assert result.action is PolicyAction(action)


def test_unknown_rule_action_is_rejected():
    with pytest.raises(ValueError, match="dney"):
        PolicyRule(action="dney", resource="tool:read_file")


def test_documented_agent_usage_is_enforced():
    """The example in the PolicyConfig docstring runs as written and its rules apply."""
    import textwrap

    from praisonaiagents import Agent

    agent = Agent(name="Assistant")
    example = textwrap.dedent(PolicyConfig.__doc__.split("Usage::")[1])
    exec(example, {"agent": agent, "PolicyConfig": PolicyConfig, "PolicyEngine": PolicyEngine})

    assert agent.policy.check_tool("rm notes").allowed is False
    assert agent.policy.check_tool("pip list").allowed is True
