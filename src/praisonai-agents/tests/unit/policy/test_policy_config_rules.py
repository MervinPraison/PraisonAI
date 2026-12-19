"""``PolicyEngine(config=PolicyConfig(rules=...))`` enforces the configured rules."""

import json

from praisonaiagents.policy import PolicyAction, PolicyConfig, PolicyEngine, PolicyRule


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
