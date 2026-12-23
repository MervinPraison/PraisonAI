"""Mandatory operator policy tier (``PRAISONAI_SYSTEM_POLICY``)."""

import asyncio
import json

import pytest

from praisonaiagents.permissions import (
    PermissionAction,
    PermissionManager,
    PermissionMode,
    PermissionRule,
)
from praisonaiagents.permissions.manager import SYSTEM_POLICY_ENV


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(SYSTEM_POLICY_ENV, raising=False)


def _policy(tmp_path, monkeypatch, text, name="policy.yml"):
    path = tmp_path / name
    path.write_text(text)
    monkeypatch.setenv(SYSTEM_POLICY_ENV, str(path))
    return path


def _manager(tmp_path):
    return PermissionManager(storage_dir=str(tmp_path / "store"))


def test_permission_rule_preserves_legacy_positional_metadata():
    rule = PermissionRule(
        "example", PermissionAction.ASK, "", False, 0, None, True,
        "legacy-id", 1.25,
    )
    assert rule.id == "legacy-id"
    assert rule.created_at == 1.25
    assert rule.mandatory is False


def test_no_policy_keeps_current_behaviour(tmp_path):
    mgr = _manager(tmp_path)
    assert mgr._mandatory_rules == []
    assert mgr.check("bash:ls").action == PermissionAction.ASK
    assert mgr.mandatory_action("write_file") is None
    mgr.load_rules_from_config({"bash:*": "allow"})
    assert mgr.check("bash:rm -rf x").action == PermissionAction.ALLOW


def test_mandatory_deny_beats_user_rule_config_and_saved_approval(tmp_path, monkeypatch):
    _policy(tmp_path, monkeypatch, "'bash:rm *': deny\nwrite_file: deny\n")
    mgr = _manager(tmp_path)
    mgr.add_rule(PermissionRule(pattern="bash:*", action=PermissionAction.ALLOW, priority=1000))
    mgr.load_rules_from_config({"write_file": "allow"})
    mgr.approve("bash:rm -rf /tmp/x", True, scope="always")

    assert mgr.check("bash:rm -rf /tmp/x").action == PermissionAction.DENY
    assert mgr.check("write_file").action == PermissionAction.DENY
    assert mgr.is_denied("write_file") is True
    # Compound commands are decomposed against the mandatory tier too.
    assert mgr.check("bash:echo hi && rm -rf /").action == PermissionAction.DENY
    assert mgr.mandatory_action("bash:echo hi && rm -rf /") == PermissionAction.DENY
    # Ordinary allows still work for targets the operator does not restrict.
    assert mgr.check("bash:ls").action == PermissionAction.ALLOW
    assert mgr.mandatory_action("bash:ls") is None


def test_mandatory_ask_ignores_saved_approval(tmp_path, monkeypatch):
    _policy(tmp_path, monkeypatch, json.dumps([{"pattern": "deploy", "action": "ask"}]), "p.json")
    mgr = _manager(tmp_path)
    mgr.approve("deploy", True, scope="always")
    mgr.load_rules_from_config({"deploy": "allow"})
    res = mgr.check("deploy")
    assert res.action == PermissionAction.ASK and res.approved is None
    assert mgr.resolve_tool_action("deploy") == PermissionAction.ASK
    assert mgr.mandatory_action("deploy") == PermissionAction.ASK


def test_mandatory_allow_can_be_narrowed_not_widened(tmp_path, monkeypatch):
    _policy(tmp_path, monkeypatch, "'bash:git *': allow\n")
    mgr = _manager(tmp_path)
    assert mgr.check("bash:git status").action == PermissionAction.ALLOW
    mgr.load_rules_from_config({"bash:git push*": "deny"})
    assert mgr.check("bash:git push origin").action == PermissionAction.DENY
    assert mgr.mandatory_action("bash:git push origin") is None


def test_mandatory_rules_cannot_be_removed_or_persisted(tmp_path, monkeypatch):
    _policy(tmp_path, monkeypatch, "write_file: deny\n")
    mgr = _manager(tmp_path)
    rule_id = mgr._mandatory_rules[0].id
    assert mgr.remove_rule(rule_id) is False
    mgr.clear_rules()
    mgr.add_rule(PermissionRule(pattern="other", action=PermissionAction.ALLOW))
    assert mgr.check("write_file").action == PermissionAction.DENY
    saved = json.loads((tmp_path / "store" / "rules.json").read_text())
    assert [r["pattern"] for r in saved] == ["other"]
    assert all(r["mandatory"] is False for r in saved)
    assert all(r["pattern"] != "write_file" for r in mgr.to_dict()["rules"])


def test_python_mandatory_rule_goes_to_operator_tier(tmp_path):
    mgr = _manager(tmp_path)
    mgr.add_rule(PermissionRule(pattern="tool:*", action=PermissionAction.DENY, mandatory=True))
    assert mgr.get_rules() == []
    assert mgr.mandatory_action("send_email") == PermissionAction.DENY
    assert not (tmp_path / "store" / "rules.json").exists()


@pytest.mark.parametrize("text", ["not: [valid", "[{\"pattern\": \"x\", \"action\": \"nope\"}]", "42"])
def test_invalid_policy_fails_closed(tmp_path, monkeypatch, text):
    _policy(tmp_path, monkeypatch, text)
    mgr = _manager(tmp_path)
    assert mgr.check("bash:ls").action == PermissionAction.DENY
    assert mgr.mandatory_action("anything") == PermissionAction.DENY


def test_missing_policy_file_fails_closed(tmp_path, monkeypatch):
    monkeypatch.setenv(SYSTEM_POLICY_ENV, str(tmp_path / "absent.yml"))
    assert _manager(tmp_path).check("bash:ls").action == PermissionAction.DENY


def test_rule_mandatory_round_trip():
    rule = PermissionRule(pattern="x", action=PermissionAction.DENY, mandatory=True)
    assert PermissionRule.from_dict(rule.to_dict()).mandatory is True
    assert PermissionRule.from_dict({"pattern": "x"}).mandatory is False


def test_agent_without_permissions_is_bound_by_policy(tmp_path, monkeypatch):
    from praisonaiagents import Agent

    _policy(tmp_path, monkeypatch, "write_file: deny\n'bash:rm *': deny\n")
    agent = Agent(name="ops", instructions="test")
    assert agent._permission_manager is not None
    assert agent._tool_name_allowed("write_file") is False
    # The user store is not read or written for a policy-only manager.
    assert agent._permission_manager.storage_dir is None

    result = agent._check_tool_approval_sync("write_file", {})
    assert isinstance(result, dict) and result.get("permission_denied") is True


def test_bypass_cannot_cross_mandatory_tier(tmp_path, monkeypatch):
    from praisonaiagents import Agent

    _policy(tmp_path, monkeypatch, "'bash:rm *': deny\ndeploy: ask\n")
    agent = Agent(name="ops", instructions="test")
    agent._permission_mode = PermissionMode.BYPASS

    sync = agent._check_tool_approval_sync("execute_command", {"command": "ls && rm -rf /"})
    assert isinstance(sync, dict) and sync.get("permission_denied") is True
    ask = asyncio.run(agent._check_tool_approval_async("deploy", {}))
    assert isinstance(ask, dict) and ask.get("permission_denied") is True


def test_bypass_still_skips_ordinary_rules(tmp_path):
    from praisonaiagents import Agent

    mgr = _manager(tmp_path)
    mgr.load_rules_from_config({"write_file": "deny"})
    agent = Agent(name="ops", instructions="test")
    agent._permission_manager = mgr
    agent._permission_mode = PermissionMode.BYPASS
    assert agent._check_permission_manager_deny("write_file", {}, mandatory_only=True) is None
    assert agent._check_permission_manager_deny("write_file", {}) is not None
