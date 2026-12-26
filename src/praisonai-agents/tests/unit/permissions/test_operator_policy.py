"""``deny`` rules of an operator policy file hold for every agent, whatever else allows the call."""

import asyncio
import os
import re
import sys

import pytest
import yaml

from praisonaiagents import Agent
from praisonaiagents.permissions import PermissionAction, PermissionManager, PermissionRule
from praisonaiagents.permissions import user_rules
from praisonaiagents.permissions.manager import attach_file_permissions
from praisonaiagents.permissions.user_rules import get_operator_rules, set_user_permissions

POLICY = {"lookup": "deny", "bash:rm *": "deny", "read:*.txt": "deny"}
DENIED = [
    ("lookup", {"q": "a"}),
    ("execute_command", {"command": "rm x"}),
    ("execute_command", {"command": "ls && rm x"}),
    ("read_file", {"filepath": "notes.txt"}),
]


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    for name in ("PRAISONAI_AUTO_APPROVE", "PRAISONAI_TOOL_SAFETY", "PRAISONAI_SYSTEM_POLICY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("praisonaiagents.permissions.manager.DEFAULT_PERMISSIONS_DIR", str(tmp_path / "perms"))
    monkeypatch.setattr(user_rules, "_approve", True)
    monkeypatch.setattr(user_rules, "_policies", None)
    monkeypatch.setattr(user_rules, "OPERATOR_POLICY_PATH", str(tmp_path / "system.yml"))
    monkeypatch.chdir(tmp_path)
    previous = set_user_permissions(None)
    yield
    set_user_permissions(previous)


@pytest.fixture
def write(tmp_path, monkeypatch):
    """Write a policy, given as rules or as text, to the system file or the one the variable names."""
    def _write(content, source="named"):
        path = tmp_path / f"{source}.yml"
        path.write_text(content if isinstance(content, str) else yaml.safe_dump({"permissions": content}))
        if source == "named":
            monkeypatch.setenv("PRAISONAI_SYSTEM_POLICY", str(path))
        return path

    return _write


def _agent(**settings):
    def lookup(q: str) -> str:
        """Look up."""
        return "RAN"

    def other(q: str) -> str:
        """Not named by the policy."""
        return "RAN"

    def execute_command(command: str) -> str:
        """Run a command."""
        return "RAN"

    def read_file(filepath: str) -> str:
        """Read a file."""
        return "RAN"

    return Agent(**{"name": "a", "instructions": "x", "tools": [lookup, other, execute_command, read_file], **settings})


def _run(agent, call, is_async=False):
    return str(asyncio.run(agent.execute_tool_async(*call)) if is_async else agent.execute_tool(*call))


def _allow(priority):
    return {pattern: {"action": "allow", "priority": priority} for pattern in POLICY}


def _agent_with(lift):
    """An agent for which *lift* allows all that the policy denies."""
    if lift == "user rules":
        set_user_permissions(_allow(999))
    if lift == "saved answers":
        for pattern in POLICY:
            PermissionManager().approve(pattern, True, scope="always")
    agent = _agent(approval={
        "auto-approve": True, "bypass": "bypass", "permissions block": {"permissions": _allow(1000)}}.get(lift))
    if lift == "own rules":
        for pattern in POLICY:
            agent._permission_manager.add_rule(
                PermissionRule(pattern=pattern, action=PermissionAction.ALLOW, priority=1000))
    if lift == "project file":
        attach_file_permissions(agent, {}, {"permissions": _allow(1000)})
    return agent


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("lift", [
    "nothing", "user rules", "own rules", "saved answers", "bypass", "auto-approve", "permissions block", "project file"])
def test_nothing_lifts_a_denial_of_the_operator(write, lift, is_async):
    write(POLICY)
    agent = _agent_with(lift)
    for call in DENIED:
        assert agent._check_permission_manager_deny(*call) is not None, call
        assert "blocked by permission policy" in _run(agent, call, is_async), call
    assert _run(agent, ("other", {"q": "a"}), is_async) == "RAN"


@pytest.mark.parametrize("lift", ["bypass", "auto-approve"])
def test_other_commands_and_files_are_left_alone(write, lift):
    write(POLICY)
    agent = _agent_with(lift)
    for call in (("execute_command", {"command": "ls && pwd"}), ("read_file", {"filepath": "notes.md"})):
        assert "RAN" in _run(agent, call), call


def test_a_narrower_allow_of_the_user_is_no_exception(write):
    write({"bash:*": "deny"})
    set_user_permissions({"bash:git *": "allow"})
    assert PermissionManager().check("bash:git status").action == PermissionAction.DENY


@pytest.mark.parametrize("weaker", [{"agent_name": "someone else"}, {"enabled": False}])
@pytest.mark.parametrize("first, second", [("system", "named"), ("named", "system")])
def test_rules_of_both_files_count(write, first, second, weaker):
    """Also where one file has a rule for the same pattern that denies less."""
    write({"lookup": "deny", "bash:rm *": "deny"}, first)
    weaker = {"action": "deny", **weaker}
    write({"lookup": weaker, "execute_command:rm *": weaker, "other": "deny"}, second)
    agent = _agent(approval="bypass")
    for call in (DENIED[0], DENIED[1], ("other", {"q": "a"})):
        assert "blocked by permission policy" in _run(agent, call), call
    assert set(get_operator_rules()) == {"lookup", "bash:rm *", "execute_command:rm *", "other"}


def test_a_rule_may_be_a_regex_or_name_one_agent(write):
    write({"^bash:(rm|dd) ": {"action": "deny", "is_regex": True}, "lookup": {"action": " Deny ", "agent_name": "b"}})
    one, two = _agent(approval=True), _agent(approval=True, name="b")
    for agent in (one, two):
        assert "blocked by permission policy" in _run(agent, ("execute_command", {"command": "dd x"}))
    assert _run(one, ("lookup", {"q": "a"})) == "RAN"
    assert "blocked by permission policy" in _run(two, ("lookup", {"q": "a"}))


def test_the_policy_is_read_once_per_process(write, monkeypatch):
    path = write(POLICY)
    _agent()
    path.unlink()
    monkeypatch.delenv("PRAISONAI_SYSTEM_POLICY")
    set_user_permissions(None)
    assert "blocked by permission policy" in _run(_agent(approval="bypass"), DENIED[0])


def test_the_rules_are_not_listed_saved_or_cleared_as_own_rules(write):
    write(POLICY)
    manager = PermissionManager()
    manager.save_rules()
    assert manager.get_rules() == []
    manager.clear_rules()
    assert manager.check("lookup").action == PermissionAction.DENY


def test_without_a_policy_nothing_changes(monkeypatch):
    monkeypatch.setitem(sys.modules, "yaml", None)  # importing it would fail
    assert get_operator_rules() == {}


@pytest.mark.parametrize("folder", [
    "missing", "empty", "a file",
    pytest.param("a link", marks=pytest.mark.skipif(os.name == "nt", reason="symlinks need a privilege on Windows"))])
def test_without_a_policy_no_manager_is_attached(tmp_path, monkeypatch, folder):
    if folder == "empty":
        (tmp_path / "etc").mkdir()
    elif folder == "a file":
        (tmp_path / "etc").write_text("")
    elif folder == "a link":
        (tmp_path / "real").mkdir()
        (tmp_path / "etc").symlink_to(tmp_path / "real")
    monkeypatch.setattr(user_rules, "OPERATOR_POLICY_PATH", str(tmp_path / "etc" / "policy.yml"))
    assert _agent()._permission_manager is None


@pytest.mark.parametrize("source", ["system", "named"])
@pytest.mark.parametrize("content", [
    "", "lookup", "[]", "permissions: [", "\x01", "permissions:", "permissions: {}", "permissions: [lookup]",
    "rules: {lookup: deny}", "permissions: {lookup: deny}\nnetwork: {}",
    "permissions: {lookup: allow}", "permissions: {lookup: ask}", "permissions: {lookup: denied}",
    "permissions: {lookup: off}", "permissions: {lookup: }", "permissions: {lookup: [deny]}",
    "permissions: {lookup: {agent_name: a}}", "permissions: {lookup: {action: off}}",
    "permissions: {lookup: {action: allow}}", "permissions: {lookup: {action: deny, agent: a}}",
    "permissions: {lookup: {action: deny, agent_name: [a]}}", "permissions: {lookup: {action: deny, is_regex: 'no'}}",
    "permissions: {lookup: {action: deny, enabled: }}", "permissions: {lookup: {action: deny, priority: high}}",
    "permissions: {'(': {action: deny, is_regex: true}}", "permissions: {404: deny}", "permissions: {' ': deny}",
    "permissions: {read:*.txt: deny, lookup: allow}", "permissions: {lookup: !!bool deny}",
    # YAML itself would keep the last of two equal keys.
    "permissions: {lookup: deny}\npermissions: {other: deny}",
    "permissions: {lookup: deny, lookup: {action: deny, agent_name: b}}",
])
def test_no_agent_is_built_with_an_invalid_policy(write, source, content):
    path = write(content, source)
    for approval in (None, {"permissions": {"other": "allow"}}):  # and again: the error is not remembered as "no rules"
        with pytest.raises(ValueError, match=re.escape(str(path))):
            _agent(approval=approval)


@pytest.mark.parametrize("kind", ["missing", "folder"])
def test_a_named_policy_that_cannot_be_read_stops_the_build(tmp_path, monkeypatch, kind):
    path = tmp_path / "policy.yml"
    if kind == "folder":
        path.mkdir()
    monkeypatch.setenv("PRAISONAI_SYSTEM_POLICY", str(path))
    with pytest.raises(ValueError, match=re.escape(f"{path} cannot be read")):
        _agent()


@pytest.mark.skipif(os.name == "nt", reason="symlinks need a privilege on Windows")
@pytest.mark.parametrize("link", ["file", "folder"])
def test_a_link_whose_target_appears_after_the_read_is_not_an_absent_policy(tmp_path, monkeypatch, link):
    target, path = tmp_path / "later", tmp_path / "etc"
    path.symlink_to(target)
    if link == "folder":  # such as a volume that is mounted just then
        path = path / "policy.yml"
    monkeypatch.setattr(user_rules, "OPERATOR_POLICY_PATH", str(path))

    def too_early(*args, **kwargs):
        try:
            return open(*args, **kwargs)
        finally:
            if link == "folder":
                target.mkdir()
            (target / "policy.yml" if link == "folder" else target).write_text("permissions: {lookup: deny}")

    monkeypatch.setattr(user_rules, "open", too_early, raising=False)
    with pytest.raises(ValueError, match="cannot be read"):
        get_operator_rules()
    monkeypatch.delattr(user_rules, "open")
    assert get_operator_rules() == {"lookup": "deny"}  # the failure was not kept


@pytest.mark.skipif(os.name == "nt", reason="symlinks need a privilege on Windows")
@pytest.mark.parametrize("link", ["file", "folder"])
def test_a_system_policy_that_links_to_nothing_stops_the_build(tmp_path, monkeypatch, link):
    if link == "file":
        (tmp_path / "system.yml").symlink_to(tmp_path / "gone.yml")
    else:  # such as a volume that is not mounted
        (tmp_path / "etc").symlink_to(tmp_path / "gone")
        monkeypatch.setattr(user_rules, "OPERATOR_POLICY_PATH", str(tmp_path / "etc" / "policy.yml"))
    with pytest.raises(ValueError, match="cannot be read"):
        _agent()


def test_no_agent_is_built_when_the_policy_cannot_be_applied(write, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("no manager")

    write(POLICY)
    monkeypatch.setattr(PermissionManager, "__init__", fail)
    with pytest.raises(ValueError, match="could not be applied to agent 'a': no manager"):
        _agent()
