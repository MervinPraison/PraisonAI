"""The permission rules a user writes are read in one way, and none of them is left out."""

import pytest

from praisonaiagents import Agent
from praisonaiagents.permissions import PermissionAction, PermissionManager
from praisonaiagents.permissions.config_rules import PermissionRulesError, read_permission_rules
from praisonaiagents.permissions.manager import attach_file_permissions
from praisonaiagents.permissions.user_rules import set_user_permissions


@pytest.fixture(autouse=True)
def no_rules(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.setattr("praisonaiagents.permissions.manager.DEFAULT_PERMISSIONS_DIR", str(tmp_path / "perms"))
    monkeypatch.chdir(tmp_path)
    previous = set_user_permissions({})
    yield
    set_user_permissions(previous)


UNREADABLE = [
    ({"bash:*": "denny"}, "'bash:*' has the action 'denny'"),
    ({"bash:*": None}, "'bash:*' has the action None"),
    ({"bash:*": ["deny"]}, "'bash:*' has the action"),
    ({"bash:*": {"action": "denny"}}, "'bash:*' has the action 'denny'"),
    ({"bash:*": {"acton": "deny"}}, "unknown field 'acton'"),
    ({"agents": {"writer": {"role": "Writer"}}}, "unknown field 'writer'"),
    ({"web:*": {"action": "allow", "priority": "high"}}, "priority must be a number"),
    ({"web:*": {"action": "allow", "agent_name": ["a"]}}, "agent_name must be text"),
    ({"(": {"action": "deny", "is_regex": True}}, "invalid regex"),
    ({404: "deny"}, "must be text, got 404"),
    ({"default": "denny"}, "'default' has the action 'denny'"),
    ({"rules": ["bash:*"]}, "needs a pattern and an action"),
    ({"rules": [{"action": "deny"}]}, "needs a pattern and an action"),
    ({"rules": [{"pattern": "bash:*"}]}, "needs a pattern and an action"),
    ({"rules": [{"pattern": "a", "action": "deny"}, {"pattern": "a", "action": "allow"}]}, "two different rules"),
    ({"rules": "bash:*"}, "'rules' has the action"),
    ({"rules": {"bash:*": "dney"}}, "has the action 'dney'"),
    ({"deny": {"action": "bash:*"}}, "'deny' has the action"),
    ({"deny": {"bash:*": True}}, "'deny' must list patterns"),
    ({"deny": 5}, "'deny' must list patterns"),
    ({"deny": [404]}, "must list patterns as text, got 404"),
    ({"permissions": ["bash:*"]}, "must map patterns to allow, deny or ask, got list"),
    (["bash:*"], "must map patterns to allow, deny or ask, got list"),
    ("deny", "must map patterns to allow, deny or ask, got str"),
]


@pytest.mark.parametrize("rules, problem", UNREADABLE)
def test_rules_that_cannot_be_read_are_refused(rules, problem):
    with pytest.raises(PermissionRulesError) as error:
        read_permission_rules(rules)
    assert problem in str(error.value)


@pytest.mark.parametrize("rules", ["junk", 5, ["bash:*"], [{"pattern": "bash:*", "action": "deny"}]])
def test_no_agent_runs_with_rules_of_a_wrong_type(rules):
    with pytest.raises(ValueError, match="could not be applied to agent"):
        Agent(name="a", instructions="x", approval={"permissions": rules})


def test_a_default_holds_next_to_a_rule_that_is_switched_off():
    rules = {"default": "deny", "*": {"action": "allow", "enabled": False}, "read:*": "allow"}
    assert list(read_permission_rules(rules).items()) == [("read:*", "allow"), ("*", "deny")]


@pytest.mark.parametrize("source", ["user", "python", "file", "manager"])
def test_no_agent_runs_without_a_rule_that_cannot_be_read(source):
    rules = {"write:*": "deny", "bash:*": "denny"}
    with pytest.raises(ValueError, match="'bash:.*' has the action 'denny'"):
        if source == "user":
            set_user_permissions(rules)
            Agent(name="a", instructions="x")
        elif source == "python":
            Agent(name="a", instructions="x", approval={"permissions": rules})
        elif source == "file":
            attach_file_permissions(Agent(name="a", instructions="x"), {}, {"permissions": rules})
        else:
            PermissionManager().load_rules_from_config(rules)


@pytest.mark.parametrize("rules, expected", [
    (None, {}),
    ({}, {}),
    ({"bash:*": " Deny ", "read:*": PermissionAction.ALLOW}, {"bash:*": "deny", "read:*": "allow"}),
    ({"permissions": {"bash:*": "deny"}}, {"bash:*": "deny"}),
    ({"permissions": {"deny": "bash:*"}}, {"bash:*": "deny"}),
    ({"deny": None, "allow": ["read:*"]}, {"read:*": "allow"}),
    ({"default": "ask", "read:*": "allow"}, {"read:*": "allow", "*": "ask"}),
    ({"default": "ask", "rules": [{"pattern": "bash:*", "action": "deny"}]},
     {"bash:*": {"action": "deny"}, "*": "ask"}),
    ({"rules": {"bash:*": "Deny", "read:*": {"action": "allow"}}}, {"bash:*": "deny", "read:*": {"action": "allow"}}),
    ({"rules": [{"pattern": "bash:*", "action": "allow", "enabled": False}]}, {}),
    ({"bash:*": "deny", "rules": [{"pattern": "bash:*", "action": "ask"}]}, {"bash:*": "deny"}),
    ({"read:*": "allow", "rules": {"read:*.env": "deny"}}, {"read:*.env": "deny", "read:*": "allow"}),
    ({"rules": {"bash:*": "deny"}, "bash:*": "allow"}, {"bash:*": "deny"}),
    ({"lookup": {"action": "deny", "enabled": False}, "allow": ["lookup"]}, {"lookup": "allow"}),
    ({"allow": "deny"}, {"allow": "deny"}),  # a rule for a tool of that name
])
def test_each_form_is_read(rules, expected):
    read = read_permission_rules(rules)
    assert read == expected and list(read) == list(expected)


@pytest.mark.parametrize("rules, answers", [
    ({"allow": ["read:*", "bash:ls *"], "deny": ["*"]}, {"read:a": "allow", "bash:ls x": "allow", "bash:rm x": "deny"}),
    ({"allow": ["bash:*"], "deny": ["bash:rm *"], "ask": ["bash:git push *"]},
     {"bash:ls x": "allow", "bash:rm x": "deny", "bash:git push x": "ask"}),
    ({"allow": ["bash:ls *"], "deny": ["bash:*", "bash:*secret*"]}, {"bash:ls x": "allow", "bash:ls secret": "deny"}),
    ({"allow": ["bash:ls"], "deny": ["bash:ls"]}, {"bash:ls": "deny"}),
    ({"bash:*": "allow", "deny": ["bash:rm *"]}, {"bash:ls x": "allow", "bash:rm x": "deny"}),
])
def test_the_order_of_the_lists_does_not_count(rules, answers):
    for form in (rules, dict(reversed(rules.items()))):
        manager = PermissionManager()
        manager.load_rules_from_config(form)
        assert {target: manager.check(target).action.value for target in answers} == answers


def test_a_list_in_an_agents_file_applies():
    agent = Agent(name="a", instructions="x")
    attach_file_permissions(agent, {}, {"permissions": {"deny": ["bash:rm *"]}})
    assert agent._permission_manager.check("bash:rm x").action == PermissionAction.DENY
