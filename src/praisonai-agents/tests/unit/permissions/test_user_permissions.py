"""Rules a host sets for the whole process, and rules a YAML file declares."""

import os

import pytest

from praisonaiagents import Agent
from praisonaiagents.approval.protocols import ApprovalConfig
from praisonaiagents.permissions import PermissionAction, PermissionManager, PermissionRule
from praisonaiagents.permissions.manager import (
    attach_file_permissions, get_user_permissions, set_user_permissions,
)
from praisonaiagents.permissions.user_rules import let_user_rules_approve

DENY_TXT = {"read:*.txt": "deny"}


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("PRAISONAI_AUTO_APPROVE", raising=False)
    monkeypatch.delenv("PRAISONAI_TOOL_SAFETY", raising=False)
    monkeypatch.setattr("praisonaiagents.permissions.manager.DEFAULT_PERMISSIONS_DIR", str(tmp_path / "perms"))
    monkeypatch.setattr("praisonaiagents.permissions.user_rules._approve", True)
    monkeypatch.chdir(tmp_path)
    previous = set_user_permissions(None)
    yield
    set_user_permissions(previous)


def _denied(agent, path="notes.txt"):
    return agent._check_permission_manager_deny("read_file", {"filepath": path}) is not None


def _manager(tmp_path, rules=None):
    manager = PermissionManager(storage_dir=str(tmp_path / "store"))
    manager.load_rules_from_config(rules or {})
    return manager


@pytest.mark.parametrize("approval", [None, True, {"permissions": {"read:*": "allow"}}])
def test_user_rules_hold_for_any_approval_value(approval):
    set_user_permissions(DENY_TXT)
    agent = Agent(instructions="x", approval=approval)
    assert _denied(agent) and not _denied(agent, "notes.md")


def test_no_user_rules_attach_no_manager():
    assert Agent(instructions="x")._permission_manager is None


def test_set_returns_previous_rules():
    set_user_permissions(DENY_TXT)
    assert set_user_permissions(None) == DENY_TXT
    assert get_user_permissions() == {}


@pytest.mark.parametrize("user, own, expected", [
    ("deny", "allow", "deny"), ("allow", "deny", "deny"), ("ask", "allow", "ask"),
    ("allow", "ask", "ask"), ("allow", "allow", "allow"),
])
def test_stricter_of_user_and_declared_rule_applies(tmp_path, user, own, expected):
    set_user_permissions({"bash:git *": user})
    assert _manager(tmp_path, {"bash:*": own}).check("bash:git status").action.value == expected


def test_saved_allow_answers_a_user_ask_but_not_a_user_deny(tmp_path):
    set_user_permissions({"web:*": "ask", "mail:*": "deny"})
    manager = _manager(tmp_path)
    for pattern in ("web:*", "mail:*"):
        manager.add_rule(PermissionRule(pattern=pattern, action=PermissionAction.ALLOW))
    assert manager.check("web:x").action == PermissionAction.ALLOW
    assert manager.check("mail:x").action == PermissionAction.DENY


def test_user_rules_are_not_listed_or_saved_as_own_rules(tmp_path):
    set_user_permissions(DENY_TXT)
    manager = _manager(tmp_path)
    manager.save_rules()
    set_user_permissions(None)
    assert manager.get_rules() == [] and _manager(tmp_path).get_rules() == []


def test_file_rules_keep_default_denials_and_yield_to_same_user_pattern():
    default = Agent(instructions="x")
    agent = Agent(instructions="x")
    attach_file_permissions(agent, {"approval": {"permissions": DENY_TXT}}, {"permissions": {"read:*.md": "deny"}})
    assert _denied(agent) and _denied(agent, "a.md")
    assert agent._perm_deny == default._perm_deny

    set_user_permissions({"read:*.txt": "allow"})
    agent = Agent(instructions="x")
    attach_file_permissions(agent, {}, {"permissions": DENY_TXT})
    assert not _denied(agent)


def _built_with(rules, user):
    """An agent whose constructor and file both hold *rules*, as the CLI builds it."""
    set_user_permissions(user)
    agent = Agent(name="a", instructions="x", approval={"permissions": rules})
    attach_file_permissions(agent, {"permissions": rules}, {})
    return agent


def test_a_user_rule_replaces_the_same_pattern_of_the_constructor():
    agent = _built_with({"read:*.txt": "deny", "read:*.md": "deny"}, {"read:*.txt": "allow", "read:*": "allow"})
    for checked in (agent, agent.clone_for_channel()):
        assert not _denied(checked)
        assert _denied(checked, "a.md")  # another pattern: the stricter rule applies


@pytest.mark.parametrize("rule", ["nope", {"action": "allow", "enabled": False}, {"action": "allow", "agent_name": "b"}])
def test_a_user_rule_that_is_not_in_force_replaces_nothing(rule):
    assert _denied(_built_with(DENY_TXT, {"read:*.txt": rule}))


def test_a_saved_rule_stays_next_to_the_same_user_pattern():
    PermissionManager().add_rule(PermissionRule(pattern="web:*", action=PermissionAction.ALLOW))
    set_user_permissions({"web:*": "ask"})
    agent = Agent(instructions="x")
    attach_file_permissions(agent, {"permissions": {"web:*": "deny"}}, {})
    assert agent._permission_manager.check("web:x").action == PermissionAction.ALLOW


def test_rules_hold_when_the_permissions_folder_is_a_file(tmp_path):
    (tmp_path / "perms").write_text("")
    set_user_permissions(DENY_TXT)
    agent = Agent(instructions="x")
    # What the user saved there is unknown, so nothing else is permitted either.
    assert _denied(agent) and _denied(agent, "a.md")


def test_rules_hold_when_the_permissions_folder_cannot_be_created(monkeypatch, tmp_path):
    def _refuse(path, *args, **kwargs):
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr("praisonaiagents.permissions.manager.os.makedirs", _refuse)
    set_user_permissions(DENY_TXT)
    manager = PermissionManager()
    assert not (tmp_path / "perms").exists()
    assert manager.check("read:a.txt").action == PermissionAction.DENY
    manager.approve("web:x", True, scope="session")  # kept for this process
    assert manager.check("web:x").action == PermissionAction.ALLOW


def test_rules_hold_when_saved_approvals_cannot_be_read(tmp_path):
    (tmp_path / "perms").mkdir()
    (tmp_path / "perms" / "approvals.json").write_text("[1]")
    set_user_permissions(DENY_TXT)
    agent = Agent(instructions="x")
    assert _denied(agent) and not _denied(agent, "a.md")


def test_file_rules_must_be_a_mapping():
    with pytest.raises(ValueError, match="must map patterns"):
        attach_file_permissions(Agent(instructions="x"), {}, {"permissions": ["read:*"]})


@pytest.mark.parametrize("section", ["agents", "roles"])
@pytest.mark.parametrize("level", ["file", "agent"])
def test_workflow_yaml_permissions_reach_the_agents(section, level):
    import yaml

    from praisonaiagents.workflows import YAMLWorkflowParser

    agent = {"role": "R", "goal": "g", "backstory": "b"}
    data = {"name": "w", section: {"a": agent}, "steps": [{"agent": "a", "action": "go"}]}
    if level == "file":
        data["permissions"] = DENY_TXT
    else:
        agent["approval"] = {"permissions": DENY_TXT}
    parser = YAMLWorkflowParser()
    parser.parse_string(yaml.safe_dump(data))
    assert _denied(parser._agents["a"])


@pytest.mark.parametrize("nested", [False, True])
def test_workflow_yaml_permissions_reach_action_only_steps(nested, monkeypatch):
    import yaml

    from praisonaiagents.workflows import YAMLWorkflowParser

    ran = []
    monkeypatch.setattr(Agent, "chat", lambda self, *a, **k: ran.append(self) or "DONE")
    step = {"name": "s", "action": "go"}
    data = {"name": "w", "steps": [{"if": {"condition": "1 > 0", "then": [step]}} if nested else step], "permissions": DENY_TXT}
    YAMLWorkflowParser().parse_string(yaml.safe_dump(data)).start("hi")
    assert ran and all(_denied(agent) for agent in ran)


def test_search_leaves_out_files_a_user_rule_refuses(tmp_path):
    set_user_permissions({"read:*.log": "ask", "read:*.txt": "deny"})
    allowed = _manager(tmp_path, {"read:src*": "ask"}).read_filter(["src"])
    # The ``src`` ask rule was answered with the call; the user's own rules were not.
    assert [f for f in ("src/a.py", "src/a.log", "src/a.txt") if allowed(f)] == ["src/a.py"]


def test_search_keeps_files_of_an_answered_user_ask(tmp_path):
    set_user_permissions({"read:src*": "ask"})
    assert _manager(tmp_path).read_filter(["src"])("src/a.py")


@pytest.fixture
def pipe(monkeypatch):
    """Point stdin at an open pipe; yields a writer."""
    import os
    import sys

    read_fd, write_fd = os.pipe()
    with os.fdopen(read_fd) as stdin:
        monkeypatch.setattr(sys, "stdin", stdin)
        yield lambda text: os.write(write_fd, text.encode())
        os.close(write_fd)


def _lookup(agent, is_async=False):
    import asyncio

    if is_async:
        return str(asyncio.run(agent.execute_tool_async("lookup", {"q": "a"})))
    return str(agent.execute_tool("lookup", {"q": "a"}))


def _lookup_agent(source):
    def lookup(q: str) -> str:
        """Look up."""
        return "VALUE"

    rules = {"lookup": "ask"}
    # A user rule about something else is in force in every case.
    set_user_permissions({"read:*.txt": "deny", **(rules if source == "user" else {})})
    agent = Agent(instructions="x", tools=[lookup], approval={"permissions": rules} if source == "python" else None)
    if source == "file":
        attach_file_permissions(agent, {}, {"permissions": rules})
    return agent


@pytest.mark.parametrize("source", ["user", "file", "python"])
@pytest.mark.parametrize("is_async", [False, True])
def test_a_piped_answer_is_read_for_every_ask_rule(source, is_async, pipe):
    pipe("o\n")
    assert _lookup(_lookup_agent(source), is_async) == "VALUE"


@pytest.mark.skipif(os.name == "nt", reason="a pipe cannot be polled on Windows")
@pytest.mark.parametrize("source", ["user", "file"])
@pytest.mark.parametrize("is_async", [False, True])
def test_a_silent_pipe_is_not_waited_on_for_user_and_file_rules(source, is_async, pipe):
    import time

    started = time.monotonic()
    assert "no terminal" in _lookup(_lookup_agent(source), is_async)
    assert time.monotonic() - started < 10


def test_a_rule_set_in_python_waits_for_a_late_answer(pipe):
    import threading

    timer = threading.Timer(2, pipe, ["o\n"])  # later than a user or file rule waits
    timer.start()
    assert _lookup(_lookup_agent("python")) == "VALUE"


def test_a_configured_backend_answers_ask_rules_of_the_user(pipe):
    from praisonaiagents.approval import get_approval_registry
    from praisonaiagents.approval.backends import AutoApproveBackend

    get_approval_registry().set_backend(AutoApproveBackend())
    try:
        assert _lookup(_lookup_agent("user")) == "VALUE"
    finally:
        get_approval_registry().remove_backend()


@pytest.mark.parametrize("rule, asks", [("read:*.txt", True), ("bash:x", False)])
def test_secret_files_ask_when_the_user_has_a_rule_about_reads(rule, asks):
    set_user_permissions({rule: "deny"})
    agent = Agent(instructions="x")
    assert (agent._permission_manager_restriction("read_file", {"filepath": ".env"}) == PermissionAction.ASK) is asks


def test_channel_clone_keeps_file_rules():
    agent = Agent(instructions="x")
    attach_file_permissions(agent, {}, {"permissions": DENY_TXT})
    clone = agent.clone_for_channel()
    assert _denied(clone) and _denied(clone.clone_for_channel())
    assert clone._permission_manager is not agent._permission_manager


def test_a_user_deny_holds_over_a_saved_approval(tmp_path):
    set_user_permissions({"bash:rm *": "deny", "read:*.txt": "deny", "web:*": "ask"})
    manager = _manager(tmp_path)
    for target in ("bash:rm x", "read:a.txt", "web:x"):
        manager.approve(target, True, scope="always")
    assert manager.check("bash:rm x").action == PermissionAction.DENY
    assert manager.resolve_read_action(["a.txt"]) == PermissionAction.DENY
    assert manager.check("web:x").action == PermissionAction.ALLOW


@pytest.mark.parametrize("one_time", [False, True])
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("mode", ["bypass", "accept_edits", "plan", "dont_ask", "default"])
def test_a_user_deny_holds_in_every_permission_mode(mode, is_async, one_time):
    def lookup(q: str) -> str:
        """Look up."""
        return "VALUE"

    set_user_permissions({"lookup": "deny"})
    agent = Agent(instructions="x", tools=[lookup], approval={"permission_mode": mode})
    if one_time:
        agent._permission_manager.approve("lookup", True, scope="once")
    assert "blocked by permission policy" in _lookup(agent, is_async)


def test_bypass_mode_skips_all_other_rules(tmp_path):
    set_user_permissions({"read:*.txt": "deny", "read:*.md": "ask"})
    agent = Agent(instructions="x", approval={"permission_mode": "bypass"})
    attach_file_permissions(agent, {}, {"permissions": {"read:*.log": "deny"}})
    assert _denied(agent)
    assert not any(_denied(agent, path) for path in ("a.log", "a.md", ".env"))
    allowed = agent._read_filter_for("read_file", {"filepath": "."})
    assert [f for f in ("a.txt", "a.log", "a.md", ".env") if allowed(f)] == ["a.log", "a.md", ".env"]


@pytest.mark.parametrize("file_action", ["allow", "ask", "deny"])
@pytest.mark.parametrize("broad", ["bash:*", "*"])
@pytest.mark.parametrize("narrow, action", [("allow", "ask"), ("allow", "deny"), ("ask", "deny")])
def test_a_file_rule_for_a_pattern_of_the_user_keeps_the_order_of_theirs(narrow, action, broad, file_action):
    set_user_permissions({"bash:ls*": narrow, broad: action})
    agent = Agent(name="a", instructions="x")
    attach_file_permissions(agent, {}, {"permissions": {"bash:ls -a*": "deny", broad: file_action}})
    check = agent._permission_manager.check
    assert [check(f"bash:{c}").action.value for c in ("ls x", "echo x", "ls -a")] == [narrow, action, "deny"]


@pytest.mark.parametrize("in_workspace", [False, True])
@pytest.mark.parametrize("rule, action, command, expected", [
    ("bash:rm *", "deny", "ls && rm x", "deny"),
    ("bash:ls *", "allow", "ls a && rm x", "ask"),
    ("bash:cat ~/notes/*", "deny", "cat $HOME/notes/a", "deny"),
    ("bash:cat /srv/a/*", "deny", "cat /srv/b/../a/x", "deny"),
    ("write:/srv/a/*", "deny", "echo x > /srv/b/../a/x", "deny"),
])
def test_user_rules_judge_the_parts_and_paths_of_a_command(
    tmp_path, in_workspace, rule, action, command, expected
):
    set_user_permissions({rule: action})
    manager = PermissionManager(
        storage_dir=str(tmp_path / "store"), workspace_root=str(tmp_path) if in_workspace else None)
    assert manager.check(f"bash:{command}").action.value == expected
    if expected == "deny":  # a saved approval does not lift it
        manager.approve(f"bash:{command}", True, scope="session")
        manager.approve("bash:cat /srv/a/x", True, scope="session")
        assert manager.check(f"bash:{command}").action.value == expected


@pytest.mark.parametrize("user, own, expected", [
    ("deny", "allow", "deny"), ("allow", "deny", "deny"), ("ask", "allow", "ask"),
])
def test_stricter_rule_applies_to_resolved_paths(tmp_path, user, own, expected):
    set_user_permissions({"bash:cat /srv/a/*": user})
    manager = _manager(tmp_path, {"bash:cat /srv/a/*": own, "bash:cat *": "ask"})
    assert manager.check("bash:cat /srv/b/../a/x").action.value == expected


@pytest.mark.parametrize("is_async", [False, True])
def test_an_ask_rule_of_another_manager_type_is_asked(is_async, monkeypatch):
    class Names:
        """Knows tool names only: no lock and none of the newer methods."""

        def is_denied(self, name, agent=None):
            return False

        def resolve_tool_action(self, name, agent=None):
            return PermissionAction.ASK if name == "lookup" else None

    agent = _lookup_agent("user")
    agent._permission_manager = Names()
    with open(os.devnull) as stdin:  # the prompt gets no answer
        monkeypatch.setattr("sys.stdin", stdin)
        assert "User denied" in _lookup(agent, is_async)


def test_rules_given_as_a_callable_load_with_the_first_agent():
    calls = []
    set_user_permissions(lambda: calls.append(1) or {"read:*.txt": "deny"})
    assert not calls
    agents = [Agent(name=name, instructions="x") for name in "ab"]
    assert calls == [1]
    assert all(agent._check_permission_manager_deny("read_file", {"filepath": "a.txt"}) for agent in agents)


def test_an_invalid_rule_is_reported_once(monkeypatch, caplog):
    monkeypatch.setattr("praisonaiagents.permissions.manager._reported", set())
    set_user_permissions({"bash:*": "nope", "web:*": 5})
    for name in "ab":
        Agent(name=name, instructions="x")
    assert caplog.text.count("Skipping invalid permission rule") == 1
    assert caplog.text.count("Invalid permission config") == 1


READ = ("read_file", {"filepath": "notes.txt"})
WRITE = ("write_file", {"filepath": "out.txt", "content": "x"})
STATUS = ("execute_command", {"command": "git status"})
STATUS_RM = ("execute_command", {"command": "git status && rm x"})


@pytest.mark.parametrize("source", ["user", "agent"])
@pytest.mark.parametrize("rules, call, expected", [
    ({"read:*": "allow", "*": "deny"}, READ, None),
    ({"read:*": "allow", "*": "deny"}, WRITE, "deny"),
    ({"read:*": "allow", "*": "deny"}, STATUS, "deny"),
    ({"read:*": "ask", "*": "deny"}, READ, "ask"),
    ({"read:*.md": "allow", "*": "deny"}, READ, "deny"),
    ({"read:*.md": "allow", "*": "ask"}, READ, "ask"),
    ({"read:*.txt": "allow", "*": "ask"}, READ, None),
    ({"read_file": "allow", "*": "deny"}, READ, None),
    ({"tool:read_file": "allow", "*": "deny"}, READ, None),
    ({"read:*.txt": "allow", "read_file": "deny"}, READ, "deny"),
    ({"read:*.txt": "allow", "*file": "deny"}, READ, "deny"),
    ({"*": "deny", "read:*": "allow"}, READ, "deny"),
    ({"bash:git *": "allow", "*": "deny"}, STATUS, None),
    ({"bash:git *": "allow", "*": "deny"}, STATUS_RM, "deny"),
    ({"bash:git *": "allow", "*": "ask"}, STATUS, None),
    ({"bash:git *": "allow", "*": "ask"}, STATUS_RM, "ask"),
    ({"execute_command": "allow", "*": "deny"}, STATUS_RM, None),
    ({"write:src/*": "allow", "*": "deny"}, WRITE, "deny"),
    ({"write:out*": "allow", "*": "deny"}, WRITE, None),
])
def test_an_earlier_rule_comes_before_a_catch_all(source, rules, call, expected):
    set_user_permissions(rules if source == "user" else {})
    agent = Agent(name="a", instructions="i", approval=ApprovalConfig(permissions=rules if source == "agent" else {}))
    denied = agent._check_permission_manager_deny(*call)
    action = agent._permission_manager_restriction(*call)
    assert ("deny" if denied else action and action.value) == expected
    if expected != "deny":  # else the model would not see the tool
        assert agent._tool_name_allowed(call[0])


@pytest.mark.parametrize("rules, implied, runs", [
    ({"read:*": "allow"}, True, False),
    ({"*": "ask"}, True, True),
    ({"read:*": "allow"}, False, True),
])
def test_auto_approve_lifts_a_default_denial_only_for_a_rule_about_the_tool(rules, implied, runs, monkeypatch):
    from praisonaiagents.approval.protocols import ApprovalDecision

    class Refuses:
        implied_by_rules = implied

        def request_approval_sync(self, request, timeout=None):
            return ApprovalDecision(approved=False, reason="nobody to ask")

    monkeypatch.setenv("PRAISONAI_AUTO_APPROVE", "true")
    agent = Agent(name="a", instructions="i", approval=ApprovalConfig(backend=Refuses(), permissions=rules))
    assert agent._resolve_approval_decision(*STATUS).approved is runs



def _outcome(agent, call):
    denied = agent._check_permission_manager_deny(*call)
    action = agent._permission_manager_restriction(*call)
    return "deny" if denied else action and action.value


def _agent(source, rules):
    set_user_permissions(rules if source == "user" else {})
    return Agent(name="a", instructions="i", approval=ApprovalConfig(permissions=rules if source == "agent" else {}))


DELETE_REPO = ("github_delete_repo", {"repo": "r"})
COPY = ("copy_file", {"src": "notes.txt", "dst": "b.txt"})
MOVE = ("move_file", {"src": "notes.txt", "dst": "b.txt"})


@pytest.mark.parametrize("source", ["user", "agent"])
@pytest.mark.parametrize("rules, call, expected", [
    ({"github_*": "allow", "*delete*": "deny"}, DELETE_REPO, "deny"),
    ({"github_*": "allow", "*_repo": "deny"}, DELETE_REPO, "deny"),
    ({"github_*": "allow", "*delete*": "ask"}, DELETE_REPO, "ask"),
    ({"github_*": "allow", "*": "deny"}, DELETE_REPO, None),
    ({"read_*": "allow", "*_file": "deny"}, READ, "deny"),
    ({"tool:*": "allow", "*_file": "deny"}, READ, "deny"),
    ({"read_file": "allow", "*_file": "deny"}, READ, None),
    ({"*_file": "allow", "*": "deny"}, READ, None),
])
def test_only_a_broader_rule_yields_to_an_earlier_one(source, rules, call, expected):
    agent = _agent(source, rules)
    assert _outcome(agent, call) == expected
    assert agent._tool_name_allowed(call[0]) is (expected != "deny")


@pytest.mark.parametrize("source", ["user", "agent"])
@pytest.mark.parametrize("rules, call, expected", [
    ({"bash:git *": "ask"}, STATUS, "ask"),
    ({"bash:rm *": "ask"}, STATUS, None),
    ({"bash:rm *": "ask"}, STATUS_RM, "ask"),
    ({"bash:echo *": "ask"}, ("execute_command", {"command": "echo $HOME"}), "ask"),
    ({"execute_command": "allow", "bash:git *": "ask"}, STATUS, "ask"),
    ({"write:out*": "ask"}, WRITE, "ask"),
    ({"bash:git *": "deny"}, STATUS, "deny"),
    ({"copy:*": "allow", "read:*": "allow", "*": "deny"}, COPY, None),
    ({"move:*": "allow", "read:*": "allow", "*": "ask"}, MOVE, None),
    ({"move:*": "ask", "read:*": "allow"}, MOVE, "ask"),
    ({"read:*": "allow", "*": "deny"}, COPY, "deny"),
])
def test_rules_on_the_arguments_decide_without_a_catch_all(source, rules, call, expected):
    assert _outcome(_agent(source, rules), call) == expected


@pytest.mark.parametrize("command, runs", [("git status", True), ("ls", False)])
def test_auto_approve_settles_an_ask_rule_on_the_arguments(command, runs, monkeypatch):
    from praisonaiagents.approval.protocols import ApprovalDecision

    class Refuses:
        implied_by_rules = True

        def request_approval_sync(self, request, timeout=None):
            return ApprovalDecision(approved=False, reason="nobody to ask")

    monkeypatch.setenv("PRAISONAI_AUTO_APPROVE", "true")
    agent = Agent(name="a", instructions="i", approval=ApprovalConfig(
        backend=Refuses(), permissions={"bash:git *": "ask"}))
    assert agent._resolve_approval_decision("execute_command", {"command": command}).approved is runs


def test_looking_at_the_arguments_keeps_saved_answers(tmp_path):
    ask = _manager(tmp_path, {"bash:git *": "ask"})
    ask.approve("bash:git status", True, scope="once")
    target = {"call_target": "bash:git status"}
    assert ask.resolve_tool_action("execute_command", **target) is None
    assert len(ask._approvals) == 1  # ``is_call_denied`` uses it up
    ask.approve("bash:git status", True, scope="session")
    assert not ask.is_call_denied(["execute_command", "bash:git status"])
    assert ask.resolve_tool_action("execute_command", **target) is None

    # An approval of the tool answers a rule that names the tool, on its arguments too.
    named = PermissionManager(storage_dir=str(tmp_path / "named"))
    named.load_rules_from_config({"execute_*": "ask", "*": "ask"})
    for name in ("execute_command", "tool:execute_command"):
        named.approve(name, True, scope="session")
    assert named.resolve_tool_action("execute_command", **target) == PermissionAction.ALLOW


@pytest.mark.parametrize("source", ["user", "agent"])
def test_an_ask_rule_counts_for_other_spellings_of_a_path(source, tmp_path):
    rules = {"bash:cat a.txt": "ask", "bash:cat ~/b": "ask", "bash:*": "allow"}
    set_user_permissions(rules if source == "user" else {})
    manager = _manager(tmp_path, rules if source == "agent" else {})
    commands = ["cat a.txt", "cat ./a.txt", "ls && cat ./a.txt", "cat " + os.path.expanduser("~/b"), "cat c.txt", "cat ./c.txt"]
    assert [manager.check("bash:" + c).action.value for c in commands] == ["ask"] * 4 + ["allow"] * 2
    assert not manager.is_call_denied(["execute_command", "bash:cat ./a.txt"])
    # A deny elsewhere in the command, and a saved approval, still come first.
    manager.approve("bash:rm *", False, scope="session")
    assert manager.check("bash:cat ./a.txt && rm x").action == PermissionAction.DENY
    manager.approve("bash:cat ./a.txt", True, scope="session")
    assert manager.check("bash:cat ./a.txt").action == PermissionAction.ALLOW


@pytest.mark.parametrize("pattern", [123, True, None])
def test_a_pattern_of_a_file_must_be_text(pattern):
    with pytest.raises(ValueError, match="must be text, got .*quotes"):
        attach_file_permissions(Agent(name="a", instructions="i"), {}, {"permissions": {pattern: "deny"}})


@pytest.mark.parametrize("rule", ["DENY", {"action": "Deny"}])
def test_the_case_of_an_action_does_not_matter(rule):
    agent = Agent(name="a", instructions="i")
    attach_file_permissions(agent, {}, {"permissions": {"read:*.txt": rule}})
    assert _denied(agent)


@pytest.mark.parametrize("source", ["user", "agent"])
def test_many_rules_are_matched_once_per_name(source, monkeypatch):
    """Looking for catch-all rules does not match every rule again."""
    agent = _agent(source, {f"bash:tool{i} *": "deny" for i in range(200)})
    matched = []
    matches = PermissionRule.matches
    monkeypatch.setattr(PermissionRule, "matches", lambda self, target: matched.append(target) or matches(self, target))
    assert not agent._permission_manager.is_call_denied(["my_tool"])
    assert len(matched) == 400  # ``my_tool`` and ``tool:my_tool``


@pytest.fixture
def no_answer(monkeypatch):
    with open(os.devnull) as stdin:
        monkeypatch.setattr("sys.stdin", stdin)
        yield


def _decide(agent, call, is_async):
    import asyncio

    decision = agent._resolve_approval_decision(*call, is_async=is_async)
    return (asyncio.run(decision) if is_async else decision).approved


SPLIT = ("write_file", {"filepath": "out.txt", "filepath=": "src/a", "content": "x"})
EXPANDS = ("execute_command", {"command": "git ${X}status"})
NESTED = ("execute_command", {"command": "git $(rm x)"})
REDIRECT = ("execute_command", {"command": "git status > /etc/x"})


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("rules, own, call, expected", [
    ({"write:*": "allow"}, {}, WRITE, True),
    ({"write_file": "allow"}, {}, WRITE, True),
    ({"tool:write_file": "allow"}, {}, WRITE, True),
    ({"*": "allow"}, {}, WRITE, True),
    ({"write:out*": "allow", "*": "ask"}, {}, WRITE, True),
    ({"write_file": "allow", "*": "ask"}, {}, WRITE, True),
    ({"write:src/*": "allow"}, {}, WRITE, False),
    ({"write:out*": "allow"}, {}, SPLIT, False),
    ({"write_file": "allow", "write:out*": "ask"}, {}, WRITE, False),
    ({"bash:*": "allow"}, {}, WRITE, False),
    ({"bash:git *": "allow"}, {}, STATUS, True),
    ({"bash:git *": "allow"}, {}, STATUS_RM, False),
    ({"bash:git *": "allow"}, {}, NESTED, False),
    ({"bash:git *": "allow"}, {}, REDIRECT, False),
    ({"bash:*": "allow"}, {}, EXPANDS, False),
    ({"execute_command": "allow"}, {}, STATUS_RM, True),
    ({"execute_command": "allow", "bash:rm *": "ask", "*": "ask"}, {}, STATUS_RM, False),
    ({"write:*": "allow"}, {"write:out*": "ask"}, WRITE, False),
    ({"write_file": "allow"}, {"write:out*": "ask"}, WRITE, False),
    ({"write:*": "allow"}, {"write_file": "ask"}, WRITE, False),
    ({"execute_command": "allow"}, {"bash:rm *": "ask"}, STATUS_RM, False),
    ({"read:x": "deny"}, {"write:*": "allow"}, WRITE, False),  # only the user's rules answer
    ({}, {"write:*": "allow"}, WRITE, False),
    ({"write:*": {"action": "allow", "agent_name": "a"}}, {}, WRITE, True),
    ({"write:*": {"action": "allow", "agent_name": "b"}}, {}, WRITE, False),
])
def test_a_user_allow_answers_the_default_approval(rules, own, call, expected, is_async, no_answer):
    set_user_permissions(rules)
    agent = Agent(name="a", instructions="i", approval={"permissions": own} if own else None)
    agent._approval_backend = None
    assert _decide(agent, call, is_async) is expected


@pytest.mark.parametrize("rules, command, expected", [
    ({"execute_command": "allow"}, "ls && rm x", "allow"),
    ({"execute_command": "allow", "*": "deny"}, "ls && rm x", "allow"),
    ({"tool:execute_command": "allow", "*": "ask"}, "ls; rm x > out", "allow"),
    ({"execute_command": "allow", "bash:rm *": "ask", "*": "ask"}, "ls && rm x", "ask"),
    ({"bash:rm *": "deny", "execute_command": "allow"}, "ls && rm x", "deny"),
    ({"execute_command": "allow", "write:out": "deny"}, "ls > out", "deny"),
    ({"execute_command": "ask", "bash:ls *": "allow", "*": "allow"}, "ls -l && rm x", "ask"),
    ({"execute_command": "deny", "*": "ask"}, "ls", "deny"),
    ({"execute_command": "deny"}, "ls && rm x", "deny"),
    ({}, "ls && rm x", "ask"),
])
@pytest.mark.parametrize("from_user", [True, False])
def test_the_rule_on_a_name_covers_the_parts_no_other_rule_matches(tmp_path, rules, command, expected, from_user):
    set_user_permissions(rules if from_user else None)
    manager = PermissionManager(storage_dir=str(tmp_path))
    if not from_user:
        manager.load_rules_from_config(rules)
    before = list(manager._user_rules)
    assert manager.check_call("execute_command", f"bash:{command}").action.value == expected
    assert manager._user_rules == before


@pytest.mark.parametrize("rules, expected", [
    ({"send:a": "deny", "send": "allow", "*": "ask"}, "ask"),
    ({"send:a": "ask", "send": "allow", "*": "ask"}, "ask"),
    ({"send:a": "deny", "send": "allow", "*": "deny"}, "ask"),
    ({"send:a": "deny", "send": "allow"}, "allow"),
    ({"send:a": "allow", "send": "allow", "*": "ask"}, "allow"),
    ({"sender:a": "deny", "send": "allow", "*": "ask"}, "allow"),
])
def test_a_rule_on_the_first_argument_brings_the_call_to_the_backend(tmp_path, rules, expected):
    manager = PermissionManager(storage_dir=str(tmp_path))
    manager.load_rules_from_config(rules)
    assert manager.resolve_tool_action("send", call_target="tool:send:0").value == expected


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("approval, rules, call, runs", [
    (None, {"bash:git *": "allow"}, STATUS, True),
    (None, {"bash:git *": "allow"}, STATUS_RM, False),
    (None, {"write:*": "allow"}, STATUS, False),
    (None, {}, STATUS, False),
    ("safe", {"bash:git *": "allow"}, STATUS, False),  # chosen in code
])
def test_a_user_allow_lifts_a_default_denial_for_that_call(approval, rules, call, runs, is_async, no_answer, monkeypatch):
    import asyncio

    monkeypatch.setenv("PRAISONAI_AUTO_APPROVE", "true")  # does not lift a denial
    set_user_permissions(rules)
    agent = Agent(name="a", instructions="i", approval=approval)
    result = (asyncio.run(agent._check_tool_approval_async(*call)) if is_async
              else agent._check_tool_approval_sync(*call))
    assert isinstance(result, tuple) is runs  # else an error


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("terminal", [False, True])
@pytest.mark.parametrize("set_for", [None, "a"])
@pytest.mark.parametrize("default_prompt", [False, True])
def test_a_configured_backend_decides_about_allowed_calls(
        default_prompt, set_for, terminal, is_async, no_answer, monkeypatch):
    from praisonaiagents.approval import ApprovalDecision, get_approval_registry

    asked = []

    class Host:
        attached_by_default = default_prompt  # a rule answers a host's default prompt

        async def request_approval(self, request):
            asked.append(request.tool_name)
            return ApprovalDecision(approved=False)

    registry = get_approval_registry()
    monkeypatch.setattr(registry, "_global_backend", None)
    monkeypatch.setattr(registry, "_agent_backends", {})
    registry.set_backend(Host(), agent_name=set_for)
    monkeypatch.setattr(Agent, "_is_interactive_session", staticmethod(lambda: terminal))
    set_user_permissions({"write:*": "allow"})
    agent = Agent(name="a", instructions="i")
    assert (agent._approval_backend is not None) is terminal
    assert _decide(agent, WRITE, is_async) is default_prompt
    assert asked == ([] if default_prompt else ["write_file"])


@pytest.mark.parametrize("default_prompt", [False, True])
def test_a_callback_can_be_marked_as_the_default_prompt(default_prompt, no_answer, monkeypatch):
    from praisonaiagents.approval import ApprovalDecision, get_approval_registry, set_approval_callback

    def callback(name, arguments, risk_level):
        return ApprovalDecision(approved=False)

    if default_prompt:
        callback.attached_by_default = True
    monkeypatch.setattr(get_approval_registry(), "_global_backend", None)
    set_approval_callback(callback)
    set_user_permissions({"write:*": "allow"})
    try:
        assert _decide(Agent(name="a", instructions="i"), WRITE, False) is default_prompt
    finally:
        set_approval_callback(None)


def test_a_name_rule_leaves_paths_outside_the_workspace_and_secrets_open(tmp_path, no_answer):
    from praisonaiagents.approval import add_approval_requirement, remove_approval_requirement

    set_user_permissions({"write_file": "allow", "read_file": "allow"})
    agent = Agent(name="a", instructions="i")
    agent._approval_backend = None
    agent._permission_manager.workspace_root = str(tmp_path)
    assert _decide(agent, WRITE, False)
    assert not _decide(agent, ("write_file", {"filepath": "/elsewhere/x", "content": "x"}), False)
    add_approval_requirement("read_file", "high")
    try:
        assert _decide(agent, READ, False)
        assert not _decide(agent, ("read_file", {"filepath": ".env"}), False)
    finally:
        remove_approval_requirement("read_file")


def test_a_user_allow_keeps_one_time_approvals(no_answer):
    set_user_permissions({"write:*": "allow"})
    agent = Agent(name="a", instructions="i")
    manager = agent._permission_manager
    manager.approve("write:out.txt", True, scope="once")
    before = list(manager._approvals), list(manager._user_rules)
    assert agent._user_rules_allow(*WRITE)
    assert before == (manager._approvals, manager._user_rules)


def test_a_user_allow_covers_a_tool_that_asks_itself(no_answer):
    import asyncio

    from praisonaiagents.approval import remove_approval_requirement, require_approval

    @require_approval(risk_level="high")
    def deploy(name: str) -> str:
        """Deploy."""
        return f"RAN {name}"

    try:
        set_user_permissions({"deploy": "allow"})
        agent = Agent(name="a", instructions="i", tools=[deploy])
        agent._approval_backend = None

        async def together():
            return await asyncio.gather(
                *(agent.execute_tool_async("deploy", {"name": str(i)}) for i in range(3)))

        assert agent.execute_tool("deploy", {"name": "x"}) == "RAN x"
        assert all(str(r).startswith("RAN") for r in asyncio.run(together()))
    finally:
        remove_approval_requirement("deploy")


@pytest.mark.skipif(os.name == "nt", reason="a pipe cannot be polled on Windows")
@pytest.mark.parametrize("is_async", [False, True])
def test_the_default_approval_does_not_wait_on_a_silent_pipe_next_to_user_rules(is_async, pipe):
    import time

    set_user_permissions({"read:*.txt": "deny"})
    agent = Agent(name="a", instructions="i")
    agent._approval_backend = None
    started = time.monotonic()
    assert not _decide(agent, WRITE, is_async)
    assert time.monotonic() - started < 10


def _with_rules(source, rules):
    set_user_permissions(rules if source == "user" else {})
    agent = Agent(name="a", instructions="i", approval={"permissions": rules} if source == "python" else None)
    if source == "file":
        attach_file_permissions(agent, {}, {"permissions": rules})
    agent._approval_backend = None
    return agent


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("source, waits", [("user", False), ("file", False), ("python", True)])
@pytest.mark.parametrize("rules, call", [
    ({"write:*": "ask"}, WRITE),
    ({"write_file": "allow", "write:out*": "ask"}, WRITE),
    ({"bash:rm *": "ask"}, STATUS_RM),
])
def test_only_an_ask_rule_on_the_arguments_set_in_python_waits(rules, call, source, waits, is_async, no_answer, monkeypatch):
    from praisonaiagents.approval.backends import ConsoleBackend

    asked = []
    monkeypatch.setattr(ConsoleBackend, "_prompt_off_terminal",
                        lambda self, request, timeout: asked.append(not self._ready_answers_only))
    assert not _decide(_with_rules(source, rules), call, is_async)
    assert asked == [waits]


@pytest.fixture
def terminal(monkeypatch):
    """A session on a terminal where the default prompt is answered "no"; yields the questions."""
    from praisonaiagents.approval.backends import ConsoleBackend
    from praisonaiagents.approval.protocols import ApprovalDecision

    asked = []

    def refuse(self, request, timeout=None):
        asked.append(request.tool_name)
        return ApprovalDecision(approved=False, reason="no")

    async def refuse_async(self, request):
        return refuse(self, request)

    monkeypatch.setattr(Agent, "_is_interactive_session", staticmethod(lambda: True))
    monkeypatch.setattr(ConsoleBackend, "request_approval_sync", refuse)
    monkeypatch.setattr(ConsoleBackend, "request_approval", refuse_async)
    return asked


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("rules, call, runs", [
    ({"write:*": "allow"}, WRITE, True),
    ({"write_file": "allow"}, WRITE, True),
    ({"bash:git *": "allow"}, STATUS, True),
    ({"bash:git *": "allow"}, STATUS_RM, False),
    ({"write_file": "allow", "write:out*": "ask"}, WRITE, False),
    ({"read:*": "allow"}, WRITE, False),
    ({}, WRITE, False),
])
def test_a_user_allow_answers_the_default_prompt_on_a_terminal(rules, call, runs, is_async, terminal):
    set_user_permissions(rules)
    agent = Agent(name="a", instructions="i")
    assert _decide(agent, call, is_async) is runs
    assert terminal == ([] if runs else [call[0]])


@pytest.mark.parametrize("is_async", [False, True])
def test_a_user_allow_does_not_answer_a_configured_backend(is_async, terminal):
    from praisonaiagents.approval.backends import ConsoleBackend

    set_user_permissions({"write:*": "allow"})
    agent = Agent(name="a", instructions="i", approval=ApprovalConfig(backend=ConsoleBackend()))
    assert not _decide(agent, WRITE, is_async)
    assert terminal == ["write_file"]


def test_a_user_allow_does_not_answer_for_a_risky_mcp_tool(terminal, monkeypatch):
    set_user_permissions({"*": "allow"})
    agent = Agent(name="a", instructions="i")
    monkeypatch.setattr(agent, "_mcp_tool_approval_risk", lambda name: "high")
    assert not _decide(agent, ("remote", {"q": "a"}), False)
    assert terminal == ["remote"]


def test_another_manager_type_keeps_its_own_lock():
    import threading

    class Locked:
        _lock = threading.Lock()

        def is_denied(self, name, agent=None):
            return False

        def resolve_tool_action(self, name, agent=None):
            with self._lock:
                return PermissionAction.ASK

    agent, found = Agent(name="a", instructions="i"), []
    agent._permission_manager = Locked()
    thread = threading.Thread(target=lambda: found.append(agent._permission_manager_restriction("lookup")), daemon=True)
    thread.start()
    thread.join(10)
    assert found == [PermissionAction.ASK]


@pytest.mark.parametrize("load_again", [False, True])
def test_a_config_rule_does_not_remove_the_saved_rule_it_stands_in_for(tmp_path, load_again):
    def patterns():
        return sorted((r.pattern, r.action.value) for r in _manager(tmp_path, {}).get_rules())

    saved = PermissionRule(pattern="bash:rm *", action=PermissionAction.DENY)
    _manager(tmp_path, {}).add_rule(saved)
    manager = _manager(tmp_path, {"bash:rm *": "ask"})
    if load_again:
        manager.load_rules_from_config({"bash:rm *": "allow"})
    manager.add_rule(PermissionRule(pattern="bash:git *", action=PermissionAction.ALLOW))
    assert patterns() == [("bash:git *", "allow"), ("bash:rm *", "deny")]
    manager.clear_rules()
    assert patterns() == []


@pytest.mark.parametrize("call", [COPY, MOVE])
def test_a_piped_answer_counts_for_a_copy_or_move(call, monkeypatch):
    import io

    monkeypatch.setattr("sys.stdin", io.StringIO("o\n"))
    agent = Agent(name="a", instructions="i", approval=ApprovalConfig(permissions={"copy:*": "ask", "move:*": "ask"}))
    assert _decide(agent, call, False)


def test_a_manager_without_user_rules_of_its_own_type_decides_as_before():
    class Own(PermissionManager):
        def __init__(self):
            """Does not call the base class."""

    agent = Agent(name="a", instructions="i")
    agent._permission_manager = Own()
    assert agent._manager_with_user_rules() is None


def test_saved_rules_go_back_to_their_place(tmp_path):
    """The first match decides, so a config rule for one of them must not reorder the rest."""
    first = _manager(tmp_path, {})
    first.add_rule(PermissionRule(pattern="bash:rm *", action=PermissionAction.DENY, priority=100))
    first.add_rule(PermissionRule(pattern="bash:*", action=PermissionAction.ALLOW, priority=100))
    _manager(tmp_path, {"bash:rm *": "ask"}).add_rule(
        PermissionRule(pattern="bash:git *", action=PermissionAction.ALLOW, priority=100))
    assert _manager(tmp_path, {}).check("bash:rm x").action == PermissionAction.DENY


@pytest.mark.parametrize("save", [
    lambda m: m.add_rule(PermissionRule(pattern="bash:rm *", action=PermissionAction.ALLOW)),
    lambda m: m.load_rules_from_config({"bash:rm *": "allow"}, persist=True),
])
def test_a_newly_saved_rule_replaces_the_one_a_config_stands_in_for(tmp_path, save):
    _manager(tmp_path, {}).add_rule(PermissionRule(pattern="bash:rm *", action=PermissionAction.DENY))
    save(_manager(tmp_path, {"bash:rm *": "ask"}))
    assert [(r.pattern, r.action.value) for r in _manager(tmp_path, {}).get_rules()] == [("bash:rm *", "allow")]


def test_a_deny_of_an_outer_block_stays_behind_only_what_is_narrower(tmp_path):
    from praisonaiagents.permissions.manager import combine_file_permissions

    rules = combine_file_permissions({"write:*": "allow", "write:s/ok.txt": "allow"}, {"write:s/*": "deny"})
    manager = _manager(tmp_path, rules)
    assert [manager.check(f"write:{p}").action.value for p in ("s/x", "s/ok.txt", "x")] == ["deny", "allow", "allow"]


@pytest.mark.parametrize("name", ["write_file", "tool:write_file", "*_file"])
@pytest.mark.parametrize("own, runs", [({"write:*": "allow"}, False), ({"write:*": "deny"}, False), ({}, False)])
def test_a_file_does_not_allow_what_the_user_asks_about_by_name(name, own, runs, no_answer):
    set_user_permissions({name: "ask"})
    agent = Agent(name="a", instructions="i")
    attach_file_permissions(agent, {}, {"permissions": own})
    assert _decide(agent, WRITE, False) is runs


@pytest.mark.parametrize("call", [COPY, MOVE])
@pytest.mark.parametrize("is_async", [False, True])
def test_a_copy_or_move_does_not_wait_on_a_silent_pipe(call, is_async, pipe):
    agent = Agent(name="a", instructions="i", approval=ApprovalConfig(permissions={"copy:*": "ask", "move:*": "ask"}))
    assert not _decide(agent, call, is_async)


def test_an_agent_for_others_does_not_run_what_the_user_allows(no_answer):
    """A server or bot sets this for its process; a deny or ask rule of the user still holds."""
    set_user_permissions({"write:*": "allow", "read:*.txt": "deny"})
    agent = Agent(name="a", instructions="i")
    assert _decide(agent, WRITE, False)
    assert let_user_rules_approve(False) is True
    for one in (agent, agent.clone_for_channel(), Agent(name="b", instructions="i")):
        assert not _decide(one, WRITE, False) and _denied(one)
    let_user_rules_approve(True)
    assert _decide(agent, WRITE, False)


@pytest.mark.parametrize("action", ["ask", "deny"])
def test_an_allow_of_the_user_does_not_replace_a_file_rule_of_an_agent_for_others(no_answer, action):
    set_user_permissions({"lookup": "allow"})
    for approve in (True, False):
        let_user_rules_approve(approve)
        agent = Agent(name="a", instructions="i")
        attach_file_permissions(agent, {}, {"permissions": {"lookup": action}})
        denied = agent._check_permission_manager_deny("lookup", {"q": "x"}) is not None
        assert (not denied and _decide(agent, ("lookup", {"q": "x"}), False)) is approve


@pytest.mark.parametrize("action", ["ask", "deny"])
@pytest.mark.parametrize("built_with_it", [True, False])
@pytest.mark.parametrize("pattern, call", [("lookup", ("lookup", {"q": "x"})), ("execute_command:*", STATUS)])
def test_the_rule_of_a_file_is_back_when_serving_starts_later(no_answer, action, built_with_it, pattern, call):
    set_user_permissions({pattern: "allow"})
    rules = {"permissions": {pattern: action}}
    agent = Agent(name="a", instructions="i", approval=ApprovalConfig(**rules) if built_with_it else None)
    attach_file_permissions(agent, {}, rules)
    assert _outcome(agent, call) is None
    let_user_rules_approve(False)
    for one in (agent, agent.clone_for_channel()):
        assert _outcome(one, call) == action


def test_what_the_user_exempts_from_a_file_rule_ends_when_serving_starts_later():
    set_user_permissions({"bash:git *": "allow", "bash:*": "deny"})
    agent = Agent(name="a", instructions="x")
    attach_file_permissions(agent, {"permissions": {"bash:*": "deny"}}, {})
    assert _outcome(agent, STATUS) is None
    let_user_rules_approve(False)
    assert _outcome(agent, STATUS) == "deny"


def test_agents_launched_over_http_are_for_others(monkeypatch):
    from praisonaiagents.agent.server_registry import _AgentServerRegistry
    from praisonaiagents.permissions.user_rules import user_rules_approve

    with pytest.raises(ValueError):
        _AgentServerRegistry().start_server_if_needed(1)  # no app
    assert not user_rules_approve()


@pytest.mark.parametrize("nearer, outer, call, expected", [
    ({"bash:*": "deny"}, {"bash:git status": "allow", "bash:git *": "deny"}, "bash:git status", "deny"),
    ({"bash:*": "ask"}, {"bash:git status": "allow", "bash:git *": "deny"}, "bash:git status", "ask"),
    ({"write:*": "deny", "write:docs/a.md": "allow"}, {"write:docs/*": "deny"}, "write:docs/a.md", "deny"),
    ({"write:*": "ask", "write:docs/a.md": "allow"}, {"write:docs/*": "deny"}, "write:docs/a.md", "ask"),
    ({"write:*.env": "deny"}, {"write:src/gen/*": "allow", "write:src/*": "deny"}, "write:src/gen/x.env", "deny"),
    ({"bash:*--force*": "ask"}, {"bash:git push *": "allow", "bash:git *": "deny"}, "bash:git push --force", "ask"),
    ({"bash:*--force*": "ask"}, {"bash:git push *": "allow", "bash:git *": "deny"}, "bash:git pull", "deny"),
])
def test_an_outer_deny_does_not_loosen_the_agents_own_rules(tmp_path, nearer, outer, call, expected):
    from praisonaiagents.permissions.manager import combine_file_permissions

    assert _manager(tmp_path, combine_file_permissions(nearer, outer)).check(call).action.value == expected


@pytest.mark.parametrize("block", [False, 0, [], "deny"])
def test_a_permissions_block_must_be_a_mapping(block):
    from praisonaiagents.permissions.manager import combine_file_permissions

    with pytest.raises(ValueError, match="must map patterns"):
        combine_file_permissions(block)
    assert combine_file_permissions(None, {}) == {}


def test_rules_written_by_hand_keep_their_place_when_the_file_is_saved(tmp_path):
    import json

    saved = _manager(tmp_path, {})
    for pattern in ("bash:*", "write:a"):
        saved.add_rule(PermissionRule(pattern=pattern, action=PermissionAction.ALLOW, priority=100))
    path = saved._get_rules_path()
    with open(path) as f:
        rules = json.load(f)
    with open(path, "w") as f:
        json.dump([{"pattern": "bash:rm *", "action": "deny", "priority": 100}, *rules], f)
    _manager(tmp_path, {"write:a": "ask"}).add_rule(PermissionRule(pattern="read:x", action=PermissionAction.ALLOW))
    assert _manager(tmp_path, {}).check("bash:rm x").action == PermissionAction.DENY


@pytest.mark.parametrize("terminal, runs", [(True, True), (False, False)])
def test_auto_approve_answers_on_a_terminal_next_to_rules_about_other_calls(terminal, runs, monkeypatch):
    class Backend:
        implied_by_rules = True

        def request_approval_sync(self, request):
            from praisonaiagents.approval import ApprovalDecision
            return ApprovalDecision(approved=False, reason="asked")

    monkeypatch.setenv("PRAISONAI_AUTO_APPROVE", "true")
    monkeypatch.delenv("PRAISONAI_TOOL_SAFETY", raising=False)
    monkeypatch.setattr(Agent, "_is_interactive_session", staticmethod(lambda: terminal))
    agent = Agent(name="a", instructions="i", approval=ApprovalConfig(backend=Backend(), permissions={"bash:git *": "allow"}))
    assert _decide(agent, ("execute_command", {"command": "echo hi"}), False) is runs


def test_a_newly_saved_rule_stays_behind_the_older_ones(tmp_path):
    saved = _manager(tmp_path, {})
    for pattern, action in (("read:*", "ALLOW"), ("bash:rm *", "DENY"), ("write:a", "ALLOW")):
        saved.add_rule(PermissionRule(pattern=pattern, action=PermissionAction[action], priority=100))
    _manager(tmp_path, {"write:a": "ask"}).add_rule(
        PermissionRule(pattern="bash:*", action=PermissionAction.ALLOW, priority=100))
    assert _manager(tmp_path, {}).check("bash:rm x").action == PermissionAction.DENY


@pytest.mark.parametrize("rules", [None, {"write:*": "ask"}])
def test_an_agent_with_rules_can_be_deep_copied(rules, no_answer):
    import copy

    set_user_permissions(DENY_TXT)
    agent = Agent(name="a", instructions="i")
    attach_file_permissions(agent, {}, {"permissions": rules})
    twin = copy.deepcopy(agent)
    assert _denied(twin) and not _decide(twin, WRITE, False)
    assert twin._permission_manager is not agent._permission_manager
    assert twin._permission_manager._lock is not agent._permission_manager._lock


@pytest.mark.parametrize("source", ["user", "python", "file"])
@pytest.mark.parametrize("value", [
    {"priority": "5"}, {"priority": "high"}, {"priority": None}, {"agent_name": ["a"]}, {"is_regex": []},
])
def test_the_users_denials_hold_next_to_a_rule_with_an_unreadable_value(source, value):
    rules = {"web:a": {"action": "ask", **value}, "web:b": {"action": "allow", **value}, "web:c": "allow"}
    set_user_permissions({**(rules if source == "user" else {}), **DENY_TXT})
    agent = Agent(name="a", instructions="x", approval={"permissions": rules} if source == "python" else None)
    if source == "file":
        attach_file_permissions(agent, {}, {"permissions": rules})
    assert _denied(agent) and not _denied(agent, "a.md")
    assert agent._permission_manager.check("web:a").action == PermissionAction.ASK


@pytest.mark.parametrize("rule", [
    {"action": "deny", "priority": "high"}, {"action": "deny", "agent_name": ["a"]}, " Deny ",
])
def test_a_deny_with_an_unreadable_value_still_denies(rule):
    set_user_permissions({"read:*.txt": rule, "web:*": "allow"})
    assert _denied(Agent(name="a", instructions="x"))


def test_a_rule_that_cannot_be_read_at_all_is_left_out():
    set_user_permissions({404: "deny", "(": {"action": "deny", "is_regex": True}, **DENY_TXT})
    agent = Agent(name="a", instructions="x")
    assert _denied(agent) and not _denied(agent, "a.md")


def test_a_priority_must_be_a_number():
    assert PermissionRule("a", priority="5").priority == 5
    for value in ("high", None, float("nan")):
        with pytest.raises(ValueError, match="priority must be a number"):
            PermissionRule("a", priority=value)


def test_rules_are_attached_when_the_current_directory_is_gone(tmp_path, monkeypatch):
    def gone():
        raise FileNotFoundError(2, "No such file or directory")

    set_user_permissions({"read:*.txt": "deny", "write:*": "allow"})
    agent = Agent(name="a", instructions="x")
    monkeypatch.setattr(os, "getcwd", gone)
    managers = [Agent(name="a", instructions="x")._permission_manager]
    agent._permission_manager = None
    attach_file_permissions(agent, {}, {"permissions": {"web:*": "deny"}})
    for manager in (*managers, agent._permission_manager):
        assert manager.check("read:a.txt").action == PermissionAction.DENY
        assert manager.check(f"write:{tmp_path}/a").action == PermissionAction.ASK  # outside the workspace


def test_an_agent_is_not_built_without_the_rules_of_the_user(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("no manager")

    monkeypatch.setattr(PermissionManager, "__init__", fail)
    set_user_permissions(DENY_TXT)
    with pytest.raises(ValueError, match="could not be applied to agent 'a': no manager"):
        Agent(name="a", instructions="x")


@pytest.mark.parametrize("nearer, outer, call, expected", [
    ({"write:[ab].txt": "deny", "write:*": "allow"}, {"write:*.txt": "deny"}, "write:a.txt", "deny"),
    ({"write:a*": "deny", "write:a.txt": "allow", "write:*": "allow"}, {"write:*.txt": "deny"}, "write:a.txt", "deny"),
    ({"bash:git *": "allow"}, {"bash:* --force*": "deny"}, "bash:git push --force", "deny"),
    ({"bash:git *": "allow"}, {"bash:* --force*": "deny"}, "bash:git push", "allow"),
    ({"write:*": "allow"}, {"write:a*": "ask", "write:?*": "deny"}, "write:ab", "ask"),
    ({"bash:*": "allow"}, {"^bash:rm": {"action": "deny", "is_regex": True}}, "bash:rm x", "deny"),
    ({"bash:*--force*": "ask", "bash:git push *": "allow"}, {"bash:git *": "deny"}, "bash:git push x", "allow"),
    # A rule that is not in force replaces nothing.
    ({"write:*": "nope"}, {"write:*": "deny"}, "write:a", "deny"),
    ({"write:*": {"action": "allow", "enabled": False}}, {"write:*": "deny"}, "write:a", "deny"),
    ({"write:*": {"action": "allow", "priority": "x"}}, {"write:*": "deny"}, "write:a", "deny"),
])
def test_file_blocks_keep_each_others_denials(tmp_path, nearer, outer, call, expected):
    from praisonaiagents.permissions.manager import combine_file_permissions

    assert _manager(tmp_path, combine_file_permissions(nearer, outer)).check(call).action.value == expected


@pytest.mark.parametrize("off", [{"enabled": False}, {"agent_name": "b"}])
def test_an_ask_of_a_file_yields_only_to_a_user_rule_in_force(off):
    set_user_permissions({"execute_command": {"action": "allow", **off}, "bash:echo *": "allow"})
    agent = Agent(name="a", instructions="x")
    attach_file_permissions(agent, {}, {"permissions": {"execute_command": "ask"}})
    assert agent._permission_manager.check_call("execute_command", "bash:echo hi").action == PermissionAction.ASK


@pytest.mark.parametrize("off", [{"enabled": False}, {"agent_name": "b"}])
def test_a_file_rule_that_is_not_in_force_takes_no_action_of_the_user(off):
    set_user_permissions({"write:*": "allow"})
    agent = Agent(name="a", instructions="x")
    attach_file_permissions(agent, {}, {"permissions": {"write:*": {"action": "deny", **off}, "write:*.txt": "deny"}})
    assert agent._permission_manager.check("write:a.txt").action == PermissionAction.DENY


def test_a_narrower_deny_of_the_user_counts_after_a_wildcard(tmp_path):
    set_user_permissions({"write:*": "allow", "write:?": "deny"})
    manager = _manager(tmp_path)
    assert [manager.check(f"write:{p}").action.value for p in ("a", "ab")] == ["deny", "allow"]


@pytest.mark.parametrize("rules, arguments, runs", [
    ({"bash:cat *": "allow"}, {"command": "cat a.txt"}, True),
    ({"bash:cat *": "allow"}, {"command": "cat a.txt", "cwd": "sub"}, True),
    ({"bash:cat *": "allow"}, {"command": "cat ../a.txt", "cwd": "sub"}, True),
    ({"bash:cat *": "allow"}, {"command": "cat a.txt", "cwd": "../outside"}, False),
    ({"execute_command": "allow"}, {"command": "cat a.txt", "cwd": "../outside"}, False),
    ({"bash:cat *": "allow", "external_dir:*": "allow"}, {"command": "cat a.txt", "cwd": "../outside"}, True),
    ({"*": "allow"}, {"command": "cat a.txt", "cwd": "../outside"}, True),
    ({"bash:cat *": "allow"}, {"command": "cat a.txt", "env": {}}, True),
    ({"bash:cat *": "allow"}, {"command": "cat a.txt", "env": {"A": "b"}}, False),
    ({"execute_command": "allow"}, {"command": "cat a.txt", "env": {"A": "b"}}, False),
    ({"bash:cat *": "allow", "tool:execute_command:*": "allow"}, {"command": "cat a.txt", "env": {"A": "b"}}, True),
    ({"*": "allow"}, {"command": "cat a.txt", "env": {"A": "b"}}, True),
    ({"bash:cat *": "allow"}, {"command": "env cat a.txt"}, True),
    ({"bash:cat *": "allow"}, {"command": "env A=b cat a.txt"}, False),
    ({"bash:cat *": "allow", "bash:env A=b cat *": "allow"}, {"command": "env A=b cat a.txt"}, True),
    ({"execute_command": "allow"}, {"command": "env A=b cat a.txt"}, True),
])
@pytest.mark.parametrize("is_async", [False, True])
def test_a_user_allow_covers_what_it_shows_of_a_command(tmp_path, monkeypatch, rules, arguments, runs, is_async):
    import asyncio

    from praisonaiagents.tools import execute_command

    for folder in ("work/sub", "outside"):
        (tmp_path / folder).mkdir(parents=True)
    for folder in ("work", "work/sub", "outside"):
        (tmp_path / folder / "a.txt").write_text("text")
    monkeypatch.chdir(tmp_path / "work")
    set_user_permissions(rules)
    agent = Agent(name="a", instructions="i", tools=[execute_command])
    agent._approval_backend = None
    monkeypatch.setattr("sys.stdin", None)
    result = asyncio.run(agent.execute_tool_async("execute_command", arguments)) if is_async \
        else agent.execute_tool("execute_command", arguments)
    assert ("text" in str(result.get("stdout"))) is runs, result


@pytest.mark.parametrize("command, parts", [
    ("git status", []),
    ("env git status", []),
    ("sudo -u me git status", []),
    ("echo A=1", []),
    ("git status && A=1 git push", ["A=1 git push"]),
    ("A=1; git status", ["A=1"]),
    ("> out A=1 git status", ["> out A=1 git status"]),
    ("env -i git status", ["env -i git status"]),
    ("env -S 'A=1 git' status", ["env -S 'A=1 git' status"]),
    ("sudo A=1 git status", ["sudo A=1 git status"]),
    ("nohup env A=1 git status", ["nohup env A=1 git status"]),
    ("sh -c 'ls; A=1 git status'", ["A=1 git status"]),
    ("echo $(A=1 git status)", ["A=1 git status"]),
])
def test_an_allow_needs_a_rule_for_the_variables_a_command_sets(tmp_path, command, parts):
    from praisonaiagents.permissions import derive_pattern
    from praisonaiagents.permissions.command_parser import variable_settings

    assert variable_settings(command) == parts
    if parts:
        assert derive_pattern(f"bash:{command}") == f"bash:{command}"
    rules = {f"bash:{w} *": "allow" for w in ("git", "echo", "ls", "status")}
    manager = _manager(tmp_path, {**rules, "write:*": "allow"})
    manager.workspace_root = os.getcwd()
    call = ("execute_command", f"bash:{command}", None, {"command": command})
    assert (manager.check_call(*call).action == PermissionAction.ALLOW) is (not parts)
    manager.load_rules_from_config({"bash:git *": "deny"}, priority_base=90)
    if "git" in command.split():  # a deny still matches the command itself
        assert manager.check_call(*call).action == PermissionAction.DENY


@pytest.mark.parametrize("action", ["allow", "ask", "deny"])
def test_what_the_user_exempts_gets_the_action_of_the_file_in_an_agent_for_others(action):
    set_user_permissions({"bash:git *": "allow", "bash:*": "deny"})
    let_user_rules_approve(False)
    agent = Agent(name="a", instructions="x")
    attach_file_permissions(agent, {"permissions": {"bash:*": action}}, {})
    assert _outcome(agent, STATUS) == (None if action == "allow" else action)
    assert _outcome(agent, ("execute_command", {"command": "ls"})) == "deny"


@pytest.mark.parametrize("kind", ["write", "edit", "delete", "read"])
@pytest.mark.parametrize("narrow", ["notes*", "notes.txt", "./notes.txt", "{ws}/notes.txt"])
@pytest.mark.parametrize("broad", ["*", "./*", "{ws}/*"])
def test_a_narrower_allow_comes_before_a_folder_spelled_another_way(tmp_path, kind, narrow, broad):
    ws = os.path.realpath(tmp_path)
    set_user_permissions({f"{kind}:{narrow.format(ws=ws)}": "allow", f"{kind}:{broad.format(ws=ws)}": "deny"})
    manager = PermissionManager(storage_dir=str(tmp_path / "store"), workspace_root=ws)
    for path, action in (("notes.txt", "allow"), ("other.txt", "deny")):
        found = manager.resolve_read_action([path]) if kind == "read" else manager.check(f"{kind}:{path}").action
        assert found.value == action


@pytest.mark.parametrize("asks", ["user", "file"])
@pytest.mark.parametrize("path, expected", [("out.txt", "ask"), ("other.txt", "deny")])
def test_a_question_about_the_name_keeps_the_order_of_the_file(asks, path, expected):
    ask = {"write_file": "ask"}
    set_user_permissions(ask if asks == "user" else {"write:out*": "allow"})
    agent = Agent(name="a", instructions="x")
    attach_file_permissions(agent, {"permissions": {
        **(ask if asks == "file" else {}), "write:out*": "allow", "write:*": "deny"}}, {})
    arguments = {"filepath": path, "content": "x"}
    assert _outcome(agent, ("write_file", arguments)) == expected
    assert agent._permission_manager.check_call("write_file", f"write:{path}", None, arguments).action.value == expected


@pytest.mark.parametrize("source", ["user", "agent"])
@pytest.mark.parametrize("name", ["{}", "tool:{}", "*"])
@pytest.mark.parametrize("tool, rule, arguments, expected", [
    ("write_file", "write:secret*", {"path": "secret.txt", "file_path": "a"}, "ask"),
    ("write_file", "write:secret*", {"path": "a", "file_path": "secret.txt"}, "ask"),
    ("write_file", "write:secret*", {"path": "a", "file_path": "b"}, None),
    ("execute_command", "bash:rm *", {"command": "rm x", "cmd": "ls"}, "ask"),
    ("execute_command", "bash:rm *", {"command": "ls", "cmd": "rm x"}, "ask"),
    ("execute_command", "bash:rm *", {"command": "ls", "cmd": "pwd"}, None),
])
def test_each_path_or_command_of_a_call_meets_the_rules(source, name, tool, rule, arguments, expected):
    agent = _agent(source, {rule: "ask", name.format(tool): "allow"})
    assert _outcome(agent, (tool, arguments)) == expected


@pytest.mark.parametrize("rules, call, expected", [
    ({"bash:*": "allow", "bash:rm *": "deny"}, "bash:rm x", "deny"),
    ({"bash:*": "allow", "bash:rm *": "deny"}, "bash:ls", "allow"),
    ({"write:*": "allow", "write:a/*": "deny", "write:a/b": "allow"}, "write:a/b", "deny"),
    ({"bash:rm *": "allow", "bash:*": "deny"}, "bash:rm x", "allow"),
    ({"bash:*": "ask", "bash:rm *": "deny"}, "bash:rm x", "deny"),
])
def test_a_narrower_deny_counts_after_an_allow_of_its_own_block(tmp_path, rules, call, expected):
    from praisonaiagents.permissions.manager import combine_file_permissions

    for blocks in ((rules,), (rules, {}), ({}, rules)):
        assert _manager(tmp_path, combine_file_permissions(*blocks)).check(call).action.value == expected


@pytest.mark.parametrize("kind", ["write", "read"])
@pytest.mark.parametrize("narrow", ["docs*", "docs/*", "./docs/*", "docs/a", "{ws}/docs/*"])
@pytest.mark.parametrize("broad", ["*", "./*", "{ws}/*"])
def test_a_narrower_allow_of_a_file_comes_before_its_folder_in_any_spelling(tmp_path, kind, narrow, broad):
    from praisonaiagents.permissions.manager import combine_file_permissions

    ws = os.path.realpath(tmp_path)
    agent = Agent(name="a", instructions="x")
    attach_file_permissions(agent, {"permissions": combine_file_permissions(
        {f"{kind}:{narrow.format(ws=ws)}": "allow", f"{kind}:{broad.format(ws=ws)}": "deny"})}, {})
    outcomes = [_outcome(agent, (f"{kind}_file", {"filepath": p, "content": "x"})) for p in ("docs/a", "b")]
    assert outcomes == [None, "deny"]


def _saved(tmp_path):
    return sorted((r.pattern, r.action.value) for r in _manager(tmp_path).get_rules())


def test_rules_loaded_in_code_are_saved_on_request(tmp_path):
    set_user_permissions({"bash:ls": "allow"})
    agent = Agent(name="a", instructions="x")
    manager = agent._permission_manager = _manager(tmp_path, {"bash:rm *": "deny"})
    attach_file_permissions(agent, {"permissions": {"web:*": "ask"}}, {})
    assert _saved(tmp_path) == []
    manager.save_rules()
    assert _saved(tmp_path) == [("bash:rm *", "deny")]
    assert manager.check("web:x").action == PermissionAction.ASK


def test_a_failed_save_changes_nothing(tmp_path, monkeypatch):
    _manager(tmp_path).add_rule(PermissionRule(pattern="bash:rm *", action=PermissionAction.DENY))
    manager = _manager(tmp_path, {"bash:rm *": "ask", "bash:ls": "allow"})
    before = manager._declared_ids, manager._replaced_rules

    def fail(*args, **kwargs):
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr("praisonaiagents.utils.atomic_io.atomic_write_json", fail)
        manager.save_rules()
    assert (manager._declared_ids, manager._replaced_rules) == before
    assert _saved(tmp_path) == [("bash:rm *", "deny")]
    manager.save_rules()
    assert _saved(tmp_path) == [("bash:ls", "allow"), ("bash:rm *", "ask")]


@pytest.mark.parametrize("source", ["user", "agent"])
@pytest.mark.parametrize("pattern, call, other", [
    ("execute_command:echo *", ("execute_command", {"command": "echo hi"}), STATUS),
    ("write_file:a.txt", ("write_file", {"filepath": "a.txt", "content": "x"}), WRITE),
])
@pytest.mark.parametrize("action, broad, others", [
    ("deny", "*", None), ("deny", "name", None), ("ask", "*", None), ("ask", "name", None),
    (None, "*", "deny"), (None, "*", "ask"),
])
def test_a_rule_may_name_the_tool_and_its_argument(source, pattern, call, other, action, broad, others):
    broad = call[0] if broad == "name" else broad
    agent = _agent(source, {pattern: action or "allow", broad: others or "allow"})
    assert (_outcome(agent, call), _outcome(agent, other)) == (action, others)


@pytest.mark.parametrize("rules, call, expected", [
    ({"execute_command:*": "allow", "bash:rm *": "deny"}, ("execute_command", {"command": "rm x"}), "deny"),
    ({"write_file:*": "allow", "write:a.txt": "deny"}, ("write_file", {"filepath": "a.txt", "content": "x"}), "deny"),
    ({"list_files:*": "deny", "grep:*": "deny"}, ("read_file", {"filepath": "a.txt"}), None),
    ({"list_files:*": "allow", "read:secret*": "deny"}, ("read_file", {"filepath": "secret.txt"}), "deny"),
    ({"execute_command:*": "ask", "bash:rm *": "deny"}, ("execute_command", {"command": "ls && rm x"}), "deny"),
], ids=["command", "file", "other tool", "read", "ask"])
def test_a_rule_on_a_tool_and_its_argument_is_about_that_tool(tmp_path, monkeypatch, rules, call, expected):
    monkeypatch.chdir(tmp_path)
    agent = Agent(name="a", instructions="x")
    attach_file_permissions(agent, {"permissions": rules}, {})
    assert _outcome(agent, call) == expected


def test_a_removed_rule_leaves_no_other_form_behind(tmp_path):
    manager = _manager(tmp_path, {"execute_command:echo *": "deny"})
    assert manager.check("bash:echo hi").action == PermissionAction.DENY
    manager.remove_rule(next(r.id for r in manager.get_rules() if r.pattern == "execute_command:echo *"))
    assert manager.check("bash:echo hi").action == PermissionAction.ASK


def test_a_regex_exception_before_a_wider_deny_counts(tmp_path):
    from praisonaiagents.permissions.manager import combine_file_permissions

    manager = _manager(tmp_path, combine_file_permissions(
        {"^bash:(ls|cat) ": {"action": "allow", "is_regex": True}, "bash:*": "deny"}))
    assert manager.check("bash:ls docs").action == PermissionAction.ALLOW
    assert manager.check("bash:rm docs").action == PermissionAction.DENY


@pytest.mark.parametrize("source", ["user", "agent"])
@pytest.mark.parametrize("rules, call, expected", [
    ({"bash:*": "allow", "bash:rm *": "deny"}, "bash:rm x", "deny"),
    ({"bash:rm *": "deny", "bash:*": "allow"}, "bash:rm x", "deny"),
    ({"bash:*": "allow", "bash:rm *": "deny"}, "bash:ls", "allow"),
    ({"bash:*": "allow", "bash:git push*": "ask"}, "bash:git push", "ask"),
    ({"bash:*": "allow", "bash:git push*": "ask", "bash:*--force": "deny"}, "bash:git push --force", "deny"),
    # A narrower rule stays an exception to a broader one after it, and only there.
    ({"bash:git *": "allow", "bash:*": "deny"}, "bash:git log", "allow"),
    ({"bash:*": "deny", "bash:git *": "allow"}, "bash:git log", "deny"),
    ({"bash:*": "ask", "bash:git log": "allow", "bash:git *": "deny"}, "bash:git log", "ask"),
    ({"bash:*": "allow", "^bash:rm": {"action": "deny", "is_regex": True}}, "bash:rm x", "deny"),
    ({"bash:rm x": "allow", "^bash:rm": {"action": "deny", "is_regex": True}}, "bash:rm x", "allow"),
    ({"^bash:(ls|cat) ": {"action": "allow", "is_regex": True}, "bash:*": "deny"}, "bash:ls a", "allow"),
    # A priority that is given decides before the action.
    ({"bash:*": {"action": "allow", "priority": 90}, "bash:rm *": "deny"}, "bash:rm x", "allow"),
    ({"bash:*": "allow", "bash:rm *": {"action": "deny", "priority": 10}}, "bash:rm x", "allow"),
])
def test_the_stricter_rule_of_one_source_decides(tmp_path, source, rules, call, expected):
    if source == "user":
        set_user_permissions(rules)
        manager = _manager(tmp_path, {})
    else:
        manager = _manager(tmp_path, rules)
    assert manager.check(call).action.value == expected
