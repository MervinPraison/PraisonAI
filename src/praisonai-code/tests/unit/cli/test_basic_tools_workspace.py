"""The file tools and the shell work in the selected workspace, not in the process directory."""

import os

import pytest

from praisonai_code.cli.features.interactive_tools import get_interactive_tools


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    workspace, elsewhere = tmp_path / "project", tmp_path / "elsewhere"
    (workspace / "src").mkdir(parents=True)
    elsewhere.mkdir()
    (workspace / "a.txt").write_text("in the project")
    monkeypatch.chdir(elsewhere)
    monkeypatch.setenv("PRAISONAI_AUTO_APPROVE", "true")
    monkeypatch.delenv("PRAISON_SHELL", raising=False)
    monkeypatch.delenv("PRAISONAI_WORKSPACE", raising=False)
    return workspace, elsewhere


def _tools(workspace):
    tools = get_interactive_tools(groups=["basic"], workspace=str(workspace))
    return {tool.__name__: tool for tool in tools}


def test_file_tools_use_the_workspace(dirs):
    workspace, elsewhere = dirs
    tools = _tools(workspace)

    assert "in the project" in tools["read_file"]("a.txt")
    assert "a.txt" in [entry["name"] for entry in tools["list_files"](".")]
    assert tools["write_file"]("new.txt", "x") is True
    assert (workspace / "new.txt").exists()
    assert os.listdir(elsewhere) == []


def test_file_tools_stay_in_the_workspace(dirs):
    workspace, elsewhere = dirs
    (elsewhere / "b.txt").write_text("outside")

    assert "outside" not in _tools(workspace)["read_file"](str(elsewhere / "b.txt"))


@pytest.mark.parametrize("cwd, expected", [(None, "."), ("src", "src")])
def test_commands_run_in_the_workspace(dirs, cwd, expected):
    workspace, _ = dirs

    result = _tools(workspace)["execute_command"]("pwd", cwd=cwd)

    assert result["stdout"].strip() == os.path.realpath(workspace / expected)


def test_tools_stay_in_the_workspace_when_the_process_leaves_it(dirs, monkeypatch):
    workspace, elsewhere = dirs
    monkeypatch.chdir(workspace)
    tools = _tools(workspace)
    monkeypatch.chdir(elsewhere)

    assert "in the project" in tools["read_file"]("a.txt")


def test_a_home_path_inside_the_workspace_is_found(dirs, monkeypatch):
    monkeypatch.setenv("HOME", str(dirs[0].parent))
    monkeypatch.setenv("USERPROFILE", str(dirs[0].parent))

    assert "in the project" in _tools(dirs[0])["read_file"]("~/project/a.txt")


@pytest.mark.parametrize("name, arguments", [
    ("read_file", {"filepath": "private/k.txt"}),
    ("list_files", {"directory": "private"}),
    ("grep", {"pattern": "hidden", "path": "private"}),
])
def test_read_rules_judge_paths_from_the_workspace(dirs, name, arguments):
    from praisonaiagents import Agent
    from praisonaiagents.approval import ApprovalConfig

    workspace, _ = dirs
    (workspace / "private").mkdir()
    (workspace / "private" / "k.txt").write_text("hidden")
    agent = Agent(
        name="Reader", tools=get_interactive_tools(groups=["basic", "search"], workspace=str(workspace)),
        approval=ApprovalConfig(permissions={f"read:{workspace.resolve()}/private/*": "deny"}),
    )

    assert agent.execute_tool(name, arguments)["permission_denied"] is True
    assert "in the project" in agent.execute_tool("read_file", {"filepath": "a.txt"})


@pytest.mark.parametrize("other", [None, "elsewhere", "another"])
def test_a_relative_read_rule_holds_for_an_absolute_path(dirs, monkeypatch, other):
    from praisonaiagents import Agent
    from praisonaiagents.approval import ApprovalConfig

    workspace, _ = dirs
    if other:  # a workspace set for the process that is not the one of the tools
        monkeypatch.setenv("PRAISONAI_WORKSPACE", str(workspace.parent / other))
    (workspace / "private").mkdir()
    (workspace / "private" / "k.txt").write_text("hidden")
    agent = Agent(name="Reader", tools=get_interactive_tools(groups=["basic"], workspace=str(workspace)),
                  approval=ApprovalConfig(permissions={"read:private/*": "deny"}))

    result = agent.execute_tool("read_file", {"filepath": str(workspace / "private" / "k.txt")})

    assert result["permission_denied"] is True


@pytest.mark.parametrize("shell, arguments", [
    ("off", {"command": "pwd"}),
    ("off", {"command": "pwd", "cwd": "src"}),
    ("unsafe", {"command": "true && pwd"}),
    ("unsafe", {"command": "true && pwd", "cwd": "src"}),
])
def test_an_approved_command_is_asked_about_once(dirs, monkeypatch, shell, arguments):
    from praisonaiagents import Agent
    from praisonaiagents.approval import ApprovalDecision, get_approval_registry

    monkeypatch.setenv("PRAISON_SHELL", shell)
    workspace, _ = dirs
    monkeypatch.delenv("PRAISONAI_AUTO_APPROVE")
    asked = []

    class Backend:
        async def request_approval(self, request):
            asked.append(request.arguments)
            return ApprovalDecision(approved=len(asked) == 1)

    monkeypatch.setattr(get_approval_registry(), "_global_backend", Backend())
    agent = Agent(name="Runner", approval=Backend(),
                  tools=get_interactive_tools(groups=["basic"], workspace=str(workspace)))
    result = agent.execute_tool("execute_command", dict(arguments))

    assert result["stdout"].strip() == str(workspace.resolve() / arguments.get("cwd", ""))
    assert asked == [arguments]


def test_a_variable_in_the_command_folder_is_filled_in(dirs, monkeypatch):
    workspace, elsewhere = dirs
    monkeypatch.setenv("HOME", str(elsewhere))

    result = _tools(workspace)["execute_command"]("pwd", cwd="$HOME")

    assert result["stdout"].strip() == str(elsewhere.resolve())


def _agent_with_rules(workspace, rules, root=None):
    from praisonaiagents import Agent
    from praisonaiagents.permissions import PermissionAction, PermissionManager, PermissionRule

    manager = PermissionManager(storage_dir=str(workspace.parent / "rules"), workspace_root=root and str(root))
    for pattern, action in rules.items():
        manager.add_rule(PermissionRule(pattern=pattern, action=PermissionAction(action)))
    agent = Agent(name="Worker", approval=True,
                  tools=get_interactive_tools(groups=["basic"], workspace=str(workspace)))
    agent._permission_manager = manager
    return agent


@pytest.mark.parametrize("cwd", [None, "", "src", "./$FOLDER", "$FOLDER"])
def test_a_command_is_judged_in_the_folder_it_runs_in(dirs, cwd):
    """The start folder has a ``src`` too, so the two are easily mixed up."""
    workspace, elsewhere = dirs
    (elsewhere / "src").mkdir()
    call = {"command": "pwd", "env": {"FOLDER": "src"}, **({} if cwd is None else {"cwd": cwd})}
    deny = {"external_dir:*": "deny"}

    ran = _agent_with_rules(workspace, deny, root=workspace).execute_tool("execute_command", dict(call))
    refused = _agent_with_rules(workspace, deny, root=elsewhere).execute_tool("execute_command", dict(call))

    assert ran["stdout"].strip() == str(workspace.resolve() / ("src" if cwd else ""))
    assert refused["permission_denied"] is True


@pytest.mark.parametrize("rule", ["write:private/*", "write:{workspace}/private/*", "write:{link}/private/*"])
@pytest.mark.parametrize("path", ["private/n.txt", "./private/n.txt", "{workspace}/private/n.txt"])
def test_a_write_rule_holds_for_every_spelling_of_the_file(dirs, rule, path):
    workspace, _ = dirs
    link = workspace.parent / "link"
    link.symlink_to(workspace)
    (workspace / "private").mkdir()
    names = {"workspace": workspace.resolve(), "link": link}
    agent = _agent_with_rules(workspace, {rule.format(**names): "deny"})

    result = agent.execute_tool("write_file", {"filepath": path.format(**names), "content": "x"})

    assert result["permission_denied"] is True
    assert agent.execute_tool("write_file", {"filepath": "n.txt", "content": "x"}) is True


def test_an_allowed_folder_stays_writable_next_to_a_general_denial(dirs):
    agent = _agent_with_rules(dirs[0], {"write:src/*": "allow", "write:*": "deny"})

    assert agent.execute_tool("write_file", {"filepath": "src/n.txt", "content": "x"}) is True
    assert agent.execute_tool("write_file", {"filepath": "n.txt", "content": "x"})["permission_denied"] is True


def test_a_write_outside_the_folder_of_the_rules_is_refused(dirs):
    workspace, elsewhere = dirs
    agent = _agent_with_rules(workspace, {"external_dir:*": "deny"}, root=elsewhere)

    assert agent.execute_tool("write_file", {"filepath": "n.txt", "content": "x"})["permission_denied"] is True


@pytest.mark.parametrize("tool", ["execute_command", "acp_execute_command"])
@pytest.mark.parametrize("console", [True, False])
def test_an_allowed_command_stays_in_the_workspace_it_runs_in(dirs, monkeypatch, tool, console):
    """An allow covers the files of the workspace, not those a link there leads to."""
    from praisonaiagents import Agent
    from praisonaiagents.permissions.user_rules import set_user_permissions
    from praisonai_code.cli.features import interactive_tools
    from praisonai_code.cli.features._approval_bridge import resolve_run_approval

    workspace, elsewhere = dirs
    monkeypatch.delenv("PRAISONAI_AUTO_APPROVE")
    monkeypatch.setattr("praisonaiagents.permissions.user_rules._approve", True)  # a test that serves agents ends it
    (workspace / "link").symlink_to(elsewhere)
    rules = {"bash:cat *": "allow"}
    previous = set_user_permissions(rules)
    runtime = interactive_tools._runtime_var.set(None)  # not the one of another test
    try:
        agent = Agent(name="Worker", approval=resolve_run_approval(None, permissions_config=rules) if console else None,
                      tools=get_interactive_tools(groups=["basic", "acp"], workspace=str(workspace)))
        for path, allowed in (("a.txt", True), (workspace / "a.txt", True), ("link/b.txt", False),
                              (elsewhere / "b.txt", False)):
            decision = agent._resolve_approval_decision(tool, {"command": f"cat {path}"}, is_async=False)
            assert decision.approved is allowed, path
    finally:
        interactive_tools._runtime_var.reset(runtime)
        set_user_permissions(previous)
