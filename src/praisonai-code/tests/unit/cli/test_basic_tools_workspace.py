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


def test_tools_are_unchanged_when_the_process_is_in_the_workspace(dirs, monkeypatch):
    monkeypatch.chdir(dirs[0])

    assert _tools(dirs[0])["read_file"].__self__._workspace is None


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


def test_a_relative_read_rule_holds_for_an_absolute_path(dirs):
    from praisonaiagents import Agent
    from praisonaiagents.approval import ApprovalConfig

    workspace, _ = dirs
    (workspace / "private").mkdir()
    (workspace / "private" / "k.txt").write_text("hidden")
    agent = Agent(name="Reader", tools=get_interactive_tools(groups=["basic"], workspace=str(workspace)),
                  approval=ApprovalConfig(permissions={"read:private/*": "deny"}))

    result = agent.execute_tool("read_file", {"filepath": str(workspace / "private" / "k.txt")})

    assert result["permission_denied"] is True


@pytest.mark.parametrize("arguments", [{"command": "pwd"}, {"command": "pwd", "cwd": "src"}])
def test_an_approved_command_is_asked_about_once(dirs, monkeypatch, arguments):
    from praisonaiagents import Agent
    from praisonaiagents.approval import ApprovalDecision, get_approval_registry

    workspace, _ = dirs
    monkeypatch.delenv("PRAISONAI_AUTO_APPROVE")
    asked = []

    class Backend:
        async def request_approval(self, request):
            asked.append(request.arguments)
            return ApprovalDecision(approved=len(asked) == 1)

    registry = get_approval_registry()
    previous = registry.get_backend()
    registry.set_backend(Backend())
    try:
        agent = Agent(name="Runner", approval=Backend(),
                      tools=get_interactive_tools(groups=["basic"], workspace=str(workspace)))
        result = agent.execute_tool("execute_command", dict(arguments))
    finally:
        registry.set_backend(previous) if previous else registry.remove_backend()

    assert result["stdout"].strip() == str(workspace.resolve() / arguments.get("cwd", ""))
    assert asked == [arguments]


def test_a_variable_in_the_command_folder_is_filled_in(dirs, monkeypatch):
    workspace, elsewhere = dirs
    monkeypatch.setenv("HOME", str(elsewhere))

    result = _tools(workspace)["execute_command"]("pwd", cwd="$HOME")

    assert result["stdout"].strip() == str(elsewhere.resolve())
