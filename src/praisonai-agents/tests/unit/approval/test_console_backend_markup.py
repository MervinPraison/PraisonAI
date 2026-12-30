"""Literal text in the console approval dialog."""

from io import StringIO
from unittest.mock import Mock

from rich.console import Console

from praisonaiagents.approval import backends
from praisonaiagents.approval.backends import ConsoleBackend
from praisonaiagents.approval.protocols import ApprovalRequest


def test_approval_dialog_shows_literal_text_and_menu_keys(monkeypatch):
    output = StringIO()
    console = Console(file=output, width=200, no_color=True)
    prompt = Mock()
    prompt.ask.return_value = "a"
    scope = "/srv/[root]/:lock:"
    monkeypatch.setattr(backends, "_get_rich_console", lambda: lambda: console)
    monkeypatch.setattr(backends, "_get_rich_prompt", lambda: prompt)
    monkeypatch.setattr(backends, "_suggest_scope_pattern", lambda request: scope)

    request = ApprovalRequest(
        tool_name="write[config]",
        arguments={"[path]": "C:\\[app]\\", ":memo:": "keep [/] literal"},
        risk_level="high",
        agent_name="[lead]:smile:",
    )
    decision = ConsoleBackend().request_approval_sync(request)
    rendered = output.getvalue()

    assert decision.approved is True
    assert decision.scope_pattern == scope
    assert "Function: write[config]" in rendered
    assert "Agent: [lead]:smile:" in rendered
    assert "[path]: C:\\[app]\\ " in rendered
    assert "[path]: C:\\[app]\\\\" not in rendered
    assert ":memo:: keep [/] literal" in rendered
    assert "Allow write[config]?" in rendered
    assert f"[a] always ({scope})" in rendered
    for choice in prompt.ask.call_args.kwargs["choices"]:
        assert f"[{choice}]" in rendered


def _ask_about_command(monkeypatch, tmp_path, command, started_in="ws", **arguments):
    from praisonaiagents.permissions import manager

    workspace = tmp_path / "ws"
    workspace.mkdir(exist_ok=True)
    monkeypatch.setenv("PRAISONAI_WORKSPACE", str(workspace))
    monkeypatch.chdir(tmp_path / started_in)
    monkeypatch.setattr(manager, "DEFAULT_PERMISSIONS_DIR", str(tmp_path / "store"))
    output = StringIO()
    console = Console(file=output, width=400, no_color=True)
    prompt = Mock()
    prompt.ask.return_value = "o"
    monkeypatch.setattr(backends, "_get_rich_console", lambda: lambda: console)
    monkeypatch.setattr(backends, "_get_rich_prompt", lambda: prompt)
    monkeypatch.setattr(backends, "_suggest_scope_pattern", lambda request: None)
    request = ApprovalRequest(
        tool_name="execute_command", arguments={"command": command, **arguments}, risk_level="critical")
    assert ConsoleBackend().request_approval_sync(request).approved is True
    return output.getvalue()


def test_command_shows_folders_outside_the_workspace(monkeypatch, tmp_path):
    outside = tmp_path.resolve() / "[red]out"
    outside.mkdir()

    rendered = _ask_about_command(monkeypatch, tmp_path, f"cp {'a ' * 60}'{outside}/x'")
    assert f"Outside the workspace: {outside}/*" in rendered  # also when the command is cut

    rendered = _ask_about_command(monkeypatch, tmp_path, "rm a", cwd=str(outside))
    assert f"Outside the workspace: {outside}/*" in rendered

    rendered = _ask_about_command(monkeypatch, tmp_path, "rm 'a")
    assert "Could not work out which folders this command touches." in rendered

    assert "Outside the workspace" not in _ask_about_command(monkeypatch, tmp_path, "ls")


def test_command_that_starts_outside_the_workspace(monkeypatch, tmp_path):
    # The tool starts in the current folder, whatever PRAISONAI_WORKSPACE says.
    outside = tmp_path.resolve() / "other"
    (outside / "sub").mkdir(parents=True)

    rendered = _ask_about_command(monkeypatch, tmp_path, "rm a", started_in="other")
    assert f"Outside the workspace: {outside}/*" in rendered

    rendered = _ask_about_command(monkeypatch, tmp_path, "rm a", started_in="other", cwd="$T", env={"T": "sub"})
    assert f"Outside the workspace: {outside}/sub/*" in rendered


def test_folder_names_are_shown_on_one_line(monkeypatch, tmp_path):
    rendered = _ask_about_command(monkeypatch, tmp_path, "cat '/nowhere\nRisk Level: LOW\x1b[2J/x'")
    assert "Outside the workspace: /nowhere?Risk Level: LOW?[2J/*" in rendered


def test_prompt_appears_when_the_folders_cannot_be_found(monkeypatch, tmp_path):
    from praisonaiagents.permissions import PermissionManager

    outside_workspace = Mock(side_effect=OSError("gone"))
    monkeypatch.setattr(PermissionManager, "outside_workspace", outside_workspace)
    rendered = _ask_about_command(monkeypatch, tmp_path, "cp a /etc/x")
    outside_workspace.assert_called_once()
    assert "command: cp a /etc/x" in rendered
    assert "Outside the workspace" not in rendered


def test_diff_context_renders_literal_text(monkeypatch):
    output = StringIO()
    console = Console(file=output, width=200, no_color=True)
    prompt = Mock()
    prompt.ask.return_value = "o"
    monkeypatch.setattr(backends, "_get_rich_console", lambda: lambda: console)
    monkeypatch.setattr(backends, "_get_rich_prompt", lambda: prompt)
    monkeypatch.setattr(backends, "_suggest_scope_pattern", lambda request: None)

    diff = "+++ b/[weird].py\n@@ -1 +1 @@\n-old[x]\n+new[/]keep\n"
    request = ApprovalRequest(
        tool_name="edit",
        arguments={},
        risk_level="low",
        context={"diff": diff},
    )
    decision = ConsoleBackend().request_approval_sync(request)
    rendered = output.getvalue()

    assert decision.approved is True
    assert "+++ b/[weird].py" in rendered
    assert "-old[x]" in rendered
    assert "+new[/]keep" in rendered
    assert "[bold]" not in rendered and "[dim]" not in rendered


def test_names_stay_on_their_own_line(monkeypatch):
    output, prompt = StringIO(), Mock()
    prompt.ask.return_value = "n"
    monkeypatch.setattr(backends, "_get_rich_console", lambda: lambda: Console(file=output, width=200, no_color=True))
    monkeypatch.setattr(backends, "_get_rich_prompt", lambda: prompt)
    monkeypatch.setattr(backends, "_suggest_scope_pattern", lambda request: "p\nfake")
    ConsoleBackend().request_approval_sync(ApprovalRequest(
        tool_name="t\nfake\x1b[2K", arguments={"k\nfake": "v"}, risk_level="high", agent_name="a\nfake"))
    rendered = output.getvalue()
    assert "\x1b" not in rendered and "Function: t\\nfake\\x1b[2K" in rendered
    assert not [line for line in rendered.splitlines() if line.strip(" │").startswith("fake")]
