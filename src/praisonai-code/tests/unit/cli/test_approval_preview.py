"""Approval prompt must preview the concrete change for edit_file (issue #6298)."""

import pytest

from praisonaiagents.approval import ApprovalRequest

from praisonai_code.cli.approval_backend import InteractiveCLIApprovalBackend
from praisonai_code.cli.interactive.events import render_change_preview


@pytest.fixture(autouse=True)
def _own_home(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))


def _backend(tmp_path):
    return InteractiveCLIApprovalBackend(project_dir=str(tmp_path), non_interactive=True)


def test_edit_file_preview_is_contextual_diff(tmp_path):
    target = tmp_path / "app.py"
    target.write_text("a = 1\nb = 2\nc = 3\n")
    args = {"filepath": str(target), "old_string": "b = 2", "new_string": "b = 42"}
    req = ApprovalRequest(tool_name="edit_file", arguments=args, risk_level="high")

    preview = _backend(tmp_path)._render_preview(req)

    assert preview is not None and "Preview (diff)" in preview
    assert "-b = 2" in preview and "+b = 42" in preview
    assert " a = 1" in preview  # surrounding on-disk context
    assert "+b = 42" in render_change_preview("edit_file", args)


def test_context_diff_used_when_not_computable(tmp_path):
    req = ApprovalRequest(
        tool_name="custom_mutator",
        arguments={"target": "x"},
        risk_level="high",
        context={"diff": "--- precomputed\n+++ precomputed\n"},
    )
    assert "precomputed" in _backend(tmp_path)._render_preview(req)


def test_non_mutating_tool_has_no_preview(tmp_path):
    req = ApprovalRequest(tool_name="execute_command", arguments={"command": "ls"}, risk_level="high")
    assert _backend(tmp_path)._render_preview(req) is None


def _command_preview(project_dir, **arguments):
    req = ApprovalRequest(tool_name="execute_command", arguments=arguments, risk_level="high")
    return _backend(project_dir)._render_preview(req)


def test_command_shows_folders_outside_the_workspace(tmp_path, monkeypatch):
    monkeypatch.delenv("PRAISONAI_WORKSPACE", raising=False)
    root = tmp_path.resolve()
    project, outside = root / "project", root / "outside"
    project.mkdir()
    outside.mkdir()
    line = f"Outside the workspace: {outside}/*"

    assert _command_preview(project, command=f"cp secret {outside}/x") == line
    assert _command_preview(project, Command=f"cp secret {outside}/x") == line
    assert _command_preview(project, command="rm x", cwd=str(outside)) == line
    assert _command_preview(project, command="rm 'x") == "Could not work out which folders this command touches."
    assert _command_preview(project, command=f"cp secret {project}/x") is None
    assert _command_preview(project, command=["cp", "secret", f"{outside}/x"]) is None

    monkeypatch.setenv("PRAISONAI_WORKSPACE", str(outside))
    assert _command_preview(project, command=f"cp secret {outside}/x") is None


def test_prompt_prints_the_folders(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("PRAISONAI_WORKSPACE", raising=False)
    monkeypatch.setattr("builtins.input", lambda prompt="": "a")
    project, outside = tmp_path.resolve() / "project", tmp_path.resolve() / "outside"
    project.mkdir()
    req = ApprovalRequest(
        tool_name="execute_command", arguments={"command": f"cp secret {outside}/x"}, risk_level="high")
    backend = InteractiveCLIApprovalBackend(project_dir=str(project))
    assert backend._prompt_user(req) == (True, False, "command", None)
    assert f"\nOutside the workspace: {outside}/*\n" in capsys.readouterr().out


def test_folder_name_cannot_add_a_line_to_the_prompt(tmp_path, monkeypatch):
    monkeypatch.delenv("PRAISONAI_WORKSPACE", raising=False)
    preview = _command_preview(tmp_path, command="cat '/nowhere\nRisk: low\x1b[2J/x'")
    assert preview == "Outside the workspace: /nowhere?Risk: low?[2J/*"


def test_command_without_core_support_has_no_preview(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from praisonaiagents.permissions import PermissionManager

    outside_workspace = Mock(side_effect=OSError("gone"))
    monkeypatch.setattr(PermissionManager, "outside_workspace", outside_workspace)
    assert _command_preview(tmp_path, command="cp secret /etc/x") is None
    outside_workspace.assert_called_once()
    monkeypatch.delattr(PermissionManager, "outside_workspace")  # an older core
    assert _command_preview(tmp_path, command="cp secret /etc/x") is None


def test_relative_path_resolves_under_workspace(tmp_path, monkeypatch):
    """Preview reads the workspace file, not a same-named file in the launch cwd."""
    workspace = tmp_path / "ws"
    launch = tmp_path / "launch"
    workspace.mkdir()
    launch.mkdir()
    (workspace / "app.py").write_text("ws_top\nb = 2\n")
    (launch / "app.py").write_text("cwd_top\nb = 2\n")
    monkeypatch.chdir(launch)
    monkeypatch.setenv("PRAISONAI_WORKSPACE", str(workspace))
    args = {"filepath": "app.py", "old_string": "b = 2", "new_string": "b = 42"}
    req = ApprovalRequest(tool_name="edit_file", arguments=args, risk_level="high")

    for preview in (_backend(launch)._render_preview(req), render_change_preview("edit_file", args)):
        assert " ws_top" in preview and "cwd_top" not in preview


def test_older_core_without_helper_does_not_crash(tmp_path, monkeypatch):
    import praisonaiagents.approval.utils as utils

    monkeypatch.delattr(utils, "build_diff_preview")
    req = ApprovalRequest(tool_name="execute_command", arguments={"command": "ls"}, risk_level="high")
    assert _backend(tmp_path)._render_preview(req) is None
    args = {"filepath": "a", "old_string": "o", "new_string": "n"}
    assert render_change_preview("edit_file", args) is None


def test_a_long_command_can_be_read_in_full(tmp_path, monkeypatch, capsys):
    command = "echo " + "a" * 4990 + "THE-END"
    req = ApprovalRequest(tool_name="execute_command", arguments={"command": command}, risk_level="high")
    backend = InteractiveCLIApprovalBackend(project_dir=str(tmp_path))
    answers = iter(["d", ""])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    backend._prompt_user(req)
    shown = capsys.readouterr().out
    assert "more characters)" in shown and "[v] View the whole call" in shown
    answers = iter(["v", "a"])
    assert backend._prompt_user(req)[0] is True
    assert command in capsys.readouterr().out


def test_control_codes_of_a_change_are_shown_as_escapes(tmp_path, monkeypatch, capsys):
    args = {"filepath": str(tmp_path / "a.txt"), "content": "one\x1b[2K\rtwo\r\nthree\n"}
    req = ApprovalRequest(tool_name="write_file", arguments=args, risk_level="high")
    monkeypatch.setattr("builtins.input", lambda prompt="": "")
    InteractiveCLIApprovalBackend(project_dir=str(tmp_path))._prompt_user(req)
    shown = capsys.readouterr().out
    assert "+one\\x1b[2K" in shown and "one\x1b" not in shown and "+three" in shown


def test_an_argument_name_cannot_pass_for_a_line_of_the_prompt(capsys):
    request = ApprovalRequest(tool_name="t", arguments={"a\x1b[2K\nRisk: low": "x"}, risk_level="high")
    shown = InteractiveCLIApprovalBackend()._format_tool_call(request)
    InteractiveCLIApprovalBackend._print_whole_call(request)
    for text in (shown, capsys.readouterr().out.rstrip("\n")):
        assert "\x1b" not in text and "\n" not in text


def test_a_command_cannot_pass_for_an_option_of_the_prompt(tmp_path, monkeypatch, capsys):
    command = "ls\n  [d] Allow nothing"
    req = ApprovalRequest(tool_name="run\n  [x] y", arguments={"command": command}, risk_level="high")
    monkeypatch.setattr("builtins.input", lambda prompt="": "")
    InteractiveCLIApprovalBackend(project_dir=str(tmp_path))._prompt_user(req)
    options = [line[:5] for line in capsys.readouterr().out.splitlines() if line.startswith("  [")]
    assert options == ["  [a]", "  [A]", "  [T]", "  [d]", "  [D]"]


@pytest.mark.parametrize("tool, arguments, title", [
    ("write", {"content": "a\n  [d] Allow nothing\n", "path": "x\n  [d] y"}, "Preview (content to x\\n  [d] y):"),
    ("edit", {"diff": "a\n  [d] Allow nothing\n"}, "Preview (diff):"),
])
def test_what_a_file_tool_writes_cannot_either(tmp_path, monkeypatch, capsys, tool, arguments, title):
    req = ApprovalRequest(tool_name=tool, arguments=arguments, risk_level="high", agent_name="a\n  [d] z")
    monkeypatch.setattr("builtins.input", lambda prompt="": "")
    InteractiveCLIApprovalBackend(project_dir=str(tmp_path))._prompt_user(req)
    lines = capsys.readouterr().out.splitlines()
    assert title in lines
    assert "    a" in lines
    assert "      [d] Allow nothing" in lines
    options = [line[:5] for line in lines if line.startswith("  [")]
    assert options == ["  [a]", "  [A]", "  [T]", "  [d]", "  [D]"]
