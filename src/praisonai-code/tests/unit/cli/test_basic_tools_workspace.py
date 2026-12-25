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
