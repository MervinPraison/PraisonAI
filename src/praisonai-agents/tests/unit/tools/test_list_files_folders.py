"""list_files shows the folders of a directory, so a project of folders does not look empty."""

import os

import pytest

from praisonaiagents.tools.file_tools import FileTools
from praisonaiagents.workspace import Workspace


def test_folders_are_listed_and_marked(tmp_path):
    (tmp_path / "tidepool").mkdir()
    (tmp_path / "a.txt").write_text("a")
    tools = FileTools(Workspace(root=tmp_path))

    entries = {entry["name"]: entry for entry in tools.list_files(".")}

    assert set(entries) == {"tidepool", "a.txt"}
    assert entries["tidepool"]["type"] == "directory"
    assert "type" not in entries["a.txt"]


def test_a_pattern_matches_files_only(tmp_path):
    (tmp_path / "docs.txt").mkdir()
    (tmp_path / "a.txt").write_text("a")

    entries = FileTools(Workspace(root=tmp_path)).list_files(".", "*.txt")

    assert [entry["name"] for entry in entries] == ["a.txt"]


def test_a_link_to_a_folder_outside_is_left_out(tmp_path):
    root, outside = tmp_path / "root", tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    os.symlink(outside, root / "link")

    assert FileTools(Workspace(root=root)).list_files(".") == []


@pytest.mark.parametrize("rule", ["read:private/*", "read:private", "read:{root}/private/*"])
def test_a_folder_that_a_read_rule_refuses_is_left_out(tmp_path, monkeypatch, rule):
    from praisonaiagents import Agent
    from praisonaiagents.approval import ApprovalConfig
    from praisonaiagents.tools import list_files

    for name in ("private", "src"):
        (tmp_path / name).mkdir()
    monkeypatch.chdir(tmp_path)
    agent = Agent(name="Reader", tools=[list_files],
                  approval=ApprovalConfig(permissions={rule.format(root=tmp_path.resolve()): "deny"}))

    entries = agent.execute_tool("list_files", {"directory": "."})

    assert [entry["name"] for entry in entries] == ["src"]
