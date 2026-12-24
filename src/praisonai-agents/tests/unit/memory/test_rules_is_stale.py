"""RulesManager staleness detection for in-session reload (#7954)."""

import os

import pytest

from praisonaiagents.memory.rules_manager import RulesManager


@pytest.fixture
def manager(tmp_path, monkeypatch):
    monkeypatch.setattr(RulesManager, "_find_git_root", lambda self: None)
    return RulesManager(workspace_path=str(tmp_path), global_rules_path=str(tmp_path / "global"))


def test_is_stale_false_until_instruction_file_changes(manager):
    path = manager.workspace_path / "AGENTS.md"
    path.write_text("Always run tests.\n", encoding="utf-8")
    manager.reload()
    assert manager.is_stale() is False

    path.write_text("Always run tests and format.\n", encoding="utf-8")
    assert manager.is_stale() is True
    assert manager.reload() is True
    assert manager.is_stale() is False


def test_reload_reports_no_change_when_sources_unchanged(manager):
    path = manager.workspace_path / "PRAISON.md"
    path.write_text("Rule A\n", encoding="utf-8")
    manager.reload()
    assert manager.reload() is False


def _bump_mtime(path):
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000_000))


def test_is_stale_detects_mtime_only_edit(manager):
    path = manager.workspace_path / "AGENTS.md"
    path.write_text("v1\n", encoding="utf-8")
    manager.reload()
    path.write_text("v1\n", encoding="utf-8")
    _bump_mtime(path)
    assert manager.is_stale() is True