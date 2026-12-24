"""@import paths participate in rules staleness (#7954)."""

from pathlib import Path

import pytest

from praisonaiagents.memory.rules_manager import RulesManager


@pytest.fixture
def manager(tmp_path, monkeypatch):
    monkeypatch.setattr(RulesManager, "_find_git_root", lambda self: None)
    return RulesManager(workspace_path=str(tmp_path), global_rules_path=str(tmp_path / "global"))


def test_imported_file_edit_makes_rules_stale(manager):
    docs = manager.workspace_path / "docs"
    docs.mkdir()
    imported = docs / "style.md"
    imported.write_text("Original style.\n", encoding="utf-8")
    root = manager.workspace_path / "AGENTS.md"
    root.write_text("Follow @./docs/style.md\n", encoding="utf-8")
    manager.reload()
    assert manager.is_stale() is False

    imported.write_text("Updated style.\n", encoding="utf-8")
    assert manager.is_stale() is True