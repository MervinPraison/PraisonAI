"""One place that cannot be read costs the rules of that place only, and is reported.

The tests replace the file functions instead of using ``chmod``, so they mean the
same for root and on Windows.
"""
import logging
import os
from pathlib import Path

import pytest

from praisonaiagents import Agent
from praisonaiagents.memory import rules_manager as rules_module
from praisonaiagents.memory.rules_manager import RulesManager


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("GIT_DIR", raising=False)
    monkeypatch.delenv("GIT_WORK_TREE", raising=False)
    monkeypatch.setattr(rules_module, "_WARNED", set(), raising=False)
    root = tmp_path / "project"
    (root / ".git").mkdir(parents=True)
    (root / ".claude/rules").mkdir(parents=True)
    (root / ".claude/rules/x.md").write_text("Use tabs.", encoding="utf-8")
    (root / "AGENTS.md").write_text("Never delete files.", encoding="utf-8")
    monkeypatch.chdir(root)
    return root


@pytest.fixture
def deny(monkeypatch):
    """Make a path unreadable, with everything below it."""
    def deny(denied):
        denied = str(denied)

        def guard(module, name, pick=lambda args: args[0]):
            original = getattr(module, name)

            def guarded(*args, **kwargs):
                path = os.path.abspath(str(pick(args)))
                if path == denied or path.startswith(denied + os.sep):
                    raise PermissionError(13, "Permission denied", path)
                return original(*args, **kwargs)
            monkeypatch.setattr(module, name, guarded)

        guard(os, "listdir")
        guard(os, "scandir")
        for name in ("exists", "is_file", "read_text", "glob"):
            guard(Path, name)
    return deny


def contents(manager):
    return sorted(rule.content for rule in manager.get_all_rules())


def warnings(caplog):
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING and "Rules in" in r.getMessage()]


def test_the_other_rules_stay_when_a_folder_cannot_be_read(workspace, deny, caplog):
    deny(workspace / ".claude")
    assert contents(RulesManager()) == ["Never delete files."]
    RulesManager().reload()
    (message,) = warnings(caplog)  # once, not for every scan
    assert ".claude" in message and "Permission denied" in message


def test_an_agent_keeps_its_rules_when_a_folder_cannot_be_read(workspace, deny):
    deny(workspace / ".claude")
    assert "Never delete files." in Agent(instructions="hi")._build_system_prompt()


def test_a_file_that_cannot_be_read_is_reported(workspace, deny, caplog):
    deny(workspace / "AGENTS.md")
    assert contents(RulesManager()) == ["Use tabs."]
    (message,) = warnings(caplog)
    assert "AGENTS.md" in message


def test_an_import_that_cannot_be_read_leaves_the_rest_of_the_file(workspace, deny, caplog):
    (workspace / "AGENTS.md").write_text("Never delete files. @private/more.md", encoding="utf-8")
    deny(workspace / "private")
    assert "Never delete files. @private/more.md" in contents(RulesManager())
    assert len(warnings(caplog)) == 1


def test_an_extra_file_that_cannot_be_read_leaves_the_other_rules(workspace, deny, caplog):
    deny(workspace / "private")
    manager = RulesManager()
    assert manager.add_rule_file("private/extra.md") == 0
    assert contents(manager) == ["Never delete files.", "Use tabs."]
    assert "private/extra.md" in warnings(caplog)[0]


def test_a_failed_reload_keeps_the_old_rules(workspace, monkeypatch):
    manager = RulesManager()
    before, revision = contents(manager), manager._revision

    def fail(*args):
        raise RuntimeError("unexpected")
    monkeypatch.setattr(RulesManager, "_discover_rules_in_dir", fail)
    with pytest.raises(RuntimeError):
        manager.reload()
    assert (contents(manager), manager._revision) == (before, revision)


def test_the_rules_never_disappear_during_a_reload(workspace, monkeypatch):
    manager = RulesManager()
    seen, original = [], RulesManager._load_rule_file

    def spy(self, path):
        seen.append(contents(manager))
        return original(self, path)
    monkeypatch.setattr(RulesManager, "_load_rule_file", spy)
    manager.reload()
    assert seen == [["Never delete files.", "Use tabs."]]


@pytest.mark.skipif(os.name != "posix", reason="Windows cannot delete the current directory")
def test_a_reload_works_without_a_current_directory(workspace, tmp_path, monkeypatch):
    extra = tmp_path / "extra.md"
    extra.write_text("Extra.", encoding="utf-8")
    gone = tmp_path / "gone"
    gone.mkdir()
    monkeypatch.chdir(gone)
    manager = RulesManager(workspace_path=str(workspace))
    manager.add_rule_file(str(extra))
    gone.rmdir()
    (workspace / "AGENTS.md").write_text("Never delete anything.", encoding="utf-8")
    manager.reload()
    assert contents(manager) == ["Extra.", "Never delete anything.", "Use tabs."]


def test_an_agent_says_that_it_runs_without_rules(workspace, monkeypatch, caplog):
    def fail(*args, **kwargs):
        raise RuntimeError("unexpected")
    monkeypatch.setattr(RulesManager, "__init__", fail)
    assert Agent(instructions="hi").rules_manager is None
    assert "runs without its rules" in caplog.text
