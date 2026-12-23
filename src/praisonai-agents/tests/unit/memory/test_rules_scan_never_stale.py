"""Each new agent reads the rules as they are on disk now, and does so cheaply.

Rules can hold restrictions, so nothing about a scan is remembered between
managers: these tests change the disk between two managers and expect the
second to see it.
"""

import os
from pathlib import Path

import pytest

from praisonaiagents.memory import rules_manager as rules_module
from praisonaiagents.memory.rules_manager import RulesManager


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("GIT_DIR", raising=False)
    monkeypatch.delenv("GIT_WORK_TREE", raising=False)
    root = tmp_path / "project"
    (root / ".git").mkdir(parents=True)
    monkeypatch.chdir(root)
    return root


def _contents():
    return {key: rule.content for key, rule in RulesManager()._rules.items()}


def test_same_size_edit_with_same_mtime_is_seen(workspace):
    path = workspace / "AGENTS.md"
    path.write_text("allow", encoding="utf-8")
    before = path.stat()
    assert _contents() == {"root:agents": "allow"}

    path.write_text("never", encoding="utf-8")
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = path.stat()
    assert (after.st_mtime_ns, after.st_size, after.st_ino) == (
        before.st_mtime_ns, before.st_size, before.st_ino)
    assert _contents() == {"root:agents": "never"}


def test_new_and_deleted_files_are_seen(workspace):
    assert _contents() == {}
    (workspace / "CLAUDE.md").write_text("one", encoding="utf-8")
    assert _contents() == {"root:claude": "one"}
    (workspace / "CLAUDE.md").unlink()
    assert _contents() == {}


@pytest.mark.parametrize("folder,key", [
    (".praisonai/rules", "workspace:x"),
    (".claude/rules", "claude:x"),
    (".windsurf/rules", "windsurf:x"),
    (".cursor/rules", "cursor:x"),
])
def test_new_rules_directory_is_seen(workspace, folder, key):
    assert _contents() == {}
    (workspace / folder).mkdir(parents=True)
    (workspace / folder / "x.md").write_text("rule", encoding="utf-8")
    assert _contents()[key] == "rule"


def test_user_level_rules_follow_the_environment(workspace, tmp_path, monkeypatch):
    assert _contents() == {}
    for name in ("home", "other"):
        (tmp_path / name / "rules").mkdir(parents=True)
        (tmp_path / name / "rules" / "me.md").write_text(name, encoding="utf-8")
    assert _contents() == {"global:me": "home"}
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "other"))
    assert _contents() == {"global:me": "other"}


def test_imported_file_edit_is_seen(workspace):
    (workspace / "AGENTS.md").write_text("@docs/more.md", encoding="utf-8")
    (workspace / "docs").mkdir()
    (workspace / "docs/more.md").write_text("old", encoding="utf-8")
    assert _contents() == {"root:agents": "old"}
    (workspace / "docs/more.md").write_text("new", encoding="utf-8")
    assert _contents() == {"root:agents": "new"}


def test_retargeted_symlinks_are_seen(workspace, tmp_path, monkeypatch):
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "AGENTS.md").write_text(name, encoding="utf-8")
    file_link, dir_link = workspace / "AGENTS.md", tmp_path / "link"
    try:
        file_link.symlink_to(tmp_path / "a" / "AGENTS.md")
        dir_link.symlink_to(tmp_path / "a", target_is_directory=True)
    except OSError:
        pytest.skip("symlinks not available")

    def through_link():
        return [r.content for r in RulesManager(workspace_path=str(dir_link)).get_all_rules()]

    assert _contents() == {"root:agents": "a"}
    assert through_link() == ["a"]
    file_link.unlink()
    dir_link.unlink()
    file_link.symlink_to(tmp_path / "b" / "AGENTS.md")
    dir_link.symlink_to(tmp_path / "b", target_is_directory=True)
    assert _contents() == {"root:agents": "b"}
    assert through_link() == ["b"]


def test_cwd_and_new_git_root_are_seen(workspace, monkeypatch):
    (workspace / "AGENTS.md").write_text("top", encoding="utf-8")
    sub = workspace / "pkg"
    sub.mkdir()
    (sub / "AGENTS.md").write_text("sub", encoding="utf-8")
    monkeypatch.chdir(sub)
    assert _contents() == {"root:agents": "sub", "gitroot:agents": "top"}
    (sub / ".git").mkdir()
    assert _contents() == {"root:agents": "sub"}


def test_changing_a_returned_rule_does_not_reach_the_next_manager(workspace):
    (workspace / "AGENTS.md").write_text(
        '---\nglobs: ["*.py"]\n---\nkeep', encoding="utf-8")
    rule = RulesManager().get_all_rules()[0]
    rule.content = "changed"
    rule.globs.append("*")
    fresh = RulesManager().get_all_rules()[0]
    assert (fresh.content, fresh.globs) == ("keep", ["*.py"])


def test_only_a_definite_absence_skips_a_location(monkeypatch):
    """A denied lookup must reach the normal loading code, not read as "no rule"."""
    def failing(error):
        def stat(path, *args, **kwargs):
            raise error
        return stat

    for error, missing in [
        (FileNotFoundError(), True), (NotADirectoryError(), True),
        (PermissionError(), False), (OSError(), False), (ValueError(), False),
    ]:
        with monkeypatch.context() as patch:
            patch.setattr(rules_module.os, "stat", failing(error))
            assert rules_module._is_missing("x") is missing


def test_each_manager_reads_each_rule_file_once(workspace, monkeypatch):
    (workspace / "AGENTS.md").write_text("root", encoding="utf-8")
    (workspace / ".claude/rules").mkdir(parents=True)
    (workspace / ".claude/rules/x.md").write_text("x", encoding="utf-8")
    reads, original = [], Path.read_text

    def counting(self, *args, **kwargs):
        reads.append(self.name)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", counting)
    for _ in range(3):
        RulesManager()
    assert sorted(reads) == ["AGENTS.md"] * 3 + ["x.md"] * 3


@pytest.mark.skipif(os.name != "posix", reason="getcwd is only known to be resolved on POSIX")
def test_scan_of_empty_places_builds_no_pathlib_lookups(workspace, monkeypatch):
    RulesManager()  # the data directory is looked up once per process
    calls = []
    for name in ("exists", "resolve"):
        original = getattr(Path, name)

        def counting(self, *args, _name=name, _original=original, **kwargs):
            calls.append((_name, str(self)))
            return _original(self, *args, **kwargs)

        monkeypatch.setattr(Path, name, counting)
    assert RulesManager()._rules == {}
    # Only the .git folder that exists is confirmed the slow way.
    assert calls == [("exists", str(workspace / ".git"))]


@pytest.mark.parametrize("text,expected", [
    ("@docs/a.md", ["docs/a.md"]),
    ("`@docs/a.md`", []),
    ("`@docs/a.md b@c.d @~/x.md", ["c.d", "~/x.md"]),
    ("@@a.md", ["a.md"]),
    ("no imports", []),
])
def test_import_pattern_matches(text, expected):
    assert RulesManager.IMPORT_PATTERN.findall(text) == expected


@pytest.mark.skipif(os.name != "posix", reason="Windows cannot delete the current directory")
def test_deleted_current_directory_loses_no_rules(workspace, tmp_path, monkeypatch):
    """A fixed workspace keeps working when the process's own folder is gone."""
    (workspace / "AGENTS.md").write_text("never delete", encoding="utf-8")
    (workspace / "extra.md").write_text("@docs/more.md", encoding="utf-8")
    (workspace / "docs").mkdir()
    (workspace / "docs/more.md").write_text("no network", encoding="utf-8")
    gone = tmp_path / "gone"
    gone.mkdir()
    monkeypatch.chdir(gone)
    manager = RulesManager(workspace_path=str(workspace))
    gone.rmdir()

    assert manager.add_rule_file("extra.md") == 1
    try:
        manager.reload()
    except FileNotFoundError:
        pass  # looking up the current directory itself still fails
    assert "never delete" in [rule.content for rule in manager.get_all_rules()]
