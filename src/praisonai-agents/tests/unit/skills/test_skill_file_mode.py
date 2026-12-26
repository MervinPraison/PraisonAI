"""Skill writes must not flip files to owner-only (mkstemp's 0600)."""

import os
import stat
import sys

import pytest

from praisonaiagents.skills.manager import SkillManager

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="POSIX permission bits"
)

SKILL_MD = """---
name: demo
description: Demo skill
---

Run scripts/run.sh
"""


def _mode(path):
    return stat.S_IMODE(os.stat(path).st_mode)


@pytest.fixture
def umask_022():
    old = os.umask(0o022)
    try:
        yield
    finally:
        os.umask(old)


@pytest.fixture
def skill(tmp_path, umask_022, monkeypatch):
    # Some tests propose more than one pending change; don't let a small
    # SKILL_MAX_PENDING from the environment cap the store.
    monkeypatch.setenv("SKILL_MAX_PENDING", "100")
    skill_dir = tmp_path / "demo"
    (skill_dir / "scripts").mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(SKILL_MD, encoding="utf-8")
    os.chmod(skill_dir / "SKILL.md", 0o644)
    script = skill_dir / "scripts" / "run.sh"
    script.write_text("#!/bin/sh\necho old\n", encoding="utf-8")
    os.chmod(script, 0o755)
    manager = SkillManager(write_approval=False)
    assert manager.add_skill(str(skill_dir)) is not None
    return manager, skill_dir


def test_patch_keeps_script_executable(skill):
    manager, skill_dir = skill
    result = manager.patch_skill(
        "demo", "echo old", "echo new", file_path="scripts/run.sh"
    )
    assert result["success"], result
    script = skill_dir / "scripts" / "run.sh"
    assert "echo new" in script.read_text(encoding="utf-8")
    assert _mode(script) == 0o755


def test_patch_keeps_skill_md_mode(skill):
    manager, skill_dir = skill
    result = manager.patch_skill("demo", "Run scripts", "Use scripts")
    assert result["success"], result
    assert _mode(skill_dir / "SKILL.md") == 0o644


def test_use_telemetry_keeps_skill_md_mode(skill):
    manager, skill_dir = skill
    assert manager.get_instructions("demo") is not None
    assert "use-count: 1" in (skill_dir / "SKILL.md").read_text(encoding="utf-8")
    assert _mode(skill_dir / "SKILL.md") == 0o644


def test_new_skill_file_follows_umask(skill):
    manager, skill_dir = skill
    result = manager.write_skill_file("demo", "references/notes.md", "notes\n")
    assert result["success"], result
    assert _mode(skill_dir / "references" / "notes.md") == 0o644


def test_existing_private_file_stays_private(skill):
    manager, skill_dir = skill
    notes = skill_dir / "references" / "private.md"
    notes.parent.mkdir()
    notes.write_text("old\n", encoding="utf-8")
    os.chmod(notes, 0o600)
    result = manager.write_skill_file("demo", "references/private.md", "new\n")
    assert result["success"], result
    assert notes.read_text(encoding="utf-8") == "new\n"
    assert _mode(notes) == 0o600


def test_new_pending_store_is_owner_only(skill, tmp_path, monkeypatch):
    manager, _ = skill
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    result = manager.edit_skill("demo", SKILL_MD + "\nMore.\n", propose=True)
    assert result.get("pending_id") or result.get("success"), result
    store = manager._pending_store_path()
    assert store.exists()
    assert _mode(store) == 0o600


def test_new_backup_is_owner_only(skill):
    manager, skill_dir = skill
    result = manager.patch_skill("demo", "Run scripts", "Use scripts")
    assert result["success"], result
    assert _mode(skill_dir / ".skill.bak") == 0o600


def test_private_skill_md_stays_private(skill):
    manager, skill_dir = skill
    os.chmod(skill_dir / "SKILL.md", 0o600)
    result = manager.patch_skill("demo", "Run scripts", "Use scripts")
    assert result["success"], result
    assert _mode(skill_dir / "SKILL.md") == 0o600
    assert _mode(skill_dir / ".skill.bak") == 0o600


def test_new_dotfile_in_skill_follows_umask(skill):
    manager, skill_dir = skill
    result = manager.write_skill_file("demo", "templates/.env.example", "X=1\n")
    assert result["success"], result
    assert _mode(skill_dir / "templates" / ".env.example") == 0o644


def test_long_file_name_can_be_written(skill):
    manager, skill_dir = skill
    name = "a" * 240 + ".md"
    result = manager.write_skill_file("demo", f"references/{name}", "notes\n")
    assert result["success"], result
    assert (skill_dir / "references" / name).read_text(encoding="utf-8") == "notes\n"


def test_temp_file_is_owner_only_until_final_mode(skill, monkeypatch):
    manager, skill_dir = skill
    seen = []
    real_fchmod = os.fchmod

    def fchmod(fd, mode):
        seen.append(_mode_fd(fd))
        real_fchmod(fd, mode)

    monkeypatch.setattr(os, "fchmod", fchmod)
    result = manager.write_skill_file("demo", "references/notes.md", "notes\n")
    assert result["success"], result
    assert seen and all(m == 0o600 for m in seen)
    assert _mode(skill_dir / "references" / "notes.md") == 0o644


def _mode_fd(fd):
    return stat.S_IMODE(os.fstat(fd).st_mode)


def test_loose_backup_is_reset_to_owner_only(skill):
    manager, skill_dir = skill
    backup = skill_dir / ".skill.bak"
    backup.write_text("old\n", encoding="utf-8")
    os.chmod(backup, 0o644)
    result = manager.patch_skill("demo", "Run scripts", "Use scripts")
    assert result["success"], result
    assert "Run scripts" in backup.read_text(encoding="utf-8")
    assert _mode(backup) == 0o600


def test_loose_pending_store_is_reset_to_owner_only(skill, tmp_path, monkeypatch):
    manager, _ = skill
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    first = manager.edit_skill("demo", SKILL_MD + "\nMore.\n", propose=True)
    assert first.get("status") == "pending", first
    store = manager._pending_store_path()
    os.chmod(store, 0o644)
    second = manager.edit_skill("demo", SKILL_MD + "\nEven more.\n", propose=True)
    assert second.get("status") == "pending", second
    assert _mode(store) == 0o600


def test_mode_probe_runs_before_staged_file_is_opened(skill, monkeypatch):
    import tempfile

    manager, skill_dir = skill
    calls = []
    real_mkstemp = tempfile.mkstemp
    real_probe = SkillManager._new_file_mode

    def mkstemp(*args, **kwargs):
        calls.append("mkstemp")
        return real_mkstemp(*args, **kwargs)

    def probe(directory):
        calls.append("probe")
        return real_probe(directory)

    monkeypatch.setattr(tempfile, "mkstemp", mkstemp)
    monkeypatch.setattr(SkillManager, "_new_file_mode", staticmethod(probe))
    result = manager.write_skill_file("demo", "references/notes.md", "notes\n")
    assert result["success"], result
    assert calls == ["probe", "mkstemp"]
    assert _mode(skill_dir / "references" / "notes.md") == 0o644
