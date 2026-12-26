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
def skill(tmp_path, umask_022):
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
