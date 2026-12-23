"""Tests for skill provenance, usage telemetry, archival, and rollback."""

from pathlib import Path
import tempfile

import pytest


def _make_manager(tmpdir, name="my-skill", body="Original body."):
    from praisonaiagents.skills.manager import SkillManager

    skill_dir = Path(tmpdir) / name
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(
        f"""---
name: {name}
description: A test skill
---

{body}
"""
    )
    manager = SkillManager()
    manager.add_skill(str(skill_dir))
    return manager


class TestProvenanceFields:
    def test_properties_have_provenance_defaults(self):
        from praisonaiagents.skills.models import SkillProperties

        props = SkillProperties(name="x", description="y")
        assert props.agent_created is False
        assert props.created_at is None
        assert props.use_count == 0
        assert props.last_used is None
        assert props.patch_count == 0

    def test_to_dict_includes_provenance(self):
        from praisonaiagents.skills.models import SkillProperties

        props = SkillProperties(
            name="x",
            description="y",
            agent_created=True,
            created_at="2024-01-01T00:00:00+00:00",
            use_count=3,
            patch_count=1,
        )
        d = props.to_dict()
        assert d["agent-created"] is True
        assert d["created-at"] == "2024-01-01T00:00:00+00:00"
        assert d["use-count"] == 3
        assert d["patch-count"] == 1

    def test_parser_reads_provenance(self):
        from praisonaiagents.skills.parser import read_properties

        with tempfile.TemporaryDirectory() as tmpdir:
            skill_dir = Path(tmpdir) / "prov-skill"
            skill_dir.mkdir()
            (skill_dir / "SKILL.md").write_text(
                """---
name: prov-skill
description: provenance test
agent-created: true
created-at: "2024-01-01T00:00:00+00:00"
use-count: 5
patch-count: 2
---

Body.
"""
            )
            props = read_properties(skill_dir)
            assert props.agent_created is True
            assert props.created_at == "2024-01-01T00:00:00+00:00"
            assert props.use_count == 5
            assert props.patch_count == 2

    def test_idle_days_none_without_timestamps(self):
        from praisonaiagents.skills.models import SkillProperties

        props = SkillProperties(name="x", description="y")
        assert props.idle_days is None

    def test_idle_days_positive_for_old_timestamp(self):
        from praisonaiagents.skills.models import SkillProperties

        props = SkillProperties(
            name="x", description="y", created_at="2000-01-01T00:00:00+00:00"
        )
        assert props.idle_days is not None
        assert props.idle_days > 1000


class TestCreateProvenance:
    def test_create_skill_marks_agent_created(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            from praisonaiagents.skills import manager as manager_mod

            orig = manager_mod.get_default_skill_dirs
            manager_mod.get_default_skill_dirs = lambda: [tmpdir]
            try:
                manager = manager_mod.SkillManager()
                result = manager.create_skill("scrape-x", "Do the scrape.", propose=False)
                assert result["success"] is True
                skill = manager.get_skill("scrape-x")
                assert skill.properties.agent_created is True
                assert skill.properties.created_at is not None
                assert skill.properties.use_count == 0
            finally:
                manager_mod.get_default_skill_dirs = orig


class TestUsageTelemetry:
    def test_invoke_increments_use_count(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = _make_manager(tmpdir)
            manager.invoke("my-skill")
            skill = manager.get_skill("my-skill")
            assert skill.properties.use_count == 1
            assert skill.properties.last_used is not None

    def test_get_instructions_increments_use_count(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = _make_manager(tmpdir)
            manager.get_instructions("my-skill")
            skill = manager.get_skill("my-skill")
            assert skill.properties.use_count == 1

    def test_use_count_persists_to_frontmatter(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = _make_manager(tmpdir)
            manager.get_instructions("my-skill")
            content = (Path(tmpdir) / "my-skill" / "SKILL.md").read_text()
            assert "use-count: 1" in content
            assert "last-used:" in content

    def test_patch_increments_patch_count(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = _make_manager(tmpdir)
            res = manager.patch_skill("my-skill", "Original body.", "New body.", propose=False)
            assert res["success"] is True
            skill = manager.get_skill("my-skill")
            assert skill.properties.patch_count == 1

    def test_telemetry_preserves_embedded_fence_in_value(self):
        """A frontmatter value containing '---' must not corrupt the file
        when telemetry is persisted line-wise."""
        from praisonaiagents.skills.manager import SkillManager

        skill_dir = Path(tmpdir := tempfile.mkdtemp()) / "fence-skill"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(
            """---
name: fence-skill
description: Parse YAML---based configs
---

The body --- with a fence-like line stays intact.
"""
        )
        manager = SkillManager()
        manager.add_skill(str(skill_dir))
        manager.get_instructions("fence-skill")

        content = (skill_dir / "SKILL.md").read_text()
        assert "description: Parse YAML---based configs" in content
        assert "The body --- with a fence-like line stays intact." in content
        assert "use-count: 1" in content


class TestArchivalAndRestore:
    def test_archive_then_restore(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            from praisonaiagents.skills import manager as manager_mod

            orig = manager_mod.get_default_skill_dirs
            manager_mod.get_default_skill_dirs = lambda: [str(Path(tmpdir) / "skills")]
            try:
                (Path(tmpdir) / "skills").mkdir()
                manager = manager_mod.SkillManager()
                manager.create_skill("temp-skill", "content", propose=False)
                assert "temp-skill" in manager

                res = manager.archive_skill("temp-skill")
                assert res["success"] is True
                assert "temp-skill" not in manager
                assert "temp-skill" in manager.list_archived_skills()

                restored = manager.restore_skill("temp-skill")
                assert restored["success"] is True
                assert "temp-skill" in manager
            finally:
                manager_mod.get_default_skill_dirs = orig

    def test_delete_default_is_recoverable(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            from praisonaiagents.skills import manager as manager_mod

            orig = manager_mod.get_default_skill_dirs
            manager_mod.get_default_skill_dirs = lambda: [str(Path(tmpdir) / "skills")]
            try:
                (Path(tmpdir) / "skills").mkdir()
                manager = manager_mod.SkillManager()
                manager.create_skill("temp-skill", "content", propose=False)
                res = manager.delete_skill("temp-skill", propose=False)
                assert res["success"] is True
                assert "temp-skill" in manager.list_archived_skills()
            finally:
                manager_mod.get_default_skill_dirs = orig

    def test_hard_delete_is_unrecoverable(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = _make_manager(tmpdir)
            res = manager.delete_skill("my-skill", hard=True, propose=False)
            assert res["success"] is True
            assert "my-skill" not in manager


class TestRollback:
    def test_rollback_patch(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = _make_manager(tmpdir)
            manager.patch_skill("my-skill", "Original body.", "Broken body.", propose=False)
            instructions = manager.get_instructions("my-skill")
            assert "Broken body." in instructions

            res = manager.rollback_skill("my-skill")
            assert res["success"] is True
            assert "Original body." in manager.get_instructions("my-skill")

    def test_rollback_edit(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = _make_manager(tmpdir)
            manager.edit_skill("my-skill", "Replacement body.", propose=False)
            assert "Replacement body." in manager.get_instructions("my-skill")

            res = manager.rollback_skill("my-skill")
            assert res["success"] is True
            assert "Original body." in manager.get_instructions("my-skill")

    def test_rollback_without_snapshot_fails_cleanly(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = _make_manager(tmpdir)
            res = manager.rollback_skill("my-skill")
            assert res["success"] is False
            assert "No rollback snapshot" in res["error"]


class TestBomPrefixedSkill:
    @pytest.fixture
    def bom_skill(self, tmp_path, monkeypatch):
        from praisonaiagents import paths
        from praisonaiagents.skills.manager import SkillManager

        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
        paths._clear_cache()

        skill_dir = tmp_path / "bom-skill"
        skill_dir.mkdir()
        skill_md = skill_dir / "SKILL.md"
        skill_md.write_text(
            """---
name: bom-skill
description: Saved with a BOM
metadata:
  use-count: nested
---

Original body.
""",
            encoding="utf-8-sig",
        )
        manager = SkillManager()
        assert manager.discover([str(tmp_path)], include_defaults=False) == 1
        yield manager, skill_md
        paths._clear_cache()

    def test_discovers_validates_and_activates_without_rewriting(self, bom_skill):
        from praisonaiagents.skills.validator import validate

        manager, skill_md = bom_skill
        original = skill_md.read_bytes()

        assert validate(skill_md.parent) == []
        assert "Original body." in manager.get_instructions("bom-skill")
        assert manager.get_skill("bom-skill").properties.use_count == 1
        assert skill_md.read_bytes() == original

    def test_rejected_edit_keeps_pending_approval_and_original_bytes(self, bom_skill):
        manager, skill_md = bom_skill
        original = skill_md.read_bytes()
        backup = skill_md.parent / ".skill.bak"

        proposed = manager.edit_skill("bom-skill", "Replacement body.", propose=True)
        assert proposed["status"] == "pending"
        result = manager.approve(proposed["id"])
        assert result["success"] is False
        assert "UTF-8 without a BOM" in result["error"]
        assert {pending["id"] for pending in manager.list_pending()} == {proposed["id"]}
        assert not backup.exists()
        assert skill_md.read_bytes() == original

        # Authors can convert the file and retry the same pending edit.
        skill_md.write_text(original.decode("utf-8-sig"), encoding="utf-8")
        assert manager.approve(proposed["id"])["success"]
        assert manager.list_pending() == []
        assert "Replacement body." in manager.get_instructions("bom-skill")

    def test_patch_and_rollback_leave_manifest_and_snapshot_intact(self, bom_skill):
        manager, skill_md = bom_skill
        original = skill_md.read_bytes()
        backup = skill_md.parent / ".skill.bak"
        snapshot = original.decode("utf-8-sig").replace("Original body.", "Earlier body.")
        backup.write_text(snapshot, encoding="utf-8")

        patch_result = manager.patch_skill(
            "bom-skill", "Original body.", "Replacement body.", propose=False,
        )
        assert patch_result["success"] is False
        assert "UTF-8 without a BOM" in patch_result["error"]

        rollback_result = manager.rollback_skill("bom-skill")
        assert rollback_result["success"] is False
        assert "UTF-8 without a BOM" in rollback_result["error"]
        assert skill_md.read_bytes() == original
        assert backup.read_text(encoding="utf-8") == snapshot


    def test_pending_edit_rejects_a_different_discovered_copy(self, bom_skill):
        from praisonaiagents.skills.manager import SkillManager

        manager, skill_md = bom_skill
        original = skill_md.read_bytes()
        edit = manager.edit_skill("bom-skill", "Replacement body.", propose=True)

        replacement = skill_md.parent.parent / "other" / "bom-skill"
        replacement.mkdir(parents=True)
        other_manifest = replacement / "SKILL.md"
        other_manifest.write_bytes(original.decode("utf-8-sig").encode())
        reloaded = SkillManager()
        reloaded.add_skill(str(replacement))

        result = reloaded.approve(edit["id"])
        assert result["success"] is False
        assert "changed location" in result["error"]
        assert {pending["id"] for pending in reloaded.list_pending()} == {edit["id"]}
        assert other_manifest.read_bytes() == original.decode("utf-8-sig").encode()
        assert skill_md.read_bytes() == original

    def test_bom_discovery_keeps_the_skill_directory_read_only(self, bom_skill):
        manager, skill_md = bom_skill
        original = skill_md.read_bytes()
        assert not manager.delete_skill("bom-skill", propose=False, hard=True)["success"]
        assert not manager.archive_skill("bom-skill")["success"]
        assert not manager.remove_skill_file("bom-skill", "SKILL.md", propose=False)["success"]
        added = manager.write_skill_file("bom-skill", "references/notes.txt", "new", propose=False)
        assert not added["success"]
        assert skill_md.read_bytes() == original


def test_rollback_recovers_a_deleted_manifest(tmp_path):
    manager = _make_manager(tmp_path)
    skill_path = manager.get_skill("my-skill").properties.path
    assert manager.edit_skill("my-skill", "New body.", propose=False)["success"]
    (skill_path / "SKILL.md").unlink()
    assert manager.rollback_skill("my-skill")["success"]
    assert "Original body." in manager.get_instructions("my-skill")
