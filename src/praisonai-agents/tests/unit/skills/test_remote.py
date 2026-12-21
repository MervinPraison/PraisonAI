"""Tests for declarative remote skill sources (skills/remote.py)."""

import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from contextlib import suppress
from pathlib import Path
from threading import Event

import pytest


def _git(args, cwd):
    subprocess.run(
        ["git"] + args, cwd=str(cwd), check=True,
        capture_output=True, text=True,
    )


def _make_skill(directory: Path, name: str, description: str = "A remote skill"):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {description}\n---\n\n# {name}\n"
    )


def _make_git_repo(tmp_path: Path, skill_name: str) -> Path:
    repo = tmp_path / "remote-repo"
    repo.mkdir()
    _git(["init"], repo)
    _git(["config", "user.email", "t@t.com"], repo)
    _git(["config", "user.name", "t"], repo)
    _make_skill(repo / skill_name, skill_name)
    _git(["add", "-A"], repo)
    _git(["commit", "-m", "init"], repo)
    return repo


def _make_root_skill_git_repo(tmp_path: Path, skill_name: str) -> Path:
    """A repo whose SKILL.md sits at the repository root (single skill)."""
    repo = tmp_path / "remote-root-repo"
    repo.mkdir()
    _git(["init"], repo)
    _git(["config", "user.email", "t@t.com"], repo)
    _git(["config", "user.name", "t"], repo)
    _make_skill(repo, skill_name)
    _git(["add", "-A"], repo)
    _git(["commit", "-m", "init"], repo)
    return repo


def _bundle(repo: Path) -> str:
    """Exercise git clone offline without launching a local upload-pack shell."""
    bundle = repo.with_suffix(".bundle")
    _git(["bundle", "create", str(bundle), "HEAD"], repo)
    return str(bundle)


class _FakeSource:
    """In-memory source that copies a fixed skill tree into the cache."""

    def __init__(self, skills_root: Path):
        self.skills_root = skills_root
        self.calls = 0

    def fetch(self, cache_dir: Path):
        self.calls += 1
        return [self.skills_root]


@pytest.fixture
def isolated_skill_cache(tmp_path, monkeypatch):
    from praisonaiagents.paths import get_cache_dir
    from praisonaiagents.skills import bundles, discovery

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(discovery, "get_default_skill_dirs", discovery._cached_remote_skill_dirs)
    monkeypatch.setattr(bundles, "get_default_skill_dirs", discovery._cached_remote_skill_dirs)
    return get_cache_dir() / "remote-skills"


class TestFetchRemoteSkillDirs:
    def test_object_source_returns_dirs(self, tmp_path):
        from praisonaiagents.skills.remote import fetch_remote_skill_dirs

        skills_root = tmp_path / "skills"
        _make_skill(skills_root / "my-skill", "my-skill")

        cache = tmp_path / "cache"
        dirs = fetch_remote_skill_dirs([_FakeSource(skills_root)], cache_dir=cache)

        assert skills_root in dirs

    def test_unrecognised_source_skipped(self, tmp_path):
        from praisonaiagents.skills.remote import fetch_remote_skill_dirs

        dirs = fetch_remote_skill_dirs([12345], cache_dir=tmp_path / "c")
        assert dirs == []

    def test_catalog_discovery_keeps_paths_within_the_checkout(self, tmp_path, monkeypatch, isolated_skill_cache):
        from praisonaiagents.skills import discovery
        from praisonaiagents.skills.remote import fetch_remote_skill_dirs

        cache = isolated_skill_cache
        outside = tmp_path / "outside"
        _make_skill(outside / "external", "external")
        monkeypatch.setenv("PRAISON_TEST_CATALOG_NAME", "another-name")
        primary = cache / "$PRAISON_TEST_CATALOG_NAME" / "current"
        second = cache / "second" / "current"
        catalog = primary / "skills"
        _make_skill(catalog / "valid", "valid")
        (catalog / "linked-manifest").mkdir()
        second.mkdir(parents=True)
        try:
            (second / "skills").symlink_to(outside, target_is_directory=True)
            (catalog / "linked-child").symlink_to(outside / "external", target_is_directory=True)
            (catalog / "linked-manifest" / "SKILL.md").symlink_to(outside / "external" / "SKILL.md")
        except OSError:
            if os.name == "nt":
                pytest.skip("Creating symlinks is unavailable on this Windows runner")
            raise

        sources = [_FakeSource(primary), _FakeSource(second)]
        dirs = fetch_remote_skill_dirs(sources, cache_dir=cache)
        assert dirs == [catalog / "valid"]
        assert [skill.name for skill in discovery.discover_skills()] == ["valid"]


class TestGitRemoteSkillSource:
    def test_fetch_and_discover(self, tmp_path):
        from praisonaiagents.skills.remote import GitRemoteSkillSource
        from praisonaiagents.skills.discovery import discover_skills

        repo = _make_git_repo(tmp_path, "remote-skill")
        cache = tmp_path / "cache"

        source = GitRemoteSkillSource(_bundle(repo))
        dirs = source.fetch(cache)
        assert dirs, "expected at least one cache dir"

        names = {s.name for s in discover_skills(
            [str(d) for d in dirs], include_defaults=False)}
        assert "remote-skill" in names

    @pytest.mark.parametrize("copy_cache", [False, True], ids=["default-cache", "copy-cache"])
    def test_refreshes_catalog_in_a_running_agent(self, tmp_path, isolated_skill_cache, copy_cache, request):
        from praisonaiagents import Agent, SkillsConfig
        from praisonaiagents.skills import discovery
        from praisonaiagents.skills.remote import GitRemoteSkillSource, fetch_remote_skill_dirs

        if copy_cache:
            request.getfixturevalue("without_symlinks")
        repo = _make_git_repo(tmp_path, "portable-skill")
        collection = repo / "skills"
        collection.mkdir()
        (repo / "portable-skill").rename(collection / "portable-skill")
        _make_skill(collection / "second-skill", "second-skill")
        (collection / "second-skill" / "SKILL.md").rename(collection / "second-skill" / "skill.md")
        _git(["add", "-A"], repo)
        _git(["commit", "-m", "add skills catalog"], repo)

        cache = isolated_skill_cache
        expected = {"portable-skill", "second-skill"}
        source = GitRemoteSkillSource(_bundle(repo))
        dirs = fetch_remote_skill_dirs([source], cache_dir=cache)
        assert {s.name for s in discovery.discover_skills(dirs, include_defaults=False)} == expected
        agent = Agent(instructions="Use a skill", skills=SkillsConfig(auto_discover=True))
        assert "portable-skill" in agent.get_skills_prompt()
        manager = agent.skill_manager

        replaced = collection / "portable-skill" / "SKILL.md"
        replaced.write_text(
            "---\nname: replacement-skill\ndescription: A different skill\n"
            "user-invocable: false\n---\n\n# replacement-skill\n"
        )
        _make_skill(collection / "new-skill", "new-skill")
        _git(["add", "-A"], repo)
        _git(["commit", "-m", "replace a catalog skill"], repo)
        _bundle(repo)
        after_refresh = {"second-skill", "new-skill", "replacement-skill"}
        assert {s.name for s in discovery.discover_skills(sources=[source])} == after_refresh
        assert manager.get_instructions("second-skill") == "# second-skill"
        assert manager.invoke("portable-skill") is None

        changes = manager.reload()
        assert changes["added"] == ["new-skill", "replacement-skill"]
        assert changes["removed"] == ["portable-skill"]
        assert agent.skill_manager is manager
        assert "<name>portable-skill</name>" not in agent.get_skills_prompt()
        assert "<name>new-skill</name>" in agent.get_skills_prompt()
        assert manager.invoke("replacement-skill") is None
        assert manager.patch_skill("new-skill", "A remote skill", "Locally refined skill", propose=False)["success"]
        assert "Locally refined skill" in agent.get_skills_prompt()
        assert manager.get_instructions("new-skill") == "# new-skill"
        assert manager.rollback_skill("new-skill")["success"]
        assert "Locally refined skill" not in agent.get_skills_prompt()
        assert manager.get_instructions("new-skill") == "# new-skill"

        manifest = collection / "second-skill" / "skill.md"
        assert manager.get_instructions("second-skill") == "# second-skill"
        manifest.write_text(manifest.read_text() + "\nUpdated instructions.\n")
        _git(["commit", "-am", "update catalog instructions"], repo)
        _bundle(repo)
        assert {s.name for s in discovery.discover_skills(sources=[source])} == after_refresh
        assert manager.get_instructions("second-skill") == "# second-skill"
        assert "second-skill" in manager.reload()["changed"]
        assert "Updated instructions." in manager.get_instructions("second-skill")
        Path(source.url).unlink()
        assert {s.name for s in discovery.discover_skills(sources=[source])} == after_refresh
        assert {s.name for s in discovery.discover_skills()} == after_refresh

    @pytest.mark.skipif(os.name == "nt", reason="Git may check out symlinks as plain files on Windows")
    @pytest.mark.parametrize("linked_directory", [False, True], ids=["direct", "linked-directory"])
    def test_catalog_link_validation_preserves_last_good_snapshot(self, tmp_path, isolated_skill_cache, linked_directory):
        from praisonaiagents.skills.discovery import discover_skills
        from praisonaiagents.skills.remote import GitRemoteSkillSource

        repo = _make_git_repo(tmp_path, "portable-skill")
        catalog = repo / "skills"
        catalog.mkdir()
        skill = catalog / "portable-skill"
        (repo / "portable-skill").rename(skill)
        _git(["add", "-A"], repo)
        _git(["commit", "-m", "add skill catalog"], repo)
        source = GitRemoteSkillSource(_bundle(repo))
        assert [s.name for s in discover_skills(sources=[source])] == ["portable-skill"]
        base = source._cache_base(isolated_skill_cache)
        snapshot, = (path for _, path in source._snapshots(base))

        if linked_directory:
            shared = repo / "shared"
            skill.rename(shared)
            skill.symlink_to("../shared", target_is_directory=True)
            skill = shared
        manifest = skill / "SKILL.md"
        manifest.unlink()
        manifest.symlink_to(tmp_path / "external.md")
        _git(["add", "-A"], repo)
        _git(["commit", "-m", "change catalog manifest"], repo)
        _bundle(repo)

        assert [s.name for s in discover_skills(sources=[source])] == ["portable-skill"]
        assert [path for _, path in source._snapshots(base)] == [snapshot]

    def test_offline_fallback_to_cache(self, tmp_path):
        from praisonaiagents.skills.remote import GitRemoteSkillSource

        repo = _make_git_repo(tmp_path, "cached-skill")
        cache = tmp_path / "cache"

        source = GitRemoteSkillSource(_bundle(repo))
        first = source.fetch(cache)
        assert first

        # Break the remote, then fetch again -> should return cached copy.
        Path(source.url).unlink()
        second = source.fetch(cache)
        assert second, "offline fetch should fall back to last-good cache"
        # The cached skill is still discoverable.
        current = second[0]
        assert (current / "cached-skill" / "SKILL.md").exists()

    def test_version_update_atomic_swap(self, tmp_path):
        from praisonaiagents.skills.remote import GitRemoteSkillSource

        repo = _make_git_repo(tmp_path, "v1-skill")
        cache = tmp_path / "cache"
        source = GitRemoteSkillSource(_bundle(repo))

        first = source.fetch(cache)
        assert (first[0] / "v1-skill" / "SKILL.md").exists()

        # Add a new skill and commit -> new version.
        _make_skill(repo / "v2-skill", "v2-skill")
        _git(["add", "-A"], repo)
        _git(["commit", "-m", "add v2"], repo)
        _bundle(repo)

        second = source.fetch(cache)
        current = second[0]
        assert (current / "v1-skill" / "SKILL.md").exists()
        assert (current / "v2-skill" / "SKILL.md").exists()

    def test_missing_source_returns_empty_when_no_cache(self, tmp_path):
        from praisonaiagents.skills.remote import GitRemoteSkillSource

        source = GitRemoteSkillSource(str(tmp_path / "missing"))
        dirs = source.fetch(tmp_path / "cache")
        assert dirs == []


@pytest.fixture
def without_symlinks(monkeypatch):
    def denied(*args, **kwargs):
        raise OSError("Windows symlink privilege unavailable")

    monkeypatch.setattr(Path, "symlink_to", denied)


class TestCurrentPointer:
    def test_repeat_sync_replaces_existing_copy(
        self, tmp_path, without_symlinks, monkeypatch, caplog,
    ):
        from praisonaiagents.skills.remote import GitRemoteSkillSource

        repo = _make_git_repo(tmp_path, "cached-skill")
        cache = tmp_path / "cache"
        source = GitRemoteSkillSource(_bundle(repo))
        current, = source.fetch(cache)
        skill = current / "cached-skill" / "SKILL.md"
        expected = skill.read_bytes()
        skill.unlink()
        (current / "stale").touch()
        rmtree = shutil.rmtree

        def fail_live_delete(path, *args, **kwargs):
            if Path(path) == current and kwargs.get("ignore_errors"):
                return
            if Path(path) == current:
                raise PermissionError("Cannot delete the live cache")
            return rmtree(path, *args, **kwargs)

        monkeypatch.setattr(shutil, "rmtree", fail_live_delete)
        assert source.fetch(cache) == [current]
        assert skill.read_bytes() == expected
        assert not (current / "stale").exists()
        assert "Remote skill sync error" not in caplog.text

    def test_concurrent_syncs_share_one_snapshot(self, tmp_path, without_symlinks, caplog):
        from praisonaiagents.skills.remote import GitRemoteSkillSource

        repo = _make_git_repo(tmp_path, "cached-skill")
        cache = tmp_path / "cache"
        source = GitRemoteSkillSource(_bundle(repo))
        with ThreadPoolExecutor(max_workers=2) as executor:
            first, second = executor.map(source.fetch, [cache, cache])

        current = source._cache_base(cache) / "current"
        assert first == second == [current]
        assert (current / "cached-skill" / "SKILL.md").is_file()
        assert len(list(source._snapshots(current.parent))) == 1
        assert "Remote skill sync error" not in caplog.text

    def test_concurrent_sync_cannot_publish_an_older_checkout(
        self, tmp_path, without_symlinks, monkeypatch,
    ):
        from praisonaiagents.skills import remote

        old_checkout_ready = Event()
        finish_old_checkout = Event()
        source = remote.GitRemoteSkillSource("https://example.invalid/skills")
        cache = tmp_path / "cache"

        def git(command, **kwargs):
            if command[1] == "clone":
                destination = Path(command[-1])
                version = "b" if old_checkout_ready.is_set() else "a"
                _make_skill(destination, version)
                (destination / "revision").write_text(version * 40)
                if version == "a":
                    old_checkout_ready.set()
                    assert finish_old_checkout.wait(5)
                return subprocess.CompletedProcess(command, 0, "", "")
            revision = (Path(command[2]) / "revision").read_text()
            return subprocess.CompletedProcess(command, 0, revision, "")

        monkeypatch.setattr(remote.subprocess, "run", git)
        with ThreadPoolExecutor(max_workers=2) as executor:
            older = executor.submit(source.fetch, cache)
            try:
                assert old_checkout_ready.wait(5)
                newer = executor.submit(source.fetch, cache)
                # A concurrent checkout would finish first and let the old one
                # overwrite it. A serialized checkout waits for the first one.
                with suppress(TimeoutError):
                    newer.result(timeout=0.5)
            finally:
                finish_old_checkout.set()
            older.result(timeout=5)
            newer.result(timeout=5)

        current, = source._last_good(cache)
        assert (current / "revision").read_text() == "b" * 40

    def test_partial_copy_keeps_current_and_allows_retry(
        self, tmp_path, without_symlinks, monkeypatch,
    ):
        from praisonaiagents.skills.remote import GitRemoteSkillSource

        repo = _make_git_repo(tmp_path, "old-skill")
        cache = tmp_path / "cache"
        source = GitRemoteSkillSource(_bundle(repo))
        current, = source.fetch(cache)
        _git(["rm", "-r", "old-skill"], repo)
        _make_skill(repo / "new-skill", "new-skill")
        _git(["add", "-A"], repo)
        _git(["commit", "-m", "replace skill"], repo)
        _bundle(repo)

        def interrupted_copy(src, dst, *args, **kwargs):
            Path(dst).mkdir()
            (Path(dst) / "partial").touch()
            raise OSError("Copy interrupted")

        with monkeypatch.context() as patch:
            patch.setattr(shutil, "copytree", interrupted_copy)
            assert source.fetch(cache) == [current]
            assert (current / "old-skill" / "SKILL.md").is_file()
            assert not (current / "partial").exists()

        assert source.fetch(cache) == [current]
        assert (current / "new-skill" / "SKILL.md").is_file()
        assert not (current / "old-skill").exists()

    def test_failed_publish_restores_previous_current(
        self, tmp_path, without_symlinks, monkeypatch,
    ):
        from praisonaiagents.skills import remote

        source = remote.GitRemoteSkillSource("unused")
        current = tmp_path / "current"
        version = tmp_path / ("a" * 16)
        _make_skill(current / "old-skill", "old-skill")
        _make_skill(version / "new-skill", "new-skill")
        replace = remote.os.replace

        def fail_publish(src, dst):
            if Path(dst) == current and Path(src).name == "current":
                raise PermissionError("Publish failed")
            return replace(src, dst)

        monkeypatch.setattr(remote.os, "replace", fail_publish)
        with pytest.raises(PermissionError, match="Publish failed"):
            source._point_current(current, version)
        assert (current / "old-skill" / "SKILL.md").is_file()
        assert not (current / "new-skill").exists()

    def test_failed_rollback_preserves_cache_for_retry(
        self, tmp_path, without_symlinks, monkeypatch,
    ):
        from praisonaiagents.skills import remote

        repo = _make_git_repo(tmp_path, "new-skill")
        cache = tmp_path / "cache"
        source = remote.GitRemoteSkillSource(_bundle(repo))
        current = source._cache_base(cache) / "current"
        _make_skill(current / "old-skill", "old-skill")
        replace = remote.os.replace

        def fail_writes_to_current(src, dst):
            if Path(dst) == current:
                raise PermissionError("Cannot write current")
            return replace(src, dst)

        with monkeypatch.context() as patch:
            patch.setattr(remote.os, "replace", fail_writes_to_current)
            fallback, = source.fetch(cache)
            assert (fallback / "old-skill" / "SKILL.md").is_file()
            assert not current.exists()

        assert source.fetch(cache) == [current]
        assert (current / "new-skill" / "SKILL.md").is_file()
        assert not fallback.exists()

    def test_sync_cleans_abandoned_snapshot_staging(self, tmp_path, without_symlinks):
        from praisonaiagents.skills.remote import GitRemoteSkillSource

        repo = _make_git_repo(tmp_path, "new-skill")
        cache = tmp_path / "cache"
        source = GitRemoteSkillSource(_bundle(repo))
        base = source._cache_base(cache)
        abandoned = base / ".snapshot-abandoned"
        _make_skill(abandoned / ("a" * 16) / "partial-skill", "partial-skill")

        current, = source.fetch(cache)
        assert (current / "new-skill" / "SKILL.md").is_file()
        assert not abandoned.exists()

    def test_offline_fetch_recovers_from_hollow_current(self, tmp_path):
        from praisonaiagents.skills.remote import GitRemoteSkillSource

        source = GitRemoteSkillSource(str(tmp_path / "missing"))
        cache = tmp_path / "cache"
        base = source._cache_base(cache)
        (base / "current" / ".git").mkdir(parents=True)
        older = base / ("b" * 16)
        version = base / ("a" * 16)
        empty = base / ("c" * 16)
        _make_skill(older / "old-skill", "old-skill")
        _make_skill(version / "offline-skill", "offline-skill")
        empty.mkdir()
        os.utime(older, (1_700_000_000, 1_700_000_000))
        os.utime(version, (1_700_000_001, 1_700_000_001))
        os.utime(empty, (1_700_000_002, 1_700_000_002))
        _make_skill(base / ".snapshot-abandoned" / "partial", "partial")

        assert source.fetch(cache) == [version]

    @pytest.mark.skipif(sys.platform != "win32", reason="Windows junctions")
    def test_repoint_junction_leaves_its_target_intact(
        self, tmp_path, without_symlinks, caplog,
    ):
        from _winapi import CreateJunction

        from praisonaiagents.skills.remote import GitRemoteSkillSource

        source = GitRemoteSkillSource("unused")
        current = tmp_path / "current"
        previous = tmp_path / ("a" * 16)
        version = tmp_path / ("b" * 16)
        _make_skill(previous / "old-skill", "old-skill")
        _make_skill(version / "new-skill", "new-skill")
        try:
            CreateJunction(str(previous), str(current))
        except PermissionError:
            pytest.skip("This Windows environment does not allow creating junctions")

        with caplog.at_level("DEBUG"):
            source._point_current(current, previous)
        assert current.resolve() == previous.resolve()
        assert "repoint skipped" in caplog.text
        source._point_current(current, version)
        assert (previous / "old-skill" / "SKILL.md").is_file()
        assert (current / "new-skill" / "SKILL.md").is_file()
        assert not (current / "old-skill").exists()


class TestRootLevelSkillRepo:
    def test_root_skill_discovered_exactly_once(self, tmp_path):
        """A repo with SKILL.md at its root must not be counted twice.

        Regression: the fetched ``current`` alias lives next to its versioned
        cache dir; returning the parent would surface both and double-count.
        """
        from praisonaiagents.skills.remote import (
            GitRemoteSkillSource,
            fetch_remote_skill_dirs,
        )
        from praisonaiagents.skills.discovery import discover_skills

        repo = _make_root_skill_git_repo(tmp_path, "root-skill")
        cache = tmp_path / "cache"

        dirs = fetch_remote_skill_dirs([_bundle(repo)], cache_dir=cache)
        assert dirs, "expected the root-level skill dir to be returned"

        skills = discover_skills(
            [str(d) for d in dirs], include_defaults=False
        )
        names = [s.name for s in skills]
        assert names.count("root-skill") == 1, names


class TestValidatorAppliedToFetched:
    def test_fetched_skills_validate(self, tmp_path):
        from praisonaiagents.skills.remote import fetch_remote_skill_dirs
        from praisonaiagents.skills import validate as validate_skill

        skills_root = tmp_path / "skills"
        _make_skill(skills_root / "good-skill", "good-skill")

        cache = tmp_path / "cache"
        dirs = fetch_remote_skill_dirs([_FakeSource(skills_root)], cache_dir=cache)

        errors = validate_skill(skills_root / "good-skill")
        assert errors == []
        assert skills_root in dirs
