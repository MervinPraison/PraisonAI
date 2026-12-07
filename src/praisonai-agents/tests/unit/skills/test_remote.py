"""Tests for declarative remote skill sources (skills/remote.py)."""

import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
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


class _FakeSource:
    """In-memory source that copies a fixed skill tree into the cache."""

    def __init__(self, skills_root: Path):
        self.skills_root = skills_root
        self.calls = 0

    def fetch(self, cache_dir: Path):
        self.calls += 1
        return [self.skills_root]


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

    def test_strict_fetch_rejects_invalid_ref(self, tmp_path):
        from praisonaiagents.skills.remote import fetch_remote_skill_dirs

        with pytest.raises(ValueError, match="Invalid remote skill source"):
            fetch_remote_skill_dirs([{"url": "file:///example", "ref": 123}], cache_dir=tmp_path, strict=True)

    def test_strict_fetch_checks_each_source(self, tmp_path):
        from praisonaiagents.skills.remote import fetch_remote_skill_dirs

        valid = tmp_path / "valid"
        _make_skill(valid, "valid")
        with pytest.raises(ValueError, match="No usable skills"):
            fetch_remote_skill_dirs(
                [_FakeSource(valid), _FakeSource(tmp_path / "missing")],
                cache_dir=tmp_path / "cache",
                strict=True,
            )


class TestGitRemoteSkillSource:
    def test_fetch_and_discover(self, tmp_path, monkeypatch):
        from praisonaiagents.skills.remote import GitRemoteSkillSource
        from praisonaiagents.skills.discovery import discover_skills

        repo = _make_git_repo(tmp_path, "remote-skill")
        cache = tmp_path / "remote-skills"
        monkeypatch.setattr("praisonaiagents.paths.get_cache_dir", lambda: tmp_path)

        source = GitRemoteSkillSource(repo.as_uri())
        dirs = source.fetch(cache)
        assert dirs, "expected at least one cache dir"

        skills = discover_skills(sources=[repo.as_uri()], include_defaults=False)
        assert [skill.name for skill in skills] == ["remote-skill"]

    def test_offline_fallback_to_cache(self, tmp_path):
        from praisonaiagents.skills.remote import GitRemoteSkillSource

        repo = _make_git_repo(tmp_path, "cached-skill")
        cache = tmp_path / "cache"

        source = GitRemoteSkillSource(repo.as_uri())
        first = source.fetch(cache)
        assert first

        # Break the remote, then fetch again -> should return cached copy.
        shutil.rmtree(repo)
        broken = GitRemoteSkillSource(repo.as_uri())
        second = broken.fetch(cache)
        assert second, "offline fetch should fall back to last-good cache"
        # The cached skill is still discoverable.
        current = second[0]
        assert (current / "cached-skill" / "SKILL.md").exists()

    def test_version_update_atomic_swap(self, tmp_path):
        from praisonaiagents.skills.remote import GitRemoteSkillSource

        repo = _make_git_repo(tmp_path, "v1-skill")
        cache = tmp_path / "cache"
        source = GitRemoteSkillSource(repo.as_uri())

        first = source.fetch(cache)
        assert (first[0] / "v1-skill" / "SKILL.md").exists()

        # Add a new skill and commit -> new version.
        _make_skill(repo / "v2-skill", "v2-skill")
        _git(["add", "-A"], repo)
        _git(["commit", "-m", "add v2"], repo)

        second = source.fetch(cache)
        current = second[0]
        assert (current / "v1-skill" / "SKILL.md").exists()
        assert (current / "v2-skill" / "SKILL.md").exists()

    def test_missing_source_returns_empty_when_no_cache(self, tmp_path):
        from praisonaiagents.skills.remote import GitRemoteSkillSource

        source = GitRemoteSkillSource((tmp_path / "missing.git").as_uri())
        dirs = source.fetch(tmp_path / "cache")
        assert dirs == []

    def test_exact_pin_with_collection_layout(self, tmp_path, monkeypatch):
        from praisonaiagents.skills.discovery import discover_skills
        from praisonaiagents.skills.remote import GitRemoteSkillSource

        repo = _make_git_repo(tmp_path, "legacy")
        (repo / "legacy").rename(repo / "legacy-folder")
        _make_skill(repo / "skills" / "portable", "portable")
        _git(["add", "-A"], repo)
        _git(["commit", "-m", "add collection"], repo)
        revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        _make_skill(repo / "extra", "extra")
        _git(["add", "-A"], repo)
        _git(["commit", "-m", "advance default branch"], repo)
        cache = tmp_path / "remote-skills"
        monkeypatch.setattr("praisonaiagents.skills.discovery.get_cache_dir", lambda: tmp_path)
        monkeypatch.setattr("praisonaiagents.skills.discovery.get_skills_dir", lambda: tmp_path / "none")
        monkeypatch.chdir(tmp_path)
        source = GitRemoteSkillSource(repo.as_uri(), ref=revision)
        folders = source.refresh(cache)
        assert {skill.name for skill in discover_skills(folders, include_defaults=False)} == {"legacy", "portable"}
        assert {"legacy", "portable"} <= {skill.name for skill in discover_skills()}

    @pytest.mark.parametrize(
        "bad_frontmatter, error",
        [("", "description"), ("description: Valid description\nuse-count: .inf\n", "infinity")],
    )
    def test_invalid_refresh_keeps_previous_cache_and_fails_explicitly(self, tmp_path, bad_frontmatter, error):
        from praisonaiagents.skills.remote import GitRemoteSkillSource, fetch_remote_skill_dirs

        repo = _make_git_repo(tmp_path, "portable")
        cache = tmp_path / "cache"
        source = GitRemoteSkillSource(repo.as_uri())
        first = source.fetch(cache)
        (repo / "portable" / "SKILL.md").write_text(f"---\nname: portable\n{bad_frontmatter}---\nInstructions.\n")
        _git(["add", "-A"], repo)
        _git(["commit", "-m", "invalid candidate"], repo)
        with pytest.raises(ValueError, match=error):
            fetch_remote_skill_dirs([repo.as_uri()], cache_dir=cache, strict=True)
        assert source.fetch(cache) == first
        assert "description:" in (first[0] / "portable" / "SKILL.md").read_text()

    def test_same_source_refresh_waits_before_checkout(self, tmp_path, monkeypatch):
        from praisonaiagents.skills.remote import GitRemoteSkillSource, cached_skill_dir

        repo = _make_git_repo(tmp_path, "older")
        cache = tmp_path / "cache"
        source = GitRemoteSkillSource(repo.as_uri())
        older_checkout = Event()
        release_older = Event()
        newer_checkout = Event()
        checkout = source.checkout

        def checkout_older(target):
            checkout(target)
            older_checkout.set()
            assert release_older.wait(5)

        def checkout_newer(target):
            newer_checkout.set()
            checkout(target)

        newer = GitRemoteSkillSource(repo.as_uri())
        monkeypatch.setattr(source, "checkout", checkout_older)
        monkeypatch.setattr(newer, "checkout", checkout_newer)
        with ThreadPoolExecutor(max_workers=2) as pool:
            older_future = pool.submit(source.refresh, cache)
            try:
                assert older_checkout.wait(5)
                _make_skill(repo / "newer", "newer")
                _git(["add", "-A"], repo)
                _git(["commit", "-m", "new revision"], repo)
                newer_future = pool.submit(newer.refresh, cache)
                assert not newer_checkout.wait(0.25)
            finally:
                release_older.set()
            older_path, = older_future.result(timeout=5)
            newer_path, = newer_future.result(timeout=5)
        assert older_path != newer_path
        assert cached_skill_dir(source._cache_base(cache)) == newer_path

    def test_latest_successful_pin_selects_one_default_revision(self, tmp_path, monkeypatch):
        from praisonaiagents.skills.discovery import discover_skills
        from praisonaiagents.skills.remote import GitRemoteSkillSource

        repo = _make_git_repo(tmp_path, "portable")
        older = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        _make_skill(repo / "new-only", "new-only")
        _git(["add", "-A"], repo)
        _git(["commit", "-m", "add new-only"], repo)
        cache = tmp_path / "remote-skills"
        monkeypatch.setattr("praisonaiagents.skills.discovery.get_cache_dir", lambda: tmp_path)
        monkeypatch.setattr("praisonaiagents.skills.discovery.get_skills_dir", lambda: tmp_path / "none")
        monkeypatch.chdir(tmp_path)

        default = GitRemoteSkillSource(repo.as_uri())
        default.refresh(cache)
        assert "new-only" in {skill.name for skill in discover_skills()}

        pin = GitRemoteSkillSource(repo.as_uri(), ref=older)
        pinned_dir, = pin.refresh(cache)
        skills = {skill.name: skill.path for skill in discover_skills()}
        assert "new-only" not in skills
        assert skills["portable"] == pinned_dir / "portable"

        default.refresh(cache)
        assert "new-only" in {skill.name for skill in discover_skills()}

    def test_failed_pointer_update_preserves_previous_cache(self, tmp_path, monkeypatch):
        from praisonaiagents.skills.remote import GitRemoteSkillSource, cached_skill_dir

        repo = _make_git_repo(tmp_path, "first")
        cache = tmp_path / "cache"
        source = GitRemoteSkillSource(repo.as_uri())
        previous = source.fetch(cache)
        _make_skill(repo / "second", "second")
        _git(["add", "-A"], repo)
        _git(["commit", "-m", "add second skill"], repo)

        def fail_replace(*args):
            raise PermissionError("simulated cache pointer failure")

        with monkeypatch.context() as patch:
            patch.setattr(Path, "replace", fail_replace)
            assert source.fetch(cache) == previous

        refreshed = source.refresh(cache)
        assert refreshed != previous
        assert (refreshed[0] / "second" / "SKILL.md").is_file()
        assert cached_skill_dir(source._cache_base(cache)) == refreshed[0]

    def test_explicit_sources_do_not_use_another_revision_offline(self, tmp_path, monkeypatch):
        from praisonaiagents.skills.discovery import discover_skills
        from praisonaiagents.skills.remote import GitRemoteSkillSource

        repo = _make_git_repo(tmp_path, "portable")
        url = repo.as_uri()
        old = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        cache = tmp_path / "remote-skills"
        monkeypatch.setattr("praisonaiagents.paths.get_cache_dir", lambda: tmp_path)
        monkeypatch.setattr("praisonaiagents.skills.discovery.get_cache_dir", lambda: tmp_path)
        monkeypatch.setattr("praisonaiagents.skills.discovery.get_skills_dir", lambda: tmp_path / "none")
        monkeypatch.chdir(tmp_path)
        pinned, = GitRemoteSkillSource(url, old).refresh(cache)

        _make_skill(repo / "default-only", "default-only")
        _git(["add", "-A"], repo)
        _git(["commit", "-m", "advance default"], repo)
        GitRemoteSkillSource(url).refresh(cache)
        assert "default-only" in {skill.name for skill in discover_skills()}
        shutil.rmtree(repo)

        explicit = {skill.name: skill.path for skill in discover_skills(sources=[{"url": url, "ref": old}])}
        assert "default-only" not in explicit
        assert explicit["portable"] == pinned / "portable"
        missing = {skill.name for skill in discover_skills(sources=[{"url": url, "ref": "unknown"}])}
        assert {"portable", "default-only"}.isdisjoint(missing)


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

        dirs = fetch_remote_skill_dirs([repo.as_uri()], cache_dir=cache)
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
