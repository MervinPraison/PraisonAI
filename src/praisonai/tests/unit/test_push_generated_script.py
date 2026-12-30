"""``push_generated.sh`` commits generated files to a main that other workflows also push to."""

import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]
SCRIPT = REPO_ROOT / ".github" / "scripts" / "push_generated.sh"
WORKFLOWS = ("update-api-md.yml", "update-parity-tracker.yml", "update-docs-parity.yml")


def _git(folder, *args):
    return subprocess.run(["git", *args], cwd=folder, check=True, capture_output=True, text=True).stdout


def _run(folder, *args):
    return subprocess.run(["bash", str(SCRIPT), *args], cwd=folder, capture_output=True, text=True, timeout=60)


@pytest.fixture
def clones(tmp_path, monkeypatch):
    """Two clones of one bare repository, as two workflow runs would have them."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("PUSH_RETRY_SECONDS", "0")
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "test")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "test@example.com")
    _git(tmp_path, "init", "-q", "--bare", "-b", "main", "origin.git")
    first, second = tmp_path / "first", tmp_path / "second"
    _git(tmp_path, "clone", "-q", "origin.git", "first")
    _git(first, "checkout", "-q", "-B", "main")
    for name in ("api.md", "other.md"):
        (first / name).write_text("old\n")
    _git(first, "add", ".")
    _git(first, "commit", "-q", "-m", "start")
    _git(first, "push", "-q", "origin", "main")
    _git(tmp_path, "clone", "-q", "origin.git", "second")
    return first, second


def _push_other(clone, name):
    (clone / name).write_text("from the other run\n")
    _git(clone, "commit", "-q", "-am", f"other {name}")
    _git(clone, "push", "-q", "origin", "main")


def test_it_pushes_onto_a_main_that_has_moved(clones):
    first, second = clones
    _push_other(second, "other.md")
    (first / "api.md").write_text("new\n")
    result = _run(first, "docs: update [skip ci]", "api.md")
    assert result.returncode == 0, result.stdout + result.stderr
    subjects = _git(second.parent / "origin.git", "log", "--format=%s", "main").splitlines()
    assert subjects == ["docs: update [skip ci]", "other other.md", "start"]


def test_it_commits_only_the_named_files(clones):
    first, second = clones
    (first / "api.md").write_text("new\n")
    (first / "other.md").write_text("not asked for\n")
    assert _run(first, "docs: update", "api.md").returncode == 0
    _git(second, "pull", "-q", "origin", "main")
    assert (second / "api.md").read_text() == "new\n"
    assert (second / "other.md").read_text() == "old\n"


def test_nothing_changed_is_a_success_without_a_commit(clones):
    first, _ = clones
    assert _run(first, "docs: update", "api.md").returncode == 0
    assert _git(first, "log", "--format=%s").splitlines() == ["start"]


def test_a_conflict_ends_in_a_failure(clones):
    first, second = clones
    _push_other(second, "api.md")
    (first / "api.md").write_text("new\n")
    result = _run(first, "docs: update", "api.md")
    assert result.returncode == 1
    assert "Push attempt 5 failed" in result.stdout


def test_a_call_without_files_is_refused(clones):
    assert _run(clones[0], "docs: update").returncode == 2


@pytest.mark.parametrize("name", WORKFLOWS)
def test_the_workflows_use_the_script_and_do_not_overlap(name):
    yaml = pytest.importorskip("yaml")
    workflow = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8"))
    assert workflow["concurrency"] == {"group": name.removesuffix(".yml"), "cancel-in-progress": False}
    commands = "\n".join(step.get("run", "") for job in workflow["jobs"].values() for step in job["steps"])
    assert '.github/scripts/push_generated.sh "docs: ' in commands and "[skip ci]" in commands
