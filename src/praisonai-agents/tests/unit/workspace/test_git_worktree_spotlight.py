"""Unit test: GitWorktreeAdapter writes .metadata_never_index in the worktrees parent dir."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from praisonaiagents.workspace.adapters.git_worktree import GitWorktreeAdapter


@pytest.mark.skipif(shutil.which("git") is None, reason="Git is required to create a worktree")
def test_git_worktree_marks_parent_no_spotlight_and_keeps_worktree_clean(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    (repo / "README.md").write_text("# hi\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)

    adapter = GitWorktreeAdapter(repo)
    assert adapter.available is True
    run_git = adapter._git

    def check_marker(*args, **kwargs):
        if args[:2] == ("worktree", "add"):
            assert (repo / ".praisonai" / "worktrees" / ".metadata_never_index").is_file()
        return run_git(*args, **kwargs)

    monkeypatch.setattr(adapter, "_git", check_marker)
    wt_path = Path(adapter.create("task-1"))
    assert wt_path.is_dir()
    assert (wt_path.parent / ".metadata_never_index").is_file()
    assert not (wt_path / ".metadata_never_index").exists()

    status = subprocess.run(["git", "status", "--porcelain"], cwd=wt_path, capture_output=True, text=True, check=True)
    assert status.stdout.strip() == ""

    second_adapter = GitWorktreeAdapter(repo)
    second_adapter.create("task-2")
    adapter.remove("task-1")
    assert (wt_path.parent / ".metadata_never_index").is_file()
    second_adapter.remove("task-2")
    status = subprocess.run(["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True, check=True)
    assert status.stdout.strip() == ""

    parent = tmp_path / "worktrees"
    parent.mkdir()
    existing_marker = parent / ".metadata_never_index"
    existing_marker.touch()
    custom_adapter = GitWorktreeAdapter(repo, worktrees_dir=parent)
    custom_adapter.create("custom-task")
    custom_adapter.remove("custom-task")
    assert existing_marker.is_file()

    def fail_git(*args, **kwargs):
        raise subprocess.TimeoutExpired(args, 60)

    monkeypatch.setattr(adapter, "_git", fail_git)
    with pytest.raises(subprocess.TimeoutExpired):
        adapter.create("timeout-task")
    assert not (wt_path.parent / ".metadata_never_index").exists()
