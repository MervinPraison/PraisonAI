"""Regression tests for git output decoding under Windows cp1252.

Forces unencoded text subprocess calls to decode as cp1252, as Windows does.
"""

from __future__ import annotations

import shutil
import subprocess

import pytest
from praisonai_code.cli.features.git_integration import GitManager
from praisonai_code.cli.features.slash_commands import cmd_diff
from praisonai_code.cli.utils.project import get_git_root, resolve_project_identity

GIT = [
    "git",
    "-c",
    "user.name=t",
    "-c",
    "user.email=t@example.com",
    "-c",
    "core.autocrlf=false",
]


@pytest.fixture()
def simulate_cp1252_locale(monkeypatch):
    """Decode unencoded text subprocess output as cp1252, like Windows."""
    real_run = subprocess.run

    def run(*args, **kwargs):
        if (
            kwargs.get("text") or kwargs.get("universal_newlines")
        ) and "encoding" not in kwargs:
            kwargs["encoding"] = "cp1252"
        return real_run(*args, **kwargs)

    monkeypatch.setattr(subprocess, "run", run)


@pytest.fixture()
def git_repo(tmp_path):
    """Create a repository with a modified UTF-8 file."""
    if not shutil.which("git"):
        pytest.skip("git is not installed")
    repo = tmp_path / "프로젝트"
    repo.mkdir()

    def git(*args):
        subprocess.run(GIT + list(args), cwd=repo, check=True, capture_output=True)

    git("init")
    (repo / "note.txt").write_text("old\n", encoding="utf-8")
    git("add", "note.txt")
    git("commit", "-m", "initial")
    (repo / "note.txt").write_text("값 ✅ 🚀\n", encoding="utf-8")
    return repo


def test_git_root_finds_utf8_repository(git_repo, simulate_cp1252_locale):
    """get_git_root and project identity resolve a Korean-named repository."""
    root = get_git_root(str(git_repo))
    assert root.resolve() == git_repo.resolve()
    identity, source = resolve_project_identity(str(git_repo))
    assert identity and source


def test_cmd_diff_shows_utf8_changes(
    git_repo, monkeypatch, capsys, simulate_cp1252_locale
):
    """cmd_diff prints UTF-8 changes instead of reporting a clean tree."""
    monkeypatch.chdir(git_repo)
    cmd_diff(None, "")
    output = capsys.readouterr().out
    assert "값 ✅ 🚀" in output
    assert "No uncommitted changes" not in output


def test_git_manager_diff_keeps_utf8(git_repo, simulate_cp1252_locale):
    """GitManager.get_diff_content returns UTF-8 change text."""
    assert "값 ✅ 🚀" in GitManager(str(git_repo)).get_diff_content()
