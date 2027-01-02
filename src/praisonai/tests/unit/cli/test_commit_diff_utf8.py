"""Regression test for legacy commit diffs containing UTF-8 text.

Forces unencoded text subprocess calls to decode as cp1252, as Windows does.
"""

from __future__ import annotations

import shutil
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import praisonaiagents
import pytest
from praisonai.cli.legacy import subcommand_handlers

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


def test_commit_prompt_contains_utf8_emoji(
    tmp_path, monkeypatch, simulate_cp1252_locale
):
    """The commit prompt carries staged emoji text to the model."""
    if not shutil.which("git"):
        pytest.skip("git is not installed")
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args):
        subprocess.run(GIT + list(args), cwd=repo, check=True, capture_output=True)

    git("init")
    (repo / "note.txt").write_text("old\n", encoding="utf-8")
    git("add", "note.txt")
    git("commit", "-m", "initial")
    (repo / "note.txt").write_text("값 ✅ 🚀\n", encoding="utf-8")
    git("add", "note.txt")
    monkeypatch.chdir(repo)

    agent = Mock()
    agent.return_value.chat.return_value = "fix: update note"
    monkeypatch.setitem(praisonaiagents.__dict__, "Agent", agent)
    monkeypatch.setattr("builtins.input", lambda _: "n")
    context = SimpleNamespace(
        args=SimpleNamespace(llm=None),
        _check_sensitive_content=Mock(return_value=[]),
    )
    subcommand_handlers.handle_commit_command(context, [])

    prompt = agent.return_value.chat.call_args.args[0]
    assert "값 ✅ 🚀" in prompt
