"""Environment grounding: the block, its git summary, and the prompt injection."""

import subprocess
from datetime import datetime

from praisonaiagents import Agent
from praisonaiagents.agent.environment import build_environment_block


def _git(cwd, *args):
    subprocess.run(
        ["git", "-C", cwd, *args],
        check=True,
        capture_output=True,
        text=True,
        env={
            "GIT_AUTHOR_NAME": "test",
            "GIT_AUTHOR_EMAIL": "test@example.com",
            "GIT_COMMITTER_NAME": "test",
            "GIT_COMMITTER_EMAIL": "test@example.com",
            "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin",
            "HOME": cwd,
        },
    )


def test_block_reports_date_working_directory_and_platform():
    block = build_environment_block(
        cwd="/work/project",
        now=datetime(2026, 11, 28, 23, 30),
        system="Linux",
        machine="x86_64",
        include_git=False,
    )

    assert block == (
        "<environment>\n"
        "Date: 2026-11-28\n"
        "Working directory: /work/project\n"
        "Platform: Linux (x86_64)\n"
        "</environment>"
    )


def test_block_summarises_a_dirty_repository(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(str(repo), "init", "-q", "-b", "main")
    (repo / "tracked.txt").write_text("one\n")
    _git(str(repo), "add", "tracked.txt")
    _git(str(repo), "commit", "-qm", "init")
    (repo / "tracked.txt").write_text("two\n")
    (repo / "untracked.txt").write_text("new\n")

    block = build_environment_block(cwd=str(repo), include_git=True)
    git_line = next(line for line in block.splitlines() if line.startswith("Git: "))

    assert git_line == "Git: repo (branch main, 1 modified, 1 untracked)"


def test_block_omits_git_outside_a_repository(tmp_path):
    block = build_environment_block(cwd=str(tmp_path), include_git=True)

    assert "<environment>" in block
    assert "Git:" not in block


def test_agent_injects_the_block_only_when_enabled():
    enabled = Agent(
        name="grounded", instructions="test", llm="gpt-4o-mini", environment=True
    )
    disabled = Agent(name="plain", instructions="test", llm="gpt-4o-mini")

    assert "<environment>" in enabled._append_system_prompt_turn_context("base")
    assert "<environment>" not in disabled._append_system_prompt_turn_context("base")
