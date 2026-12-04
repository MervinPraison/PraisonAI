"""Environment grounding: the block, its git summary, and the prompt injection."""

import subprocess
from datetime import datetime

from praisonaiagents import Agent
from praisonaiagents.agent import environment as environment_module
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


def _repo(path, branch="main"):
    path.mkdir()
    _git(str(path), "init", "-q", "-b", branch)
    (path / "tracked.txt").write_text("one\n")
    _git(str(path), "add", "tracked.txt")
    _git(str(path), "commit", "-qm", "init")
    return path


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
    repo = _repo(tmp_path / "repo")
    (repo / "tracked.txt").write_text("two\n")
    (repo / "untracked.txt").write_text("new\n")

    block = build_environment_block(cwd=str(repo), include_git=True)
    git_line = next(line for line in block.splitlines() if line.startswith("Git: "))

    assert git_line == "Git: repo (branch main, 1 modified, 1 untracked)"


def test_block_counts_every_untracked_file(tmp_path):
    repo = _repo(tmp_path / "repo")
    (repo / "newdir").mkdir()
    (repo / "newdir" / "a.txt").write_text("a\n")
    (repo / "newdir" / "b.txt").write_text("b\n")

    block = build_environment_block(cwd=str(repo))

    assert "2 untracked" in block


def test_block_omits_git_outside_a_repository(tmp_path):
    block = build_environment_block(cwd=str(tmp_path), include_git=True)

    assert "<environment>" in block
    assert "Git:" not in block


def test_failed_status_lookup_does_not_look_clean(tmp_path, monkeypatch):
    repo = _repo(tmp_path / "repo")
    real = environment_module._git_output

    def fake(cwd, args):
        if args[0] == "status":
            return None
        return real(cwd, args)

    monkeypatch.setattr(environment_module, "_git_output", fake)
    block = build_environment_block(cwd=str(repo))

    assert "status unavailable" in block
    assert "modified" not in block


def test_block_ignores_repository_overrides_in_the_environment(tmp_path, monkeypatch):
    project = _repo(tmp_path / "project", branch="project-work")
    other = _repo(tmp_path / "other", branch="other-work")
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(other))

    block = build_environment_block(cwd=str(project))

    assert "branch project-work" in block
    assert "other-work" not in block


def test_agent_injects_the_block_only_when_enabled(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    enabled = Agent(
        name="grounded", instructions="test", llm="gpt-4o-mini", environment=True
    )
    disabled = Agent(name="plain", instructions="test", llm="gpt-4o-mini")

    assert "<environment>" in enabled._append_system_prompt_turn_context("base")
    assert "<environment>" not in disabled._append_system_prompt_turn_context("base")


def test_agent_reports_the_configured_workspace(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    project = tmp_path / "project"
    project.mkdir()
    agent = Agent(
        name="grounded",
        instructions="test",
        llm="gpt-4o-mini",
        environment=str(project),
    )

    assert f"Working directory: {project}" in agent._append_system_prompt_turn_context(
        "base"
    )
