"""Workspace facts are opt-in and ride the existing append-prompt channel."""

from __future__ import annotations

import os
import shutil
import subprocess
from contextlib import contextmanager

import pytest
import typer
from typer.testing import CliRunner

from praisonai_code.cli.commands import chat, code, run
from praisonai_code.cli.utils.append_prompt import ENV_VAR
from praisonai_code.integration import workspace_facts
from praisonai_code.integration.workspace_facts import (
    GIT_STATUS_ENV,
    WORKSPACE_INSTRUCTIONS_ENV,
    build_workspace_block,
    scope_workspace_prompt,
)


class _Ctx:
    """The one part of a Click context the scope function uses."""

    def __init__(self):
        self.closers = []

    def call_on_close(self, fn):
        self.closers.append(fn)


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    for name in (ENV_VAR, WORKSPACE_INSTRUCTIONS_ENV, GIT_STATUS_ENV, "PRAISONAI_WORKSPACE",
                 "PRAISONAI_CODE_MODE", "PRAISON_APPROVAL_MODE"):
        # setenv first so a value the command writes is undone afterwards.
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)


# --------------------------------------------------------------------------
# The block
# --------------------------------------------------------------------------

def test_block_reports_the_directory_and_never_runs_git(monkeypatch, tmp_path):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("git must not run"))
    lines = build_workspace_block(str(tmp_path)).splitlines()
    assert lines[0] == "<workspace>" and lines[-1] == "</workspace>"
    assert [line.split(":")[0] for line in lines[1:-1]] == ["Date", "Working directory", "Platform"]
    assert f"Working directory: {tmp_path}" in lines


def test_directory_is_absolute_and_escaped(monkeypatch, tmp_path):
    odd = tmp_path / "<script>&'"
    odd.mkdir()
    block = build_workspace_block("<script>&'")
    assert f"Working directory: {tmp_path}{os.sep}&lt;script&gt;&amp;'" in block


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_git_summary_describes_the_named_repository(monkeypatch, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args):
        subprocess.run(
            ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
            check=True, capture_output=True,
        )

    git("init", "-q", "-b", "topic")
    (repo / "a.txt").write_text("one")
    git("add", "a.txt")
    git("commit", "-q", "-m", "first")
    assert "Git: repo (branch topic)" in build_workspace_block(str(repo), include_git=True)

    (repo / "a.txt").write_text("two")
    (repo / "b.txt").write_text("new")
    # A GIT_DIR inherited from a hook must not redirect the lookup.
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "elsewhere"))
    block = build_workspace_block(str(repo), include_git=True)
    assert "Git: repo (branch topic, 1 modified, 1 untracked)" in block
    monkeypatch.delenv("GIT_DIR")

    git("checkout", "-q", "--detach")
    assert "Git: repo (detached HEAD" in build_workspace_block(str(repo), include_git=True)


@pytest.mark.parametrize("error", [FileNotFoundError("git"), subprocess.TimeoutExpired("git", 1)])
def test_unavailable_git_only_drops_the_git_line(monkeypatch, error):
    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(subprocess, "run", fail)
    block = build_workspace_block(include_git=True)
    assert "Working directory:" in block and "Git:" not in block


# --------------------------------------------------------------------------
# The scope
# --------------------------------------------------------------------------

def test_off_by_default_leaves_prompt_and_environment_alone(monkeypatch):
    prompt = "Before <workspace>keep this</workspace> after"
    monkeypatch.setenv(ENV_VAR, prompt)
    ctx = _Ctx()
    assert scope_workspace_prompt(ctx, prompt) == prompt
    assert os.environ[ENV_VAR] == prompt
    assert ctx.closers == []


def test_embedded_call_without_a_click_context_is_a_no_op():
    # Typer's unresolved OptionInfo defaults are truthy.
    assert scope_workspace_prompt(None, None, typer.Option(False), typer.Option(False)) is None
    assert ENV_VAR not in os.environ


@pytest.mark.parametrize("flags, env, has_git", [
    ((True, False), {}, False),
    ((False, True), {}, True),
    ((False, False), {WORKSPACE_INSTRUCTIONS_ENV: "1"}, False),
    ((False, False), {GIT_STATUS_ENV: "true"}, True),
])
def test_each_switch_opts_in_and_close_restores(monkeypatch, flags, env, has_git):
    monkeypatch.setattr(workspace_facts, "_git_summary", lambda cwd: "repo (branch main)")
    monkeypatch.setenv(ENV_VAR, "existing")
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    ctx = _Ctx()
    merged = scope_workspace_prompt(ctx, "existing", *flags)
    assert merged.startswith("existing\n\n<workspace>")
    assert ("Git:" in merged) is has_git
    assert os.environ[ENV_VAR] == merged
    for close in ctx.closers:
        close()
    assert os.environ[ENV_VAR] == "existing"


# --------------------------------------------------------------------------
# The commands
# --------------------------------------------------------------------------

def _app(fn):
    app = typer.Typer()
    app.command()(fn)
    return app


@pytest.fixture
def tui_env(monkeypatch):
    """What the append variable holds when `chat`/`code` start a session."""
    seen = []

    class TUI:
        execution_failed = False

        def __init__(self, config=None):
            seen.append(os.environ.get(ENV_VAR))

        def run_single(self, prompt):
            return ""

    monkeypatch.setattr("praisonai_code.cli.interactive.async_tui.AsyncTUI", TUI)
    monkeypatch.setattr("praisonai_code._wrapper_bridge.wrapper_available", lambda: False)
    monkeypatch.setattr("praisonai_code.llm.credentials.ensure_configured_or_onboard",
                        lambda model=None, interactive=True: model)
    return seen


@pytest.mark.parametrize("command", [chat.chat_main, code.code_main])
def test_chat_and_code_report_the_selected_workspace(tmp_path, tui_env, command):
    selected = tmp_path / "selected"
    selected.mkdir()
    result = CliRunner().invoke(
        _app(command), ["hi", "--workspace", "selected", "--workspace-instructions"])
    assert result.exit_code == 0, result.output
    assert len(tui_env) == 1
    assert f"Working directory: {selected}" in tui_env[0]
    assert ENV_VAR not in os.environ


@pytest.mark.parametrize("command", [chat.chat_main, code.code_main])
def test_chat_and_code_add_nothing_by_default(tui_env, command):
    result = CliRunner().invoke(_app(command), ["hi"])
    assert result.exit_code == 0, result.output
    assert tui_env == [None]


def test_code_print_mode_carries_the_block(monkeypatch, tui_env):
    seen = []
    monkeypatch.setattr(code, "_run_print_code", lambda **kwargs: seen.append(os.environ.get(ENV_VAR)))
    result = CliRunner().invoke(_app(code.code_main), ["-p", "hi", "--git-status"])
    assert result.exit_code == 0, result.output
    assert "<workspace>" in seen[0]
    assert ENV_VAR not in os.environ


@pytest.mark.parametrize("fail", [False, True])
def test_run_uses_selected_worktree_once_and_restores_prompt(tmp_path, monkeypatch, fail):
    selected = tmp_path / "isolated"
    selected.mkdir()
    seen = []
    lookups = []
    monkeypatch.setenv(ENV_VAR, "caller text")
    monkeypatch.setattr(workspace_facts, "_git_summary", lambda cwd: lookups.append(cwd) or "main")
    monkeypatch.setattr("praisonai_code.llm.credentials.ensure_configured_or_onboard",
                        lambda *args, **kwargs: "gpt-4o-mini")

    @contextmanager
    def isolate(enabled, name, **kwargs):
        assert enabled
        with monkeypatch.context() as patch:
            patch.chdir(selected)
            yield str(selected)

    def capture(*args, **kwargs):
        seen.append((kwargs["append_system_prompt"], os.environ[ENV_VAR]))
        if fail:
            raise RuntimeError("test failure")

    monkeypatch.setattr(run, "_worktree_isolation", isolate)
    monkeypatch.setattr(run, "_run_prompt", capture)
    result = CliRunner().invoke(run.app, ["--worktree", "--git-status", "--model", "gpt-4o-mini", "test"])
    assert bool(result.exit_code) == fail, result.exception
    assert len(seen) == 1
    prompt, exported = seen[0]
    assert prompt == exported
    assert prompt.count("<workspace>") == 1
    assert f"Working directory: {selected}" in prompt
    assert lookups == [str(selected)]
    assert os.environ[ENV_VAR] == "caller text"


@pytest.mark.parametrize("flags, env", [
    (["--workspace-instructions"], {}),
    (["--git-status"], {}),
    ([], {WORKSPACE_INSTRUCTIONS_ENV: "1"}),
])
def test_run_rejects_attach_instead_of_running_unobserved(monkeypatch, flags, env):
    ran = []
    monkeypatch.setattr(run, "_run_prompt", lambda *args, **kwargs: ran.append(args))
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    result = CliRunner().invoke(run.app, ["--attach", "live", "--no-save", *flags, "test"])
    assert result.exit_code == 1
    assert "--attach cannot be combined" in result.output
    assert ran == []
    assert ENV_VAR not in os.environ
