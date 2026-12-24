"""Workspace instructions are opt-in and ride the existing append channel."""

from __future__ import annotations

import os
from datetime import datetime

import pytest

from praisonai_code.integration import context_files
from praisonai_code.integration.context_files import (
    build_workspace_instructions_block,
    resolve_workspace_instruction_flags,
    workspace_instructions_block,
)

WHEN = datetime(2026, 12, 9, 10, 30)


@pytest.fixture(autouse=True)
def _clear_env(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.delenv(context_files.APPEND_SYSTEM_PROMPT_ENV, raising=False)
    monkeypatch.setenv(context_files.APPEND_SYSTEM_PROMPT_ENV, "")
    monkeypatch.delenv(context_files.WORKSPACE_INSTRUCTIONS_ENV, raising=False)
    monkeypatch.delenv(context_files.GIT_STATUS_ENV, raising=False)


def test_default_is_empty_so_the_prompt_is_unchanged():
    assert workspace_instructions_block() == ""


def test_workspace_block_reports_the_directory_and_never_runs_git(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("git must not run unless --git-status is set")

    monkeypatch.setattr(context_files, "_git_summary", fail)

    block = workspace_instructions_block(
        True, False, cwd="/work/project", now=WHEN, system="Darwin", machine="arm64"
    )

    assert "<workspace>" in block and "</workspace>" in block
    assert "Date: 2026-12-09" in block
    assert "Working directory: /work/project" in block
    assert "Platform: Darwin (arm64)" in block
    assert "Git:" not in block


def test_git_status_is_a_separate_opt_in(monkeypatch):
    monkeypatch.setattr(context_files, "_git_summary", lambda cwd: "main (1 changed file)")

    block = workspace_instructions_block(
        True, True, cwd="/work/project", now=WHEN, system="Linux", machine="x86_64"
    )

    assert "Git: main (1 changed file)" in block
    assert "Working directory: /work/project" in block


def test_git_status_alone_still_produces_a_block():
    block = workspace_instructions_block(
        False, True, cwd="/work/project", now=WHEN, system="Linux", machine="x86_64"
    )
    assert "Working directory: /work/project" in block


def test_flags_default_off_and_env_opt_ins(monkeypatch):
    assert resolve_workspace_instruction_flags() == (False, False)

    monkeypatch.setenv(context_files.WORKSPACE_INSTRUCTIONS_ENV, "1")
    assert resolve_workspace_instruction_flags() == (True, False)
    assert "Working directory:" in workspace_instructions_block()

    monkeypatch.setenv(context_files.GIT_STATUS_ENV, "true")
    assert resolve_workspace_instruction_flags() == (True, True)


def test_git_status_flag_implies_the_workspace_block():
    assert resolve_workspace_instruction_flags(False, True) == (True, True)


def test_directory_text_is_escaped():
    block = build_workspace_instructions_block(
        cwd="/work/<script>&", now=WHEN, system="Darwin", machine="arm64"
    )
    assert "&lt;script&gt;&amp;" in block


def test_appends_to_the_existing_append_prompt(monkeypatch):
    from praisonai_code.integration.context_files import append_workspace_instructions

    def fail(*args, **kwargs):
        raise AssertionError("git must not run for the workspace-only block")

    monkeypatch.setattr(context_files, "_git_summary", fail)

    assert append_workspace_instructions("existing", cwd="/work", now=WHEN) == "existing"
    merged = append_workspace_instructions(
        "existing", True, False, cwd="/work/project", now=WHEN, system="Linux", machine="x86_64"
    )
    assert merged.startswith("existing\n\n<workspace>")
    assert append_workspace_instructions(None, True, False, cwd="/work", now=WHEN).startswith("<workspace>")


def test_export_uses_the_append_prompt_variable(monkeypatch):
    from praisonai_code.integration.context_files import export_workspace_instructions

    monkeypatch.setenv(context_files.APPEND_SYSTEM_PROMPT_ENV, "existing")
    assert export_workspace_instructions("existing") == "existing"
    assert os.environ[context_files.APPEND_SYSTEM_PROMPT_ENV] == "existing"

    merged = export_workspace_instructions(
        "existing", True, False, cwd="/work", now=WHEN, system="Linux", machine="x86_64"
    )
    assert merged.startswith("existing\n\n<workspace>")
    assert os.environ[context_files.APPEND_SYSTEM_PROMPT_ENV] == merged


def test_export_keeps_a_literal_workspace_block_when_disabled(monkeypatch):
    from praisonai_code.integration.context_files import export_workspace_instructions

    prompt = "Before <workspace>keep this</workspace> after"
    assert export_workspace_instructions(prompt) == prompt
    assert os.environ[context_files.APPEND_SYSTEM_PROMPT_ENV] == prompt


def test_export_reports_the_selected_workspace(monkeypatch):
    from praisonai_code.integration.context_files import export_workspace_instructions

    merged = export_workspace_instructions(
        "existing", True, False, cwd="/selected/worktree", now=WHEN, system="Linux", machine="x86_64"
    )
    assert "Working directory: /selected/worktree" in merged


def test_export_does_not_leave_stale_blocks_between_calls(monkeypatch):
    from praisonai_code.integration.context_files import export_workspace_instructions

    monkeypatch.setenv(
        context_files.APPEND_SYSTEM_PROMPT_ENV,
        "existing\n\n<workspace>old facts</workspace>",
    )

    off = export_workspace_instructions("existing")
    assert off == "existing"
    assert os.environ[context_files.APPEND_SYSTEM_PROMPT_ENV] == "existing"

    first = export_workspace_instructions(
        "existing", True, False, cwd="/one", now=WHEN, system="Linux", machine="x86_64"
    )
    second = export_workspace_instructions(
        "existing", True, False, cwd="/two", now=WHEN, system="Linux", machine="x86_64"
    )
    assert first.count("<workspace>") == 1
    assert second.count("<workspace>") == 1
    assert "Working directory: /one" not in second
    assert "Working directory: /two" in second


def test_git_output_survives_undecodable_text(monkeypatch):
    import subprocess

    def fail(*args, **kwargs):
        raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")

    monkeypatch.setattr(subprocess, "run", fail)
    assert context_files._git_output("/work", ["status"]) is None

@pytest.mark.parametrize("fail", [False, True])
def test_run_uses_selected_worktree_once_and_restores_prompt(tmp_path, monkeypatch, fail):
    from contextlib import contextmanager
    from typer.testing import CliRunner
    from praisonai_code.cli.commands import run

    selected = tmp_path / "isolated"
    selected.mkdir()
    seen = []
    lookups = []
    monkeypatch.setenv(context_files.APPEND_SYSTEM_PROMPT_ENV, "caller text")
    monkeypatch.setattr(context_files, "_git_summary", lambda cwd: lookups.append(cwd) or "main")
    monkeypatch.setattr("praisonai_code.llm.credentials.ensure_configured_or_onboard",
                        lambda *args, **kwargs: "gpt-4o-mini")

    @contextmanager
    def isolate(enabled, name, **kwargs):
        assert enabled
        with monkeypatch.context() as patch:
            patch.chdir(selected)
            yield str(selected)

    def capture(*args, **kwargs):
        seen.append((kwargs["append_system_prompt"], os.environ[context_files.APPEND_SYSTEM_PROMPT_ENV]))
        if fail:
            raise RuntimeError("test failure")

    monkeypatch.setattr(run, "_worktree_isolation", isolate)
    monkeypatch.setattr(run, "_run_prompt", capture)
    result = CliRunner().invoke(run.app, ["--worktree", "--git-status", "--model", "gpt-4o-mini", "test"])
    assert bool(result.exit_code) == fail, result.exception
    assert len(seen) == 1
    prompt, exported = seen[0]
    assert prompt == exported
    assert f"Working directory: {selected}" in prompt
    assert lookups == [str(selected)]
    assert os.environ[context_files.APPEND_SYSTEM_PROMPT_ENV] == "caller text"
