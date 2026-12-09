"""Workspace instructions are opt-in and never change the default prompt."""

from __future__ import annotations

from datetime import datetime

import pytest

from praisonai_code.integration import context_files
from praisonai_code.integration.context_files import (
    build_workspace_instructions_block,
    resolve_workspace_instruction_flags,
    wire_workspace_instructions,
)

WHEN = datetime(2026, 12, 9, 10, 30)


@pytest.fixture(autouse=True)
def _clear_env(monkeypatch):
    monkeypatch.delenv(context_files.WORKSPACE_INSTRUCTIONS_ENV, raising=False)
    monkeypatch.delenv(context_files.GIT_STATUS_ENV, raising=False)


def test_default_prompt_is_unchanged():
    config = {"backstory": "You are helpful."}
    assert wire_workspace_instructions(config) == ""
    assert config == {"backstory": "You are helpful."}


def test_workspace_block_reports_the_directory_and_never_runs_git(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("git must not run unless --git-status is set")

    monkeypatch.setattr(context_files, "_git_summary", fail)
    config = {"backstory": "You are helpful."}

    block = wire_workspace_instructions(
        config, workspace="/work/project", enabled=True, now=WHEN, system="Darwin", machine="arm64"
    )

    assert "<workspace>" in block and "</workspace>" in block
    assert "Date: 2026-12-09" in block
    assert "Working directory: /work/project" in block
    assert "Platform: Darwin (arm64)" in block
    assert "Git:" not in block
    assert config["backstory"].startswith("You are helpful.\n\n<workspace>")


def test_git_status_is_a_separate_opt_in(monkeypatch):
    monkeypatch.setattr(context_files, "_git_summary", lambda cwd: "main (1 changed file)")
    config: dict = {}

    block = wire_workspace_instructions(
        config, workspace="/work/project", enabled=True, include_git=True, now=WHEN
    )

    assert "Git: main (1 changed file)" in block
    assert config["backstory"].startswith("<workspace>")


def test_git_status_alone_still_produces_a_block():
    block = build_workspace_instructions_block(
        cwd="/work/project", now=WHEN, system="Linux", machine="x86_64", include_git=False
    )
    assert "Working directory: /work/project" in block


def test_flags_default_off_and_env_opt_ins(monkeypatch):
    assert resolve_workspace_instruction_flags() == (False, False)

    monkeypatch.setenv(context_files.WORKSPACE_INSTRUCTIONS_ENV, "1")
    assert resolve_workspace_instruction_flags() == (True, False)

    monkeypatch.setenv(context_files.GIT_STATUS_ENV, "true")
    assert resolve_workspace_instruction_flags() == (True, True)


def test_git_status_flag_implies_the_workspace_block():
    assert resolve_workspace_instruction_flags(False, True) == (True, True)


def test_directory_text_is_escaped():
    block = build_workspace_instructions_block(
        cwd="/work/<script>&", now=WHEN, system="Darwin", machine="arm64"
    )
    assert "&lt;script&gt;&amp;" in block
