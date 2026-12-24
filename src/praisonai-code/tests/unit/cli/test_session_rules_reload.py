"""Interactive session rules reload (#7954)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from praisonai_code.cli.configuration.schema import RulesConfig
from praisonai_code.cli.interactive.session_rules import (
    DEFAULT_BASE_INSTRUCTIONS,
    build_instructions,
    compose_instructions,
    create_rules_session,
    refresh_rules_on_agent,
    resolve_rules_policy,
)


def test_compose_instructions_puts_rules_before_base():
    out = compose_instructions("BASE", "RULES BLOCK")
    assert out == "RULES BLOCK\n\nBASE"


def test_resolve_rules_policy_disables_auto_reload_when_no_save(monkeypatch):
    monkeypatch.setattr(
        "praisonai_code.cli.configuration.loader.load_config",
        lambda: SimpleNamespace(rules=RulesConfig(auto=True, auto_reload=True)),
    )
    load, auto, _ = resolve_rules_policy(no_rules=False, no_save=True)
    assert load is True
    assert auto is False


def test_refresh_rules_patches_agent_instructions(tmp_path, monkeypatch):
    from praisonaiagents.memory.rules_manager import RulesManager

    monkeypatch.setattr(RulesManager, "_find_git_root", lambda self: None)
    agents = tmp_path / "AGENTS.md"
    agents.write_text("Use tabs only.\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    session = create_rules_session(workspace=str(tmp_path), no_rules=False)
    assert session is not None
    agent = SimpleNamespace(instructions=DEFAULT_BASE_INSTRUCTIONS)

    agents.write_text("Use spaces only.\n", encoding="utf-8")
    notice = refresh_rules_on_agent(session, agent, force=True)
    assert notice is not None
    assert "spaces only" in agent.instructions
    assert DEFAULT_BASE_INSTRUCTIONS in agent.instructions


def test_create_rules_session_none_when_no_rules():
    assert create_rules_session(workspace=".", no_rules=True) is None


def test_build_instructions_without_rules_file(tmp_path, monkeypatch):
    from praisonaiagents.memory.rules_manager import RulesManager

    monkeypatch.setattr(RulesManager, "_find_git_root", lambda self: None)
    monkeypatch.chdir(tmp_path)
    session = create_rules_session(workspace=str(tmp_path), no_rules=False)
    assert session is not None
    text = build_instructions(session)
    assert text == DEFAULT_BASE_INSTRUCTIONS