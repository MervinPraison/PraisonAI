"""Interactive session rules reload (#7954)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from praisonai_code.cli.configuration.schema import RulesConfig
from praisonai_code.cli.interactive.session_rules import (
    DEFAULT_BASE_INSTRUCTIONS,
    apply_rules_to_agent,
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


@pytest.fixture
def isolated_rules_env(tmp_path, monkeypatch):
    from praisonaiagents.memory.rules_manager import RulesManager

    home = tmp_path / "home"
    home.mkdir()
    (home / "rules").mkdir(parents=True)
    monkeypatch.setenv("PRAISONAI_HOME", str(home))
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(RulesManager, "_find_git_root", lambda self: None)
    monkeypatch.setattr(
        "praisonai_code.cli.configuration.loader.load_config",
        lambda: SimpleNamespace(
            rules=__import__(
                "praisonai_code.cli.configuration.schema", fromlist=["RulesConfig"]
            ).RulesConfig(auto=True, auto_reload=True)
        ),
    )
    return tmp_path


def test_refresh_rules_patches_backstory(tmp_path, monkeypatch):
    from praisonaiagents import Agent
    from praisonaiagents.memory.rules_manager import RulesManager

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    (tmp_path / "home" / "rules").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(RulesManager, "_find_git_root", lambda self: None)
    (tmp_path / "AGENTS.md").write_text("Use tabs only.\n", encoding="utf-8")

    session = create_rules_session(workspace=str(tmp_path), no_rules=False)
    agent = Agent(
        name="t",
        instructions=DEFAULT_BASE_INSTRUCTIONS,
        rules=False,
        llm="gpt-4o-mini",
    )
    apply_rules_to_agent(agent, session)
    assert "tabs only" in agent.backstory

    (tmp_path / "AGENTS.md").write_text("Use spaces only.\n", encoding="utf-8")
    notice = refresh_rules_on_agent(session, agent, force=True)
    assert notice is not None
    assert "spaces only" in agent.backstory


def test_create_rules_session_none_when_no_rules():
    assert create_rules_session(workspace=".", no_rules=True) is None


def test_build_instructions_without_rules_file(isolated_rules_env):
    session = create_rules_session(workspace=str(isolated_rules_env), no_rules=False)
    assert session is not None
    text = build_instructions(session)
    assert text == DEFAULT_BASE_INSTRUCTIONS