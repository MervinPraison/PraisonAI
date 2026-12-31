"""``PRAISON_NO_RULES`` turns the project rules off for agents that did not ask for them."""

import pytest

from praisonaiagents import Agent
from praisonaiagents.config.feature_configs import RulesConfig


@pytest.fixture(autouse=True)
def project(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENAI_API_KEY", "not-needed")
    (tmp_path / "proj").mkdir()
    (tmp_path / "proj" / "AGENTS.md").write_text("ALPHA-RULE\n")
    monkeypatch.chdir(tmp_path / "proj")


def _has_rules(**options):
    return "ALPHA-RULE" in Agent(instructions="Help.", **options)._build_system_prompt()


@pytest.mark.parametrize("value, expected", [
    ("1", False), ("true", False), (" YES ", False), ("", True), ("0", True), ("false", True),
])
def test_the_variable_turns_the_default_off(monkeypatch, value, expected):
    monkeypatch.setenv("PRAISON_NO_RULES", value)
    assert _has_rules() is expected


def test_an_explicit_choice_wins(monkeypatch):
    monkeypatch.setenv("PRAISON_NO_RULES", "1")
    assert _has_rules(rules=True)
    assert _has_rules(rules=RulesConfig())
    monkeypatch.setenv("PRAISON_NO_RULES", "0")
    assert not _has_rules(rules=False)
