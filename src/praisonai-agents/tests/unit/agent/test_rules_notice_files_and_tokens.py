"""The auto-injected rules notice must name the files and their token cost.

Repro: an AGENTS.md / GEMINI.md in the working folder was injected into every
Agent's system prompt (about 20x the tokens of a small prompt) and the notice
only said "Applied rules: agents, gemini".
"""
import logging

import pytest

from praisonaiagents import Agent
from praisonaiagents.agent import agent as agent_mod
from praisonaiagents.config import RulesConfig
from praisonaiagents.context.tokens import estimate_tokens_heuristic


def _notices(caplog):
    return [r.getMessage() for r in caplog.records if "Applied rules" in r.getMessage()]


@pytest.mark.parametrize("words", ["word ", "日本語の指示"], ids=["ascii", "non-ascii"])
def test_notice_names_files_and_tokens(tmp_path, monkeypatch, caplog, words):
    (tmp_path / "AGENTS.md").write_text(words * 4000, encoding="utf-8")
    (tmp_path / "GEMINI.md").write_text("This rule does not fit in the prompt.")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home" / ".praisonai"))
    monkeypatch.setattr(agent_mod, "_RULES_NOTICE_SEEN", set())

    with caplog.at_level(logging.WARNING):
        agent = Agent(instructions="t", model="gpt-4o-mini", rules=RulesConfig(char_budget=200))
        system_prompt = agent._build_system_prompt()
        context = agent.get_rules_context()

    [notice] = _notices(caplog)
    assert "AGENTS.md" in notice
    assert "GEMINI.md" not in notice
    assert "This rule does not fit" not in system_prompt
    assert context in system_prompt
    assert "tokens" in notice
    approx = int(notice.split("~")[1].split(" tokens")[0].replace(",", ""))
    assert len(context) == 200
    assert approx == estimate_tokens_heuristic(context)
    assert "rules=False" in notice


def test_rules_false_injects_nothing(tmp_path, monkeypatch, caplog):
    (tmp_path / "AGENTS.md").write_text("Be brief.")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home" / ".praisonai"))
    monkeypatch.setattr(agent_mod, "_RULES_NOTICE_SEEN", set())

    def unexpected_discovery(self):
        pytest.fail("rules=False must skip rule discovery")

    monkeypatch.setattr(Agent, "_init_rules_manager", unexpected_discovery)
    with caplog.at_level(logging.WARNING):
        agent = Agent(instructions="t", model="gpt-4o-mini", rules=False)
        assert agent.rules_manager is None
        assert agent.get_rules_context() == ""
        assert "Be brief." not in agent._build_system_prompt()
    assert _notices(caplog) == []
