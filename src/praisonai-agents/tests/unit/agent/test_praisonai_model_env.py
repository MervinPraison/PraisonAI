"""PRAISONAI_MODEL must be honored by Agent._resolve_default_model (TS parity)."""

from __future__ import annotations


def test_praisonai_model_env_overrides_provider_default(monkeypatch):
    from praisonaiagents.agent.agent import Agent

    monkeypatch.setenv("PRAISONAI_MODEL", "gpt-4o-mini")
    monkeypatch.delenv("OPENAI_MODEL_NAME", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    Agent.clear_default_model_cache()
    assert Agent._resolve_default_model() == "gpt-4o-mini"


def test_openai_model_name_wins_over_praisonai_model(monkeypatch):
    from praisonaiagents.agent.agent import Agent

    monkeypatch.setenv("OPENAI_MODEL_NAME", "gpt-4o-mini")
    monkeypatch.setenv("PRAISONAI_MODEL", "gpt-4o")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    Agent.clear_default_model_cache()
    assert Agent._resolve_default_model() == "gpt-4o-mini"


def test_blank_praisonai_model_falls_through_to_provider_default(monkeypatch):
    from praisonaiagents.agent.agent import Agent
    from praisonaiagents.llm.model_providers import DEFAULT_MODEL

    monkeypatch.setenv("PRAISONAI_MODEL", "   ")
    monkeypatch.delenv("OPENAI_MODEL_NAME", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    Agent.clear_default_model_cache()
    assert Agent._resolve_default_model() == DEFAULT_MODEL


def test_agent_construction_picks_praisonai_model(monkeypatch):
    from praisonaiagents.agent.agent import Agent

    monkeypatch.setenv("PRAISONAI_MODEL", "gpt-4o-mini")
    monkeypatch.delenv("OPENAI_MODEL_NAME", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    Agent.clear_default_model_cache()
    agent = Agent(name="env-model", instructions="x")
    assert agent.llm == "gpt-4o-mini"
