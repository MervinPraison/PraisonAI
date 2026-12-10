"""Regression tests ensuring Anthropic/Gemini defaults are active models."""

from praisonaiagents.agent.agent import Agent
from praisonaiagents.llm.model_router import ModelRouter


def test_agent_provider_and_auth_defaults_use_active_anthropic_gemini_models():
    provider_defaults = dict(Agent._PROVIDER_DEFAULT_MODELS)
    assert provider_defaults["OPENAI_API_KEY"] == "gpt-4o-mini"
    assert provider_defaults["ANTHROPIC_API_KEY"] == "anthropic/claude-sonnet-5-5"
    assert provider_defaults["GEMINI_API_KEY"] == "gemini/gemini-3.8-flash"
    assert provider_defaults["GOOGLE_API_KEY"] == "google/gemini-3.8-flash"
    assert Agent._AUTH_DEFAULT_MODELS["claude-code"] == "anthropic/claude-sonnet-5-5"


def test_model_router_defaults_replace_retired_anthropic_gemini_models():
    names = {m.name for m in ModelRouter.DEFAULT_MODELS}
    retired = {
        "gemini/gemini-1.5-flash",
        "gemini/gemini-1.5-pro",
        "claude-3-haiku-20240307",
        "claude-3-5-sonnet-20241022",
        "claude-3-opus-20240229",
    }
    assert names.isdisjoint(retired)
    assert {
        "gemini/gemini-3.5-flash-lite",
        "gemini/gemini-3.8-flash",
        "claude-haiku-4-5-20251001",
        "claude-sonnet-5-5",
        "claude-opus-5-5",
    }.issubset(names)
