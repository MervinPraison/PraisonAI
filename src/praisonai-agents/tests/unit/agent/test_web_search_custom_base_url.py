"""Tests for web=True fallback search when OPENAI_BASE_URL points at a non-OpenAI server."""

import pytest

from praisonaiagents import Agent, WebConfig
from praisonaiagents.llm import _litellm_loader
from praisonaiagents.llm.model_capabilities import supports_web_search

SEARCH = WebConfig(search=True, fetch=False)


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    for var in (
        "OPENAI_MODEL_NAME",
        "PRAISONAI_MODEL",
        "OPENAI_BASE_URL",
        "OPENAI_API_BASE",
        "ANTHROPIC_API_KEY",
        "GOOGLE_API_KEY",
        "GEMINI_API_KEY",
        "GROQ_API_KEY",
        "COHERE_API_KEY",
        "OLLAMA_HOST",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-dummy")
    monkeypatch.setattr(Agent, "_default_model_checked", False)
    monkeypatch.setattr(Agent, "_default_model", None)
    monkeypatch.setattr(_litellm_loader, "_litellm_module", None)
    monkeypatch.setattr(_litellm_loader, "_litellm_import_attempted", False)
    supports_web_search.cache_clear()
    yield
    supports_web_search.cache_clear()


@pytest.mark.parametrize("env_var", ["OPENAI_BASE_URL", "OPENAI_API_BASE"])
@pytest.mark.parametrize("web_arg", [True, SEARCH])
def test_custom_env_base_url_injects_fallback_search_tool(monkeypatch, env_var, web_arg):
    """When only OPENAI_BASE_URL/OPENAI_API_BASE points at a custom server,
    native OpenAI web search is not sent, so the agent must get the fallback tool."""
    monkeypatch.setenv(env_var, "http://127.0.0.1:9/v1")

    agent = Agent(instructions="x", model="gpt-6-luna", web=web_arg)

    assert agent._using_custom_llm is False
    assert [getattr(t, "__name__", str(t)) for t in agent.tools] == ["internet_search"]


def test_custom_env_base_url_default_model_injects_fallback_search_tool(monkeypatch):
    """Agent(web=True) with only OPENAI_BASE_URL set must not end up without search."""
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:11434/v1")

    agent = Agent(instructions="x", web=True)

    assert agent._using_custom_llm is False
    assert [getattr(t, "__name__", str(t)) for t in agent.tools] == ["internet_search"]


def test_explicit_openai_provider_prefix_keeps_native_search(monkeypatch):
    """Explicit openai/<model> opts into LiteLLM native search even with OPENAI_BASE_URL."""
    pytest.importorskip("litellm")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")

    agent = Agent(instructions="x", model="openai/gpt-6-luna", web=SEARCH)

    assert agent._using_custom_llm is True
    assert agent.tools == []


@pytest.mark.parametrize("url", [None, "https://api.openai.com/v1"])
def test_real_openai_url_preserves_native_search_without_fallback(monkeypatch, url):
    """Pointing at real OpenAI (or unset) preserves native search and does not inject DuckDuckGo."""
    pytest.importorskip("litellm")
    if url is not None:
        monkeypatch.setenv("OPENAI_BASE_URL", url)

    agent = Agent(instructions="x", model="gpt-6-luna", web=SEARCH)

    assert agent._using_custom_llm is True
    assert agent.tools == []
