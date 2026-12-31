"""OpenAI's own address is no custom server, and Responses-only models go to /responses."""
import pytest

from praisonaiagents.llm.openai_client import OpenAIClient


def _route(base_url, model, monkeypatch):
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    return OpenAIClient(api_key="sk-x", base_url=base_url)._use_responses_api(model)


@pytest.mark.parametrize("base_url", [None, "https://api.openai.com/v1", "https://eu.api.openai.com/v1"])
@pytest.mark.parametrize("model", ["gpt-4o-mini", "gpt-5-pro"])
def test_openai_addresses_use_responses(base_url, model, monkeypatch):
    assert _route(base_url, model, monkeypatch)


@pytest.mark.parametrize("model", ["gpt-4o-mini", "gpt-5", "o3-mini", "gpt-4.1"])
def test_a_custom_server_keeps_chat_completions(model, monkeypatch):
    assert not _route("http://localhost:1234/v1", model, monkeypatch)


@pytest.mark.parametrize("model", ["gpt-5-pro", "gpt-5.2-pro", "o1-pro", "o3-pro-2025-06-10", "gpt-5-codex",
                                   "gpt-5.1-codex-mini", "azure/gpt-5-pro"])
def test_responses_only_models_go_to_responses(model, monkeypatch):
    assert _route("http://localhost:1234/v1", model, monkeypatch)
