"""The agent runtime path must use the one provider-inference table.

Issue #6993: ``Agent._extract_provider_from_model`` hand-coded a four-branch
chain that named only anthropic/openai/google/meta. Every other vendor reached
``RuntimeResolutionContext.provider_name`` as ``None``, so a user-supplied
``provider_runtime_configs={'groq': ...}`` was silently never applied.
"""

import asyncio

import pytest

from praisonaiagents import Agent
from praisonaiagents.llm.model_providers import resolve_provider


@pytest.fixture(autouse=True)
def _no_entry_point_matchers(monkeypatch):
    """Unit tests must not read providers registered on the developer machine."""
    from praisonaiagents.llm import model_providers

    monkeypatch.setattr(model_providers, "_entry_point_matchers", lambda: ())


def _agent(model):
    return Agent(name="provider-inference", instructions="test", model=model)


@pytest.mark.parametrize(
    "model, provider",
    [
        ("gpt-4o-mini", "openai"),
        ("claude-sonnet-4-6", "anthropic"),
        ("gemini-2.5-pro", "google"),
        ("groq/llama-3.1-70b", "groq"),
        ("mistral-large-latest", "mistral"),
        ("deepseek-chat", "deepseek"),
        ("command-r-plus", "cohere"),
        ("grok-4", "xai"),
        ("sonar-pro", "perplexity"),
        ("ollama/llama3", "ollama"),
    ],
)
def test_agent_names_the_vendor_the_canonical_table_names(model, provider):
    assert _agent(model)._extract_provider_from_model(model) == provider
    assert resolve_provider(model) == provider


@pytest.mark.parametrize(
    "model, provider",
    [
        ("llama-3.1-70b", "meta"),
        ("my-openai-proxy", "openai"),
        ("custom-gpt-4o", "openai"),
        ("my-anthropic-proxy", "anthropic"),
        ("google-vertex-gemini", "google"),
    ],
)
def test_legacy_aliases_are_scoped_to_agent_runtime(model, provider):
    assert _agent(model)._extract_provider_from_model(model) == provider
    assert resolve_provider(model) is None


def test_explicit_prefix_is_returned_verbatim():
    """A ``provider_runtime_configs`` key spelled ``OpenAI`` keeps matching."""
    agent = _agent("OpenAI/gpt-4o")
    assert agent._extract_provider_from_model("OpenAI/gpt-4o") == "OpenAI"
    assert resolve_provider("OpenAI/gpt-4o") == "openai"


def test_specific_matcher_beats_the_legacy_family_guesses():
    assert resolve_provider("gemini-openai-bridge") == "google"
    assert _agent("gemini-openai-bridge")._extract_provider_from_model(
        "gemini-openai-bridge"
    ) == "google"


def test_entry_point_vendor_reaches_the_agent(monkeypatch):
    from praisonaiagents.llm import model_providers

    monkeypatch.setattr(
        model_providers,
        "_entry_point_matchers",
        lambda: [("acme", lambda model: model.startswith("acme-"))],
    )
    assert _agent("acme-chat")._extract_provider_from_model("acme-chat") == "acme"


def test_agent_matches_the_canonical_resolver_for_unknown_names():
    agent = _agent("not-a-model")
    for model in ("not-a-model", "vendor/unknown-model", "", None):
        assert agent._extract_provider_from_model(model) == resolve_provider(model or "")


def test_provider_runtime_config_selects_the_configured_runtime():
    """An unprefixed vendor model uses its ``provider_runtime_configs`` entry."""
    from praisonaiagents.runtime import registry as runtime_registry
    from praisonaiagents.runtime.config import AgentRuntimeConfig

    class _MarkerRuntime:
        pass

    runtime_registry.register_runtime(
        "ssot-test-runtime", lambda: _MarkerRuntime(), description="provider inference test"
    )
    try:
        agent = _agent("mistral-large-latest")
        agent._provider_runtime_configs = {
            "mistral": AgentRuntimeConfig.from_runtime_id("ssot-test-runtime"),
        }
        assert isinstance(asyncio.run(agent._resolve_turn_runtime()), _MarkerRuntime)
    finally:
        runtime_registry.unregister_runtime("ssot-test-runtime")
