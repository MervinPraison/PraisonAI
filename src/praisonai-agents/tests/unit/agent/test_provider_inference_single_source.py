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
        # Legacy family guesses the former chain also produced.
        ("llama-3.1-70b", "meta"),
        ("my-openai-proxy", "openai"),
    ],
)
def test_agent_names_the_vendor_the_canonical_table_names(model, provider):
    assert _agent(model)._extract_provider_from_model(model) == provider
    assert resolve_provider(model) == provider


def test_explicit_prefix_is_returned_verbatim():
    """A ``provider_runtime_configs`` key spelled ``OpenAI`` keeps matching."""
    agent = _agent("OpenAI/gpt-4o")
    assert agent._extract_provider_from_model("OpenAI/gpt-4o") == "OpenAI"
    assert resolve_provider("OpenAI/gpt-4o") == "openai"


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