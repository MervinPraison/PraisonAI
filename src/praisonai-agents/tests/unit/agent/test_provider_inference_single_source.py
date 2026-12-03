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
    ],
)
def test_agent_names_the_vendor_the_canonical_table_names(model, provider):
    assert _agent(model)._extract_provider_from_model(model) == provider
    assert resolve_provider(model) == provider


def test_agent_matches_the_canonical_resolver_for_unknown_names():
    agent = _agent("my-openai-proxy")
    for model in ("my-openai-proxy", "vendor/unknown-model", "llama-3.1-70b", "", None):
        assert agent._extract_provider_from_model(model) == resolve_provider(model or "")


def test_provider_runtime_resolution_receives_the_detected_vendor():
    seen = {}

    class _Resolver:
        def resolve_runtime_instance(self, context=None, **kwargs):
            seen["provider"] = context.provider_name
            raise RuntimeError("Runtime registry not initialized")

    agent = _agent("groq/llama-3.1-70b")
    agent._runtime_resolver = _Resolver()
    assert asyncio.run(agent._resolve_turn_runtime()) is None
    assert seen["provider"] == "groq"