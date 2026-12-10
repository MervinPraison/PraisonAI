"""Regression tests ensuring OpenAI/Anthropic/Gemini defaults are active models."""

import inspect

from praisonaiagents.agent.agent import Agent
from praisonaiagents.llm import DEFAULT_MODEL as LAZY_DEFAULT_MODEL
from praisonaiagents.llm.model_providers import (
    DEFAULT_AUXILIARY_MODEL,
    DEFAULT_MODEL,
)
from praisonaiagents.llm.model_router import ModelRouter
from praisonaiagents.llm.openai_client import OpenAIClient
from praisonaiagents.llm.unified_adapters import OpenAIAdapter, create_llm_dispatcher


def test_agent_provider_and_auth_defaults_use_active_anthropic_gemini_models():
    provider_defaults = dict(Agent._PROVIDER_DEFAULT_MODELS)
    assert DEFAULT_MODEL == "gpt-6-luna"
    assert LAZY_DEFAULT_MODEL == DEFAULT_MODEL
    assert DEFAULT_AUXILIARY_MODEL == DEFAULT_MODEL
    assert provider_defaults["OPENAI_API_KEY"] == "gpt-6-luna"
    assert provider_defaults["ANTHROPIC_API_KEY"] == "anthropic/claude-sonnet-5-5"
    assert provider_defaults["GEMINI_API_KEY"] == "gemini/gemini-3.8-flash"
    assert provider_defaults["GOOGLE_API_KEY"] == "google/gemini-3.8-flash"
    assert Agent._AUTH_DEFAULT_MODELS["claude-code"] == "anthropic/claude-sonnet-5-5"


def test_openai_client_and_unified_adapters_use_centralized_default_model():
    for method_name in (
        "create_completion",
        "acreate_completion",
        "chat_completion_with_tools",
        "achat_completion_with_tools",
        "chat_completion_with_tools_stream",
        "parse_structured_output",
        "aparse_structured_output",
    ):
        sig = inspect.signature(getattr(OpenAIClient, method_name))
        assert sig.parameters["model"].default == DEFAULT_MODEL

    assert inspect.signature(OpenAIAdapter.__init__).parameters["model"].default == DEFAULT_MODEL
    assert inspect.signature(create_llm_dispatcher).parameters["model"].default == DEFAULT_MODEL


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


def test_memory_calculate_quality_metrics_openai_fallback_normalizes_gpt6_luna(monkeypatch):
    import importlib.util
    import json
    import sys
    import types

    from praisonaiagents.memory.memory import Memory

    captured = {}

    class _FakeCompletions:
        def create(self, **kwargs):
            captured.update(kwargs)
            payload = json.dumps(
                {"completeness": 0.9, "relevance": 0.85, "clarity": 0.95, "accuracy": 0.8}
            )
            msg = types.SimpleNamespace(content=payload)
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])

    class _FakeOpenAI:
        def __init__(self, **kwargs):
            self.chat = types.SimpleNamespace(completions=_FakeCompletions())

    real_find_spec = importlib.util.find_spec

    def _fake_find_spec(name, *args, **kwargs):
        if name == "litellm":
            return None
        if name == "openai":
            return object()
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", _fake_find_spec)
    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=_FakeOpenAI))
    monkeypatch.delenv("OPENAI_MODEL_NAME", raising=False)

    mem = Memory.__new__(Memory)
    mem.cfg = {}
    metrics = mem.calculate_quality_metrics("actual", "expected")

    assert metrics == {"completeness": 0.9, "relevance": 0.85, "clarity": 0.95, "accuracy": 0.8}
    assert captured["model"] == "gpt-6-luna"
    assert captured["temperature"] == 0.3
    assert captured["reasoning_effort"] == "none"


def test_memory_calculate_quality_metrics_litellm_normalizes_gpt6_luna(monkeypatch):
    import importlib.util
    import json
    import sys
    import types

    from praisonaiagents.memory.memory import Memory

    captured = {}

    def _fake_completion(**kwargs):
        captured.update(kwargs)
        payload = json.dumps(
            {"completeness": 1.0, "relevance": 0.9, "clarity": 0.95, "accuracy": 0.9}
        )
        msg = types.SimpleNamespace(content=payload)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])

    real_find_spec = importlib.util.find_spec

    def _fake_find_spec(name, *args, **kwargs):
        if name == "litellm":
            return object()
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", _fake_find_spec)
    monkeypatch.setitem(sys.modules, "litellm", types.SimpleNamespace(completion=_fake_completion))
    monkeypatch.delenv("OPENAI_MODEL_NAME", raising=False)

    mem = Memory.__new__(Memory)
    mem.cfg = {}
    metrics = mem.calculate_quality_metrics("actual", "expected")

    assert metrics == {"completeness": 1.0, "relevance": 0.9, "clarity": 0.95, "accuracy": 0.9}
    assert captured["model"] == "gpt-6-luna"
    assert captured["temperature"] == 0.3
    assert captured["reasoning_effort"] == "none"
    assert captured["allowed_openai_params"] == ["reasoning_effort"]
