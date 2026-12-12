"""base_url= with a bare model works on a base install (no litellm) through the built-in client."""

import importlib.util

import pytest

from praisonaiagents import Agent

_real_find_spec = importlib.util.find_spec


def _litellm(monkeypatch, installed: bool):
    def find_spec(name, *a, **k):
        if name == "litellm":
            return object() if installed else None
        return _real_find_spec(name, *a, **k)
    monkeypatch.setattr(importlib.util, "find_spec", find_spec)


def test_bare_model_with_base_url_uses_builtin_client_without_litellm(monkeypatch):
    _litellm(monkeypatch, installed=False)
    a = Agent(instructions="x", llm="my-model", base_url="http://127.0.0.1:9/v1", api_key="k")
    assert a._using_custom_llm is False
    assert a.llm == "my-model"
    assert a.base_url == "http://127.0.0.1:9/v1"
    assert a.api_key == "k"


def test_litellm_installed_keeps_the_llm_route(monkeypatch):
    _litellm(monkeypatch, installed=True)
    a = Agent(instructions="x", llm="my-model", base_url="http://127.0.0.1:9/v1")
    assert a._using_custom_llm is True


@pytest.mark.parametrize("kwargs", [
    {"llm": "ollama/llama3"},
    {"llm": {"model": "my-model"}},
    {"llm": "my-model", "reasoning_effort": "high"},
])
def test_llm_route_only_settings_keep_the_llm_route(monkeypatch, kwargs):
    _litellm(monkeypatch, installed=False)
    a = Agent(instructions="x", base_url="http://127.0.0.1:9/v1", **kwargs)
    assert a._using_custom_llm is True
