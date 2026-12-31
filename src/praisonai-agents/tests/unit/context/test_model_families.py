"""Sizes of model versions that litellm does not list yet."""

import pytest

from praisonaiagents.context import budgeter
from praisonaiagents.eval import tokens as eval_tokens
from praisonaiagents.llm.model_router import ModelRouter
from praisonaiagents.rag import budget as rag_budget


@pytest.fixture(autouse=True)
def without_litellm_data(monkeypatch):
    for module in (budgeter, rag_budget, eval_tokens):
        monkeypatch.setattr(module, "_litellm_model_info", lambda _name: None)


@pytest.mark.parametrize("model, limit, reserve", [
    ("claude-opus-5-6", 1000000, 32768),
    ("anthropic/claude-sonnet-5-6", 1000000, 32768),
    ("claude-haiku-5-9", 1000000, 32768),
    ("claude-fable-5-2", 1000000, 32768),
    ("claude-sonnet-4-6", 1000000, 16384),
    ("openrouter/anthropic/claude-opus-4.6", 1000000, 16384),
    ("claude-opus-4.6", 1000000, 16384),
    ("chatgpt-4o-latest", 128000, 16384),
    ("claude-opus-4-5-20251101", 200000, 16384),
    ("claude-sonnet-4-20250514", 200000, 16384),
    ("gemini-3.9-flash", 1048576, 8192),
    ("google/gemini-4-neon", 1048576, 8192),
    ("gpt-4o-mini-2024-07-18", 128000, 16384),
    ("gpt-6-sol-2026-09-01", 922000, 32768),
])
def test_a_version_gets_the_size_of_its_family(model, limit, reserve):
    assert budgeter.get_model_limit(model) == limit
    assert budgeter.get_output_reserve(model) == reserve
    assert rag_budget.get_model_context_window(model) == limit


@pytest.mark.parametrize("model", ["claude-opus-5-6", "anthropic/claude-sonnet-5-6", "gemini-3.9-flash"])
def test_eval_knows_the_families_too(model):
    assert eval_tokens.get_context_length(model) == budgeter.get_model_limit(model)


def test_the_longest_entry_wins_wherever_it_stands():
    assert budgeter.closest_entry({"a-1": 1, "a-1-mini": 2, "default": 9}, "x/A-1-mini-2") == 2
    assert budgeter.closest_entry({"a-1-mini": 2, "a-1": 1}, "a-1.5") == 1
    assert budgeter.closest_entry({"a-1": 1, "default": 9}, "default") is None


@pytest.mark.parametrize("model", [
    "solar-pro3",  # contains "o3"
    "gemini-3.1-flash-image",
    "gemini/gemini-3.8-flash-tts",
    "gemini-3.8-live",
])
def test_a_name_that_only_looks_like_a_family_does_not_get_its_size(model):
    assert budgeter.resolved_model_limit(model) is None
    assert rag_budget.get_model_context_window(model) < 100000


def test_the_picture_model_has_its_own_size_everywhere():
    for name in ("gemini-3-pro-image", "gemini/gemini-3-pro-image-preview"):
        assert budgeter.get_model_limit(name) == 65536
        assert rag_budget.get_model_context_window(name) == 65536
        assert eval_tokens.get_context_length(name) == 65536
    assert eval_tokens.get_context_length("gemini-3.8-live") == 128000


def test_dotted_and_capital_names_in_a_table_are_found():
    assert rag_budget.get_model_context_window("claude-3.7-sonnet-20250219") == 200000
    assert budgeter.closest_entry({"claude-3.7": 7}, "claude-3.7-sonnet") == 7
    assert budgeter.closest_entry({"My-Model": 5}, "My-Model") == 5
    assert budgeter.closest_entry({"My-Model": 5}, "host/my-model-v2") == 5


def test_an_unknown_model_stays_unknown():
    assert budgeter.resolved_model_limit("my-model") is None
    assert budgeter.get_model_limit("my-model") == 128000
    assert rag_budget.get_model_context_window("my-model") == 8192


def test_the_router_has_the_sizes_of_the_budgeter():
    for profile in ModelRouter.DEFAULT_MODELS:
        if profile.name.startswith(("claude-", "gemini/")):
            assert profile.context_window == budgeter.get_model_limit(profile.name), profile.name
