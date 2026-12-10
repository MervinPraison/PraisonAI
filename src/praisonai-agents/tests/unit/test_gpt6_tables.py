"""Unit tests for GPT-6 family context limits, fallback pricing, and summarization tables."""

import importlib
import sys

import pytest

from praisonaiagents.agent.summarization import SummarizationManager
from praisonaiagents.context import budgeter
from praisonaiagents.utils.cost_utils import calculate_llm_cost

GPT6_MODELS = [
    "gpt-6-luna",
    "gpt-6.1-terra",
    "gpt-6-sol",
    "gpt-6.1-sol",
    "gpt-6.2-sol",
    "gpt-6-astra",
    "gpt-6.2-astra",
]


@pytest.mark.parametrize("model", GPT6_MODELS)
def test_budgeter_gpt6_limit_and_output_reserve_without_litellm(monkeypatch, model):
    monkeypatch.setattr(budgeter, "_litellm_model_info", lambda _name: None)

    assert budgeter.get_model_limit(model) == 922000
    assert budgeter.resolved_model_limit(model) == 922000
    assert budgeter.get_output_reserve(model) == 32768
    # Provider-prefixed and dated snapshot names resolve via partial match
    assert budgeter.get_model_limit(f"openai/{model}") == 922000
    assert budgeter.get_output_reserve(f"openai/{model}") == 32768


@pytest.mark.parametrize(
    "model, inp, out, cache_read, cache_write",
    [
        ("gpt-6-luna", 0.10, 0.50, 0.1, 1.25),
        ("gpt-6.1-terra", 1.00, 5.00, 0.05, 1.25),
        ("gpt-6-sol", 2.00, 10.00, 0.1, 1.25),
        ("gpt-6.1-sol", 2.00, 10.00, 0.05, 1.25),
        ("gpt-6.2-sol", 2.00, 10.00, 0.05, 1.25),
        ("gpt-6-astra", 10.00, 50.00, 0.1, 1.25),
        ("gpt-6.2-astra", 8.00, 40.00, 0.05, 1.25),
    ],
)
def test_cost_utils_gpt6_fallback_pricing(monkeypatch, model, inp, out, cache_read, cache_write):
    monkeypatch.delitem(sys.modules, "litellm", raising=False)

    # 1M uncached input + 1M output
    assert calculate_llm_cost(1_000_000, 1_000_000, model) == pytest.approx(inp + out)
    # 1M input only
    assert calculate_llm_cost(1_000_000, 0, model) == pytest.approx(inp)
    # 1M output only
    assert calculate_llm_cost(0, 1_000_000, model) == pytest.approx(out)
    # Cache read & cache write multipliers: 200k uncached + 600k read + 200k write
    expected_cached = (0.2 + 0.6 * cache_read + 0.2 * cache_write) * inp
    assert calculate_llm_cost(
        1_000_000,
        0,
        f"openai/{model}",
        cached_tokens=600_000,
        cache_write_tokens=200_000,
    ) == pytest.approx(expected_cached)


def test_eval_tokens_and_rag_budget_import_with_zero_overlap(monkeypatch):
    eval_tokens = importlib.reload(importlib.import_module("praisonaiagents.eval.tokens"))
    rag_budget = importlib.reload(importlib.import_module("praisonaiagents.rag.budget"))

    monkeypatch.setattr(eval_tokens, "_litellm_model_info", lambda _name: None)
    monkeypatch.setattr(rag_budget, "_litellm_model_info", lambda _name: None)

    for model in GPT6_MODELS:
        assert eval_tokens.get_context_length(model) == 922000
        assert rag_budget.get_model_context_window(model) == 922000


@pytest.mark.parametrize(
    "model, expected_window",
    [
        ("gpt-6-luna", 922000),
        ("gpt-6.1-terra", 922000),
        ("gpt-6.2-astra", 922000),
        ("openai/gpt-6-sol", 922000),
        ("gpt-5", 272000),
        ("gpt-5-mini", 272000),
    ],
)
def test_summarization_manager_gpt6_and_gpt5_windows(model, expected_window):
    manager = SummarizationManager.for_model(model)
    assert manager.context_window == expected_window
