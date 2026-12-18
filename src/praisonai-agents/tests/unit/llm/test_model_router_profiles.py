"""ModelRouter's built-in catalogue (#7719)."""

from collections import Counter

from praisonaiagents.llm.model_router import ModelRouter, TaskComplexity


def test_default_models_have_unique_names():
    counts = Counter(m.name for m in ModelRouter.DEFAULT_MODELS)
    assert [name for name, n in counts.items() if n > 1] == []


def test_gpt_4o_mini_keeps_its_own_price_and_tier():
    info = ModelRouter().get_model_info("gpt-4o-mini")
    assert info.cost_per_1k_tokens == 0.00075
    assert info.complexity_range == (TaskComplexity.SIMPLE, TaskComplexity.MODERATE)


def test_mid_tier_openai_profile_is_gpt_4o():
    info = ModelRouter().get_model_info("gpt-4o")
    assert info is not None
    assert info.cost_per_1k_tokens == 0.0075
    assert info.complexity_range == (TaskComplexity.MODERATE, TaskComplexity.COMPLEX)
