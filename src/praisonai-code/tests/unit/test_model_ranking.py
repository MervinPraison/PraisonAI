"""Regression tests for issue #5408 — capability-ranked zero-config default.

The per-provider zero-config default must pick the *best available* (most
capable) model rather than a fixed, often-weak representative like
``gpt-4o-mini``. These tests cover:

1. ``ModelCatalogue.best_available`` ranks a capable model above a ``-mini`` one.
2. ``default_model_for_available_provider`` returns the ranked capable model
   when only ``OPENAI_API_KEY`` is present (not ``gpt-4o-mini``), and keeps the
   provider prefix for prefixed providers (Anthropic).
3. ``ModelCatalogue.refresh`` rebuilds the cache on demand.
4. The catalogue cache lives under the canonical ``~/.praisonai`` home, not the
   legacy ``~/.praison``.
"""

from praisonai_code.llm.catalogue import ModelCatalogue, ModelInfo


def _catalogue_with(models):
    cat = ModelCatalogue()
    cat._models = list(models)
    return cat


def test_best_available_prefers_capable_over_mini():
    cat = _catalogue_with([
        ModelInfo(id="gpt-4o-mini", provider="openai", max_context=128000,
                  supports_tools=True),
        ModelInfo(id="gpt-4o", provider="openai", max_context=128000,
                  supports_tools=True, supports_reasoning=True),
    ])
    assert cat.best_available("openai") == "gpt-4o"


def test_best_available_requires_provider_match():
    cat = _catalogue_with([
        ModelInfo(id="claude-3-5-sonnet-latest", provider="anthropic",
                  max_context=200000, supports_tools=True),
    ])
    assert cat.best_available("openai") is None


def test_rank_models_tool_use_wins_over_bigger_context():
    cat = _catalogue_with([
        ModelInfo(id="big-no-tools", provider="x", max_context=2000000,
                  supports_tools=False),
        ModelInfo(id="smaller-tools", provider="x", max_context=128000,
                  supports_tools=True),
    ])
    ranked = cat.rank_models(provider="x")
    assert ranked[0].id == "smaller-tools"


def test_rank_models_excludes_non_chat_mode():
    # Issue #5749: litellm tags ``gpt-5-pro`` as Responses-API-only; it must
    # never become the zero-config chat default despite its larger context.
    cat = _catalogue_with([
        ModelInfo(id="gpt-5-pro", provider="openai", max_context=400000,
                  supports_tools=True, mode="responses"),
        ModelInfo(id="gpt-5", provider="openai", max_context=272000,
                  supports_tools=True, mode="chat"),
    ])
    assert cat.best_available("openai") == "gpt-5"


def test_best_available_none_when_only_non_chat_mode():
    # A provider exposing only Responses-only models must yield ``None`` so the
    # caller uses its fixed fallback rather than an uncallable model.
    cat = _catalogue_with([
        ModelInfo(id="gpt-5-pro", provider="openai", max_context=400000,
                  supports_tools=True, mode="responses"),
    ])
    assert cat.best_available("openai") is None


def test_rank_models_prefers_stable_over_dated_snapshot():
    cat = _catalogue_with([
        ModelInfo(id="gpt-5-2025-08-07", provider="openai", max_context=272000,
                  supports_tools=True, mode="chat"),
        ModelInfo(id="gpt-5", provider="openai", max_context=272000,
                  supports_tools=True, mode="chat"),
    ])
    assert cat.best_available("openai") == "gpt-5"


def test_default_openai_is_capable_not_mini(monkeypatch):
    for var in (
        "MODEL_NAME", "OPENAI_MODEL_NAME", "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY", "GOOGLE_API_KEY", "GROQ_API_KEY",
        "COHERE_API_KEY", "OLLAMA_HOST",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    from praisonai_code.llm.env import default_model_for_available_provider

    resolved = default_model_for_available_provider()
    assert resolved != "gpt-4o-mini"
    assert "mini" not in resolved.lower()


def test_default_anthropic_keeps_prefix(monkeypatch):
    for var in (
        "MODEL_NAME", "OPENAI_MODEL_NAME", "OPENAI_API_KEY",
        "GEMINI_API_KEY", "GOOGLE_API_KEY", "GROQ_API_KEY",
        "COHERE_API_KEY", "OLLAMA_HOST",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")

    from praisonai_code.llm.env import default_model_for_available_provider

    resolved = default_model_for_available_provider()
    assert resolved.startswith("anthropic/")
    assert "claude" in resolved.lower()


def test_refresh_rebuilds_and_returns_models(tmp_path):
    cat = ModelCatalogue(cache_dir=tmp_path)
    result = cat.refresh()
    assert isinstance(result, dict)
    assert set(result) >= {"cached", "models"}
    models = result["models"]
    assert isinstance(models, list)
    assert models
    assert all("id" in m for m in models)


def test_refresh_reports_cached_when_written(tmp_path):
    # When litellm loads successfully the cache is written and ``cached`` is
    # True; when it cannot load, the fallback table is returned and ``cached``
    # is False and no cache file is written (no false "cached" report).
    cat = ModelCatalogue(cache_dir=tmp_path)
    result = cat.refresh()
    cache_file = tmp_path / "models.json"
    if result["cached"]:
        assert cache_file.exists()
    else:
        assert not cache_file.exists()


def test_refresh_fallback_not_cached(monkeypatch, tmp_path):
    cat = ModelCatalogue(cache_dir=tmp_path)
    monkeypatch.setattr(cat, "_load_from_litellm", lambda: None)
    result = cat.refresh()
    assert result["cached"] is False
    assert result["models"]
    assert not (tmp_path / "models.json").exists()


def test_cache_dir_is_canonical_home(monkeypatch, tmp_path):
    # Pin PRAISONAI_HOME so the assertion holds regardless of the host's
    # home configuration (a machine with only a legacy ~/.praison would
    # otherwise make the canonical-home check flaky).
    home = tmp_path / ".praisonai"
    monkeypatch.setenv("PRAISONAI_HOME", str(home))
    cat = ModelCatalogue()
    assert ".praison/cache" not in str(cat.cache_dir)
    assert ".praisonai" in str(cat.cache_dir)


def test_fallback_models_contain_active_models_only():
    from praisonai_code.llm.catalogue import FALLBACK_MODELS, PROVIDER_ENV_CATALOGUE

    ids = {m.id for m in FALLBACK_MODELS}
    assert {
        "gpt-6.2-sol",
        "gpt-6.1-terra",
        "gpt-6-luna",
        "claude-sonnet-5-5",
        "claude-haiku-4-5-20251001",
        "claude-opus-5-5",
        "gemini-3.8-flash",
        "gemini-3.5-flash-lite",
    }.issubset(ids)
    retired = {
        "gpt-4o",
        "gpt-4o-mini",
        "gpt-3.5-turbo",
        "o1",
        "o1-mini",
        "claude-3-5-sonnet-latest",
        "claude-3-5-haiku-latest",
        "claude-3-opus-latest",
        "gemini-1.5-pro",
        "gemini-1.5-flash",
        "gemini-2.0-flash-exp",
    }
    assert ids.isdisjoint(retired)
    assert PROVIDER_ENV_CATALOGUE["openai"][1] == "gpt-6-luna"
    assert PROVIDER_ENV_CATALOGUE["openrouter"][1] == "openrouter/openai/gpt-6-luna"
    assert PROVIDER_ENV_CATALOGUE["anthropic"][1] == "anthropic/claude-sonnet-5-5"
    assert PROVIDER_ENV_CATALOGUE["gemini"][1] == "gemini/gemini-3.8-flash"
    assert PROVIDER_ENV_CATALOGUE["google"][1] == "google/gemini-3.8-flash"

    from praisonai_code.llm.env import DEFAULT_FALLBACK_MODEL

    assert DEFAULT_FALLBACK_MODEL == "gpt-6-luna"


def test_best_available_ranks_sol_and_terra_above_luna():
    cat = _catalogue_with([
        ModelInfo(id="gpt-6-luna", provider="openai", max_context=400000,
                  supports_tools=True, supports_vision=True),
        ModelInfo(id="gpt-6.1-terra", provider="openai", max_context=400000,
                  supports_tools=True, supports_vision=True, supports_reasoning=True),
        ModelInfo(id="gpt-6.2-sol", provider="openai", max_context=400000,
                  supports_tools=True, supports_vision=True, supports_reasoning=True),
    ])
    ranked_ids = [m.id for m in cat.rank_models(provider="openai")]
    assert ranked_ids[-1] == "gpt-6-luna"
    assert cat.best_available("openai") in {"gpt-6.2-sol", "gpt-6.1-terra"}


def test_deprecated_models_rank_below_active_models_even_with_larger_context():
    openai_cat = _catalogue_with([
        ModelInfo(id="gpt-4.1", provider="openai", max_context=1000000,
                  supports_tools=True, supports_vision=True, supports_reasoning=True),
        ModelInfo(id="gpt-4o", provider="openai", max_context=128000,
                  supports_tools=True, supports_vision=True, supports_reasoning=True),
        ModelInfo(id="gpt-5", provider="openai", max_context=400000,
                  supports_tools=True, supports_vision=True, supports_reasoning=True),
        ModelInfo(id="gpt-5-mini", provider="openai", max_context=400000,
                  supports_tools=True),
        ModelInfo(id="gpt-5-nano", provider="openai", max_context=400000,
                  supports_tools=True),
        ModelInfo(id="o3", provider="openai", max_context=200000,
                  supports_tools=True, supports_reasoning=True),
        ModelInfo(id="gpt-6.2-sol", provider="openai", max_context=400000,
                  supports_tools=True, supports_vision=True, supports_reasoning=True),
    ])
    assert openai_cat.best_available("openai") == "gpt-6.2-sol"

    anthropic_cat = _catalogue_with([
        ModelInfo(id="claude-3-5-sonnet-latest", provider="anthropic", max_context=200000,
                  supports_tools=True, supports_vision=True, supports_reasoning=True),
        ModelInfo(id="claude-sonnet-4-20250514", provider="anthropic", max_context=200000,
                  supports_tools=True, supports_vision=True, supports_reasoning=True),
        ModelInfo(id="claude-sonnet-5-5", provider="anthropic", max_context=200000,
                  supports_tools=True, supports_vision=True, supports_reasoning=True),
    ])
    assert anthropic_cat.best_available("anthropic") == "claude-sonnet-5-5"

    google_cat = _catalogue_with([
        ModelInfo(id="gemini-1.5-pro", provider="google", max_context=2000000,
                  supports_tools=True, supports_vision=True, supports_reasoning=True),
        ModelInfo(id="gemini-2.0-flash", provider="google", max_context=1000000,
                  supports_tools=True, supports_vision=True, supports_reasoning=True),
        ModelInfo(id="gemini-3.8-flash", provider="google", max_context=1048576,
                  supports_tools=True, supports_vision=True, supports_reasoning=True),
    ])
    assert google_cat.best_available("google") == "gemini-3.8-flash"


def test_load_from_litellm_prefers_metadata_and_falls_back_to_modern_heuristics(monkeypatch, tmp_path):
    import sys
    import types

    fake_litellm = types.ModuleType("litellm")
    fake_litellm.model_list = ["gpt-6.2-sol", "claude-sonnet-5-5", "gemini-3.8-flash", "custom-explicit"]
    fake_litellm.model_cost = {
        "custom-explicit": {
            "supports_function_calling": False,
            "supports_vision": True,
            "supports_reasoning": True,
            "max_input_tokens": 64000,
        },
        "gpt-6.2-sol": {"max_input_tokens": 400000},
        "claude-sonnet-5-5": {"max_input_tokens": 200000},
        "gemini-3.8-flash": {"max_input_tokens": 1048576},
    }
    monkeypatch.setitem(sys.modules, "litellm", fake_litellm)

    cat = ModelCatalogue(cache_dir=tmp_path)
    loaded = {m.id: m for m in cat._load_from_litellm()}
    assert loaded["custom-explicit"].supports_tools is False
    assert loaded["custom-explicit"].supports_vision is True
    assert loaded["custom-explicit"].supports_reasoning is True
    for mid in ("gpt-6.2-sol", "claude-sonnet-5-5", "gemini-3.8-flash"):
        assert loaded[mid].supports_tools is True
        assert loaded[mid].supports_vision is True
        assert loaded[mid].supports_reasoning is True


def _tied(*ids):
    return [
        ModelInfo(id=i, provider="anthropic", max_context=1000000, supports_tools=True)
        for i in ids
    ]


def test_best_available_prefers_the_fixed_default_on_a_tie():
    # litellm lists models in a random order, so a tie must not depend on it.
    from praisonai_code.llm.catalogue import PROVIDER_ENV_CATALOGUE

    default = PROVIDER_ENV_CATALOGUE["anthropic"][1].rsplit("/", 1)[-1]
    ids = ["claude-other-a", default, "claude-other-b"]
    for order in (ids, ids[::-1], [ids[2], ids[0], ids[1]]):
        assert _catalogue_with(_tied(*order)).best_available("anthropic") == default


def test_best_available_still_prefers_a_better_model_to_the_fixed_default():
    from praisonai_code.llm.catalogue import PROVIDER_ENV_CATALOGUE

    default = PROVIDER_ENV_CATALOGUE["anthropic"][1].rsplit("/", 1)[-1]
    models = _tied(default, "claude-better")
    models[1].supports_reasoning = True
    assert _catalogue_with(models).best_available("anthropic") == "claude-better"
