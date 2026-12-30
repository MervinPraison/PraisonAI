"""Unit tests for the deterministic CLI session resume helper."""

import importlib

import pytest


@pytest.fixture
def temp_store(tmp_path, monkeypatch):
    """Point the global default session store at a temp directory."""
    store_mod = importlib.import_module("praisonaiagents.session.store")
    store = store_mod.DefaultSessionStore(session_dir=str(tmp_path))
    monkeypatch.setattr(store_mod, "_default_store", store, raising=False)
    return store


def test_rehydrate_restores_history_model_agent(temp_store):
    from praisonai.cli.session.resume import rehydrate_session

    temp_store.add_user_message("s1", "codename is Falcon")
    temp_store.add_assistant_message("s1", "Understood.")
    temp_store.update_session_metadata("s1", model="gpt-4o-mini", agent_name="RunAgent")

    restored = rehydrate_session("s1")

    assert restored.found is True
    assert restored.model == "gpt-4o-mini"
    assert restored.agent_name == "RunAgent"
    assert restored.chat_history == [
        {"role": "user", "content": "codename is Falcon"},
        {"role": "assistant", "content": "Understood."},
    ]


def test_rehydrate_missing_session_returns_not_found(temp_store):
    from praisonai.cli.session.resume import rehydrate_session

    restored = rehydrate_session("nope")

    assert restored.found is False
    assert restored.chat_history == []
    assert restored.session_id == "nope"


def test_rehydrate_falls_back_to_llm_metadata_key(temp_store):
    from praisonai.cli.session.resume import rehydrate_session

    temp_store.add_user_message("s2", "hello")
    temp_store.update_session_metadata("s2", llm="claude-3-5-sonnet")

    restored = rehydrate_session("s2")

    assert restored.found is True
    assert restored.model == "claude-3-5-sonnet"


@pytest.fixture
def temp_project_store(tmp_path, monkeypatch):
    """Point the project-scoped session store at a temp directory."""
    store_mod = importlib.import_module("praisonaiagents.session.store")
    store = store_mod.DefaultSessionStore(session_dir=str(tmp_path / "project"))

    proj_mod = importlib.import_module("praisonai.cli.state.project_sessions")
    monkeypatch.setattr(
        proj_mod, "get_project_session_store", lambda *a, **k: store
    )
    return store


def test_rehydrate_uses_project_store_first(temp_project_store):
    from praisonai.cli.session.resume import rehydrate_session

    temp_project_store.add_user_message("p1", "from project store")
    temp_project_store.update_session_metadata("p1", model="gpt-4o", agent_name="ProjAgent")

    restored = rehydrate_session("p1")

    assert restored.found is True
    assert restored.model == "gpt-4o"
    assert restored.agent_name == "ProjAgent"
    assert restored.chat_history == [
        {"role": "user", "content": "from project store"},
    ]


def test_rehydrate_falls_back_from_project_to_global(temp_project_store, temp_store):
    from praisonai.cli.session.resume import rehydrate_session

    # Session only exists in the global store, not the project store.
    temp_store.add_user_message("g1", "only in global")
    temp_store.update_session_metadata("g1", model="gpt-4o-mini")

    restored = rehydrate_session("g1")

    assert restored.found is True
    assert restored.model == "gpt-4o-mini"
    assert restored.chat_history == [
        {"role": "user", "content": "only in global"},
    ]


def test_session_exists_anywhere_checks_both_stores(temp_project_store, temp_store):
    from praisonai.cli.state.project_sessions import session_exists_anywhere

    temp_project_store.add_user_message("inproj", "x")
    temp_store.add_user_message("inglobal", "y")

    assert session_exists_anywhere("inproj") is True
    assert session_exists_anywhere("inglobal") is True
    assert session_exists_anywhere("missing") is False


def _track(input_tokens, output_tokens, model="gpt-4o-mini"):
    """Feed a fake LLM call into the global token collector."""
    from praisonaiagents.telemetry.token_collector import (
        TokenMetrics,
        get_token_collector,
    )

    get_token_collector().track_tokens(
        model, "Agent", TokenMetrics(input_tokens=input_tokens, output_tokens=output_tokens)
    )


@pytest.fixture(autouse=False)
def reset_collector():
    from praisonaiagents.telemetry.token_collector import get_token_collector

    get_token_collector().reset()
    yield
    get_token_collector().reset()


def test_accumulate_session_usage_persists_totals(temp_project_store, reset_collector):
    from praisonai.cli.state.project_sessions import (
        accumulate_session_usage,
        read_session_usage,
    )

    temp_project_store.add_user_message("u1", "hi")

    _track(1000, 500)
    _track(240, 3480)
    usage = accumulate_session_usage("u1", model="gpt-4o-mini")

    assert usage["input_tokens"] == 1240
    assert usage["output_tokens"] == 3980
    assert usage["total_tokens"] == 5220
    assert usage["requests"] == 2
    assert usage["cost"] > 0

    # Persisted and re-readable.
    assert read_session_usage("u1")["total_tokens"] == 5220


def test_accumulate_session_usage_is_cumulative_across_runs(temp_project_store, reset_collector):
    from praisonai.cli.state.project_sessions import accumulate_session_usage

    temp_project_store.add_user_message("u2", "hi")

    _track(100, 200)
    first = accumulate_session_usage("u2", model="gpt-4o-mini")
    assert first["total_tokens"] == 300

    # A second run's usage adds to the first (collector reset internally).
    _track(50, 50)
    second = accumulate_session_usage("u2", model="gpt-4o-mini")
    assert second["total_tokens"] == 400
    assert second["requests"] == 2


def test_accumulate_does_not_count_the_agents_own_save_twice(temp_project_store, reset_collector):
    """The agent saves flat totals before the CLI accumulates the same run."""
    from praisonai.cli.features.cost_tracker import get_pricing
    from praisonai.cli.state.project_sessions import accumulate_session_usage

    price = get_pricing("gpt-4o-mini").calculate_cost(1000, 10)
    temp_project_store.add_user_message("u4", "hi")

    for run in (1, 2):
        _track(1000, 10)
        temp_project_store.update_session_metadata("u4", total_tokens=1010, cost=price)
        usage = accumulate_session_usage("u4", model="gpt-4o-mini")
        assert usage["total_tokens"] == 1010 * run
        assert usage["requests"] == run
        assert usage["cost"] == pytest.approx(price * run, abs=2e-6)


def test_accumulate_keeps_the_cost_the_provider_reported(temp_project_store, reset_collector):
    from praisonai.cli.state.project_sessions import accumulate_session_usage

    temp_project_store.add_user_message("u6", "hi")
    _track(1000, 10)
    temp_project_store.update_session_metadata("u6", total_tokens=1010, cost=0.01)

    usage = accumulate_session_usage("u6", model="gpt-4o-mini")
    assert usage["total_tokens"] == 1010
    assert usage["cost"] == pytest.approx(0.01)


def test_accumulate_keeps_earlier_flat_totals(temp_project_store, reset_collector):
    """The agent has added this run to earlier totals, so they are kept as they are."""
    from praisonai.cli.features.cost_tracker import get_pricing
    from praisonai.cli.state.project_sessions import accumulate_session_usage

    price = get_pricing("gpt-4o-mini").calculate_cost(100, 200)
    temp_project_store.add_user_message("u5", "hi")
    temp_project_store.update_session_metadata("u5", total_tokens=5000, cost=0.5)
    temp_project_store.add_session_usage("u5", total_tokens=300, cost=price)

    for run in (1, 2):
        _track(100, 200)
        if run == 2:
            temp_project_store.add_session_usage("u5", total_tokens=300, cost=price)
        usage = accumulate_session_usage("u5", model="gpt-4o-mini")
        assert usage["total_tokens"] == 5000 + 300 * run
        assert usage["cost"] == pytest.approx(0.5 + price * run, abs=2e-6)


def test_accumulate_adds_a_yaml_run_to_earlier_flat_totals(temp_project_store, reset_collector):
    """YAML agents write no totals, so a small earlier one is not this run."""
    from praisonai.cli.state.project_sessions import accumulate_session_usage

    temp_project_store.add_user_message("u7", "hi")
    temp_project_store.update_session_metadata("u7", total_tokens=100, cost=0.5)
    _track(1000, 10)
    usage = accumulate_session_usage("u7", model="gpt-4o-mini", agent_saves_totals=False)
    assert usage["total_tokens"] == 1110
    assert usage["cost"] > 0.5


def test_rehydrate_restores_usage(temp_project_store, reset_collector):
    from praisonai.cli.session.resume import rehydrate_session
    from praisonai.cli.state.project_sessions import accumulate_session_usage

    temp_project_store.add_user_message("u3", "hi")
    _track(500, 700)
    accumulate_session_usage("u3", model="gpt-4o-mini")

    restored = rehydrate_session("u3")
    assert restored.found is True
    assert restored.usage.get("total_tokens") == 1200


def test_accumulate_prices_per_model(temp_project_store, reset_collector):
    """Multi-model runs are priced per-model, not with a single CLI model."""
    from praisonai.cli.features.cost_tracker import get_pricing
    from praisonai.cli.state.project_sessions import accumulate_session_usage

    temp_project_store.add_user_message("um", "hi")

    _track(1000, 1000, model="gpt-4o-mini")
    _track(1000, 1000, model="gpt-4o")

    # Pass an unrelated CLI model to prove the cost derives from by_model, not it.
    usage = accumulate_session_usage("um", model="gpt-4o-mini")

    expected = get_pricing("gpt-4o-mini").calculate_cost(1000, 1000) + \
        get_pricing("gpt-4o").calculate_cost(1000, 1000)
    assert usage["cost"] == pytest.approx(round(expected, 6))
    assert usage["total_tokens"] == 4000


def test_accumulate_uses_global_store_after_resume(temp_project_store, temp_store, reset_collector):
    """Usage for a globally-stored session accumulates into that same store."""
    from praisonai.cli.state.project_sessions import (
        accumulate_session_usage,
        read_session_usage,
    )

    # Session only exists in the global store (e.g. created by the gateway/TUI).
    temp_store.add_user_message("gonly", "hi")

    _track(100, 200)
    usage = accumulate_session_usage("gonly", model="gpt-4o-mini")
    assert usage["total_tokens"] == 300

    # Persisted into the global store and re-readable from there.
    assert read_session_usage("gonly")["total_tokens"] == 300
    global_meta = temp_store.get_session("gonly").metadata
    assert global_meta.get("usage", {}).get("total_tokens") == 300
    # The project store must NOT have shadow-created the session.
    assert not temp_project_store.session_exists("gonly")


def test_accumulate_prefers_store_holding_usage(temp_project_store, temp_store, reset_collector):
    """A globally-stored session keeps accumulating into the global store even
    when resume shadow-creates a project record without usage (Issue #2421)."""
    from praisonai.cli.state.project_sessions import (
        accumulate_session_usage,
        read_session_usage,
    )

    # Global store holds the real cumulative usage.
    temp_store.add_user_message("gboth", "hi")
    temp_store.update_session_metadata(
        "gboth", usage={"total_tokens": 300, "input_tokens": 100, "output_tokens": 200, "cost": 0.0},
        total_tokens=300,
    )
    # Resume shadow-creates a project record (no usage yet).
    temp_project_store.add_user_message("gboth", "hi")

    _track(50, 50)
    usage = accumulate_session_usage("gboth", model="gpt-4o-mini")

    # Merged into the global record, not restarted from zero in the project one.
    assert usage["total_tokens"] == 400
    assert read_session_usage("gboth")["total_tokens"] == 400
    assert temp_store.get_session("gboth").metadata["usage"]["total_tokens"] == 400


def test_rehydrate_prefers_store_holding_usage(temp_project_store, temp_store, reset_collector):
    """Resume restores the real cumulative usage from whichever store holds it,
    even when an empty project shadow record is found first (Issue #2421)."""
    from praisonai.cli.session.resume import rehydrate_session

    # Real cumulative usage lives in the global store.
    temp_store.add_user_message("rboth", "hi")
    temp_store.update_session_metadata(
        "rboth",
        usage={"total_tokens": 500, "input_tokens": 200, "output_tokens": 300, "cost": 0.01},
        total_tokens=500,
    )
    # A project shadow record exists first but carries no usage.
    temp_project_store.add_user_message("rboth", "hi")

    restored = rehydrate_session("rboth")
    assert restored.found is True
    assert restored.usage.get("total_tokens") == 500


def test_format_usage_footer():
    from praisonai.cli.state.project_sessions import format_usage_footer

    footer = format_usage_footer(
        {"input_tokens": 1240, "output_tokens": 3980, "cost": 0.014}
    )
    assert "1,240 in" in footer
    assert "3,980 out" in footer
    assert "$0.0140" in footer


@pytest.mark.parametrize("agent_saves_totals", [True, False])
def test_a_run_keeps_the_spend_of_chat_turns_since_the_last_run(
    temp_project_store, reset_collector, agent_saves_totals,
):
    from praisonai.cli.state.project_sessions import (
        accumulate_session_usage, read_session_usage,
    )
    store = temp_project_store

    def run():
        _track(100, 50)
        price = 100 * 0.15e-6 + 50 * 0.6e-6
        if agent_saves_totals:
            store.add_session_usage("mix", total_tokens=150, cost=price)
        return accumulate_session_usage("mix", model="gpt-4o-mini", agent_saves_totals=agent_saves_totals)

    store.add_message("mix", "user", "hi")
    first = run()
    store.add_session_usage("mix", total_tokens=1000, cost=0.25)  # a chat turn
    second = run()
    assert (first["total_tokens"], second["total_tokens"]) == (150, 1300)
    assert second["cost"] == pytest.approx(0.25 + 2 * first["cost"], abs=1e-5)
    assert run()["total_tokens"] == 1450
    assert read_session_usage("mix")["total_tokens"] == 1450
