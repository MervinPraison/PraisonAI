"""Status bar shows live context-window usage and session cost (Issue #6357)."""

import pytest

from praisonai_code.cli.features.cost_tracker import get_pricing
from praisonai_code.cli.interactive.async_tui import AsyncTUI, AsyncTUIConfig


@pytest.fixture
def collector():
    from praisonaiagents.telemetry.token_collector import get_token_collector

    c = get_token_collector()
    c.reset()
    yield c
    c.reset()


def _track(collector, model="gpt-4o-mini", i=1000, o=100):
    from praisonaiagents.telemetry.token_collector import TokenMetrics

    collector.track_tokens(model, "a", TokenMetrics(input_tokens=i, output_tokens=o))


def test_no_usage_renders_original_bar(collector):
    tui = AsyncTUI(config=AsyncTUIConfig(model="gpt-4o-mini"))
    tui._refresh_usage_status()
    bar = tui._status_bar_text()
    assert bar == f" ? for help | PageUp/Down to scroll  |  gpt-4o-mini  |  Session: {tui.session_id} "


def test_mid_session_shows_context_and_cost(collector):
    tui = AsyncTUI(config=AsyncTUIConfig(model="gpt-4o-mini"))
    tui._conversation_history = [
        {"role": "user", "content": "hello " * 200},
        {"role": "assistant", "content": "world " * 200},
    ]
    _track(collector)
    tui._refresh_usage_status()
    bar = tui._status_bar_text()
    expected = get_pricing("gpt-4o-mini").calculate_cost(1000, 100)
    assert "ctx " in bar and "/128.0k (" in bar
    assert f"1.1k tok ${expected:.4f}" in bar
    assert bar.isascii()


def test_show_cost_false_hides_cost(collector):
    tui = AsyncTUI(config=AsyncTUIConfig(model="gpt-4o-mini", show_cost=False))
    _track(collector)
    tui._refresh_usage_status()
    bar = tui._status_bar_text()
    assert "1.1k tok" in bar
    assert "$" not in bar


def test_unpriced_model_hides_cost(collector):
    tui = AsyncTUI(config=AsyncTUIConfig(model="totally-unknown-model-xyz"))
    _track(collector, model="totally-unknown-model-xyz")
    tui._refresh_usage_status()
    bar = tui._status_bar_text()
    assert "1.1k tok" in bar
    assert "$" not in bar


def test_context_failure_degrades_gracefully(collector, monkeypatch):
    tui = AsyncTUI(config=AsyncTUIConfig(model="gpt-4o-mini"))
    tui._conversation_history = [{"role": "user", "content": "hi"}]

    def boom():
        raise RuntimeError("no context package")

    monkeypatch.setattr(tui, "_get_context_manager", boom)
    tui._refresh_usage_status()
    assert "ctx" not in tui._status_bar_text()


def test_new_conversation_clears_readout(collector):
    tui = AsyncTUI(config=AsyncTUIConfig(model="gpt-4o-mini"))
    _track(collector)
    tui._refresh_usage_status()
    assert "tok" in tui._status_bar_text()
    tui._handle_command("/new")
    tui._refresh_usage_status()
    assert "tok" not in tui._status_bar_text()


def test_later_probe_replaces_a_stale_budgeter_window(collector, monkeypatch):
    import praisonaiagents.context.budgeter as budgeter

    monkeypatch.setattr(budgeter, "resolved_model_limit", lambda model: 131072)
    tui = AsyncTUI(config=AsyncTUIConfig(model="llama3.1"))
    tui._conversation_history = [{"role": "user", "content": "hello " * 200}]
    tui._refresh_usage_status()
    assert "/131.1k (" in tui._usage_status


def test_unknown_model_limit_hides_fallback(collector):
    tui = AsyncTUI(config=AsyncTUIConfig(model="totally-unknown-model-xyz"))
    tui._conversation_history = [{"role": "user", "content": "hello " * 200}]
    tui._refresh_usage_status()
    bar = tui._status_bar_text()
    assert "ctx " in bar
    assert "/128.0k" not in bar and "%" not in bar


def test_narrow_terminal_keeps_cost_visible(collector):
    tui = AsyncTUI(config=AsyncTUIConfig(model="gpt-4o-mini"))
    tui._conversation_history = [{"role": "user", "content": "hello " * 600}]
    _track(collector)
    tui._refresh_usage_status()
    wide = tui._status_bar_text()
    assert len(wide) > 80  # precondition: would overflow
    bar = tui._status_bar_text(80)
    assert len(bar) <= 80
    assert "tok $" in bar and "ctx " in bar
    assert "PageUp" not in bar
    # Wide terminals keep the full bar.
    assert tui._status_bar_text(200) == wide



def test_unset_model_uses_context_manager_default_limit(collector, monkeypatch):
    # _get_context_manager falls back to gpt-6-luna; its limit is known (922k).
    monkeypatch.delenv("OPENAI_MODEL_NAME", raising=False)
    tui = AsyncTUI(config=AsyncTUIConfig(model=None))
    tui._conversation_history = [{"role": "user", "content": "hello " * 200}]
    tui._refresh_usage_status()
    assert "/922.0k (" in tui._usage_status


def test_unset_model_respects_openai_model_name_env(collector, monkeypatch):
    monkeypatch.setenv("OPENAI_MODEL_NAME", "gpt-4o-mini")
    tui = AsyncTUI(config=AsyncTUIConfig(model=None))
    tui._conversation_history = [{"role": "user", "content": "hello " * 200}]
    tui._refresh_usage_status()
    assert tui._get_context_manager().model == "gpt-4o-mini"
    assert "/128.0k (" in tui._usage_status
