"""Cached input tokens are priced at the model's cache rate, as the agent does.

Every amount is worked out by hand from the list prices per 1M tokens:
gpt-4o $2.50 in, $1.25 cached, $10 out; claude-3-5-sonnet $3, $0.30, $15;
gpt-4-turbo $10 in, $30 out and no cache rate.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest

from praisonai_code.cli.features import cost_tracker
from praisonai_code.cli.features.cost_tracker import (
    DEFAULT_PRICING, CostTracker, ModelPricing, get_pricing, price_collected_usage,
)


@pytest.fixture
def collector():
    from praisonaiagents.telemetry.token_collector import get_token_collector

    c = get_token_collector()
    c.reset()
    yield c
    c.reset()


def _track(collector, model, i, cached, o):
    from praisonaiagents.telemetry.token_collector import TokenMetrics

    collector.track_tokens(model, "a", TokenMetrics(input_tokens=i, output_tokens=o, cached_tokens=cached))


@pytest.mark.parametrize("model, cached, expected", [
    ("gpt-4o", 0, 2.60),            # 2.50 + 0.10
    ("gpt-4o", 900_000, 1.475),     # 0.25 + 1.125 + 0.10
    ("gpt-4o", 1_000_000, 1.35),    # 1.25 + 0.10
    ("openai/gpt-4o", 900_000, 1.475),
    ("claude-3-5-sonnet-20241022", 900_000, 0.72),  # 0.30 + 0.27 + 0.15
    ("gpt-4-turbo", 900_000, 10.30),  # no cache rate: 10.00 + 0.30
])
def test_session_cost(collector, model, cached, expected):
    _track(collector, model, 1_000_000, cached, 10_000)
    usage = price_collected_usage(model)
    assert usage == {"in": 1_000_000, "out": 10_000, "cost": pytest.approx(expected)}


@pytest.mark.parametrize("cached, expected", [
    (2_000_000, 1.35),  # more than the input: all of it cached, no more
    (-900_000, 2.60),
    (None, 2.60),
])
def test_bad_cached_counts(cached, expected):
    assert get_pricing("gpt-4o").calculate_cost(1_000_000, 10_000, cached) == pytest.approx(expected)


def test_cached_count_is_optional():
    assert get_pricing("gpt-4o").calculate_cost(1_000_000, 10_000) == pytest.approx(2.60)


@pytest.mark.parametrize("cache_price, expected", [
    ({"cache_read_input_token_cost": 1e-07}, 0.146),  # 0.04 + 0.09 + 0.016
    ({"cache_read_input_token_cost": 0}, 0.056),  # cached input is free: 0.04 + 0.016
    ({}, 0.416),  # 0.40 + 0.016
])
def test_model_priced_from_litellm_data(collector, monkeypatch, cache_price, expected):
    entry = {"input_cost_per_token": 4e-07, "output_cost_per_token": 1.6e-06, **cache_price}
    monkeypatch.setattr(cost_tracker, "_data_file_entry", lambda name: entry if name == "acme-1" else None)
    _track(collector, "acme-1", 1_000_000, 900_000, 10_000)
    assert price_collected_usage()["cost"] == pytest.approx(expected)


def test_unknown_model_stays_unpriced(collector):
    _track(collector, "my-local-model", 1_000_000, 900_000, 10_000)
    assert price_collected_usage()["cost"] is None


@pytest.mark.parametrize("model", [m for m in DEFAULT_PRICING if m != "default"])
def test_cache_rates_match_the_agent(model):
    from praisonaiagents.utils.cost_utils import calculate_llm_cost

    def cached_share(cost):
        return cost(1_000_000, 0, 1_000_000) / cost(1_000_000, 0, 0)

    agent = cached_share(lambda i, o, cached: calculate_llm_cost(i, o, model=model, cached_tokens=cached))
    assert cached_share(get_pricing(model).calculate_cost) == pytest.approx(agent)


def test_custom_price_without_cache_rate_is_flat():
    pricing = ModelPricing("my-custom-model", 1.00, 2.00)
    assert pricing.calculate_cost(1_000_000, 0, 900_000) == pytest.approx(1.00)


def test_each_model_uses_its_own_cache_rate(collector):
    _track(collector, "gpt-4o", 1_000_000, 900_000, 10_000)             # 1.475
    _track(collector, "claude-3-5-sonnet", 1_000_000, 900_000, 10_000)  # 0.72
    _track(collector, "gpt-4-turbo", 100_000, 50_000, 0)                # 1.00
    assert price_collected_usage()["cost"] == pytest.approx(3.195)


def test_cost_tracker_request():
    stats = CostTracker().track_request("gpt-4o", 1_000_000, 10_000, cached_tokens=900_000)
    assert stats.cost == pytest.approx(1.475)


@pytest.mark.parametrize("input_name, output_name", [
    ("prompt_tokens", "completion_tokens"),
    ("input_tokens", "output_tokens"),
])
@pytest.mark.parametrize("as_object", [False, True])
def test_cost_tracker_reads_nested_cache_usage(input_name, output_name, as_object):
    details = {"cached_tokens": 900_000}
    usage = {
        input_name: 1_000_000,
        output_name: 10_000,
        f"{input_name}_details": SimpleNamespace(**details) if as_object else details,
    }
    response = SimpleNamespace(usage=SimpleNamespace(**usage)) if as_object else {"usage": usage}

    stats = CostTracker().track_from_response("gpt-4o", response)

    assert stats.usage.cached_tokens == 900_000
    assert stats.cost == pytest.approx(1.475)


def test_cost_tracker_preserves_explicit_zero_counts():
    usage = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cached_tokens": 0,
        "input_tokens": 1_000_000,
        "output_tokens": 10_000,
        "input_tokens_details": {"cached_tokens": 900_000},
    }

    stats = CostTracker().track_from_response("gpt-4o", {"usage": usage})

    assert stats.usage.total_tokens == stats.usage.cached_tokens == 0
    assert stats.cost == 0.0


def test_saved_session_cost(collector, project):
    from praisonai_code.cli.state.project_sessions import accumulate_session_usage, get_project_session_store

    get_project_session_store().add_message("s1", "user", "hi")
    _track(collector, "gpt-4o", 1_000_000, 900_000, 10_000)
    usage = accumulate_session_usage("s1", "gpt-4o")
    assert (usage["cached_tokens"], usage["cost"]) == (900_000, 1.475)


@pytest.mark.parametrize("saved_tokens, saved_cost, expected", [
    (2_020_000, 5.75, 2.195),
    (2_020_000, 6.0, 6.0),
    (2_019_000, 5.75, 5.75),
])
def test_saved_session_distinguishes_flat_estimate_from_higher_cost(
    collector, project, saved_tokens, saved_cost, expected,
):
    from praisonai_code.cli.state.project_sessions import (
        accumulate_session_usage, get_project_session_store, read_session_usage,
    )

    store = get_project_session_store()
    store.add_message("s1", "user", "hi")
    store.update_session_metadata("s1", total_tokens=saved_tokens, cost=saved_cost)
    _track(collector, "gpt-4o", 1_000_000, 900_000, 10_000)
    _track(collector, "claude-3-5-sonnet", 1_000_000, 900_000, 10_000)

    usage = accumulate_session_usage("s1", "gpt-4o")

    assert usage["total_tokens"] == 2_020_000
    assert usage["requests"] == 2
    assert usage["cost"] == pytest.approx(expected)
    assert read_session_usage("s1") == usage


def test_saved_session_preserves_free_cache_rate(collector, project, monkeypatch):
    from praisonai_code.cli.state.project_sessions import (
        accumulate_session_usage, get_project_session_store, read_session_usage,
    )

    entry = {
        "input_cost_per_token": 4e-07,
        "output_cost_per_token": 1.6e-06,
        "cache_read_input_token_cost": 0,
    }
    monkeypatch.setattr(
        cost_tracker, "_data_file_entry", lambda name: entry if name == "acme-1" else None,
    )
    store = get_project_session_store()
    store.add_message("s1", "user", "hi")
    store.update_session_metadata("s1", total_tokens=1_000_000, cost=0.4)
    _track(collector, "acme-1", 1_000_000, 1_000_000, 0)

    usage = accumulate_session_usage("s1", "acme-1")

    assert usage["cost"] == 0.0
    assert read_session_usage("s1") == usage

    # The agent writes the latest run's flat totals before the CLI accumulates.
    store.update_session_metadata("s1", total_tokens=1_000_000, cost=0.4)
    _track(collector, "acme-1", 1_000_000, 0, 0)
    assert read_session_usage("s1")["cost"] == 0.0
    assert accumulate_session_usage("s1", "acme-1")["cost"] == 0.4


def test_a_chat_between_two_discounted_runs_keeps_its_cost(collector, project):
    from praisonai_code.cli.state.project_sessions import accumulate_session_usage, get_project_session_store

    store = get_project_session_store()
    store.add_message("s1", "user", "hi")

    def run():
        _track(collector, "gpt-4o", 1_000_000, 900_000, 10_000)
        store.add_session_usage("s1", total_tokens=1_010_000, cost=1.475)  # the agent saved the discounted price
        return accumulate_session_usage("s1", "gpt-4o")

    assert run()["cost"] == pytest.approx(1.475)
    store.add_session_usage("s1", total_tokens=1000, cost=0.5)
    usage = run()
    assert usage["total_tokens"] == 2_021_000
    assert usage["cost"] == pytest.approx(3.45)


# OpenAI counts cached tokens inside the input. Anthropic counts them beside it,
# and litellm adds them to ``prompt_tokens`` before the collector sees them.
ANSWERS = {
    "/v1/chat/completions": {
        "id": "x", "object": "chat.completion", "created": 1, "model": "gpt-4o",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "hello"}}],
        "usage": {"prompt_tokens": 1_000_000, "completion_tokens": 10_000, "total_tokens": 1_010_000,
                  "prompt_tokens_details": {"cached_tokens": 900_000}},
    },
    "/v1/responses": {
        "id": "resp_1", "object": "response", "created_at": 1, "model": "gpt-4o", "status": "completed",
        "output": [{"type": "message", "id": "m", "role": "assistant", "status": "completed",
                    "content": [{"type": "output_text", "text": "hello", "annotations": []}]}],
        "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
        "usage": {"input_tokens": 1_000_000, "output_tokens": 10_000, "total_tokens": 1_010_000,
                  "input_tokens_details": {"cached_tokens": 900_000},
                  "output_tokens_details": {"reasoning_tokens": 0}},
    },
    "/v1/messages": {
        "id": "x", "type": "message", "role": "assistant", "model": "claude-3-5-sonnet-20241022",
        "content": [{"type": "text", "text": "hello"}], "stop_reason": "end_turn", "stop_sequence": None,
        "usage": {"input_tokens": 100_000, "cache_read_input_tokens": 900_000,
                  "cache_creation_input_tokens": 0, "output_tokens": 10_000},
    },
}


@pytest.fixture
def provider():
    """A local server that answers in the shape of the endpoint it is asked on."""
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["content-length"]))
            self.server.paths.append(self.path)
            body = json.dumps(ANSWERS[self.path]).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    httpd.paths = []
    httpd.url = f"http://127.0.0.1:{httpd.server_address[1]}"
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd
    httpd.shutdown()
    httpd.server_close()


@pytest.mark.parametrize("model, endpoint, expected", [
    ("gpt-4o", "/v1/chat/completions", 1.475),
    ("gpt-4o", "/v1/responses", 1.475),
    ("anthropic/claude-3-5-sonnet-20241022", "/v1/messages", 0.72),
])
def test_provider_answer_to_cost_command(collector, provider, project, monkeypatch, model, endpoint, expected):
    from praisonaiagents import Agent
    from praisonai_code.cli.commands.code import _collect_print_usage
    from praisonai_code.cli.interactive.async_tui import AsyncTUI, AsyncTUIConfig
    from praisonai_code.cli.state.project_sessions import (
        accumulate_session_usage, apply_cli_session_continuity, read_session_usage,
    )

    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    options = {}
    if endpoint == "/v1/chat/completions":  # the agent's own OpenAI client
        monkeypatch.setenv("OPENAI_API_KEY", "test")
        monkeypatch.delenv("OPENAI_API_BASE", raising=False)
        monkeypatch.setenv("OPENAI_BASE_URL", f"{provider.url}/v1")
    else:  # litellm
        base_url = provider.url if endpoint == "/v1/messages" else f"{provider.url}/v1"
        options = {"api_key": "test", "base_url": base_url}
    agent = Agent(name="a", instructions="Say hello.", llm=model, **options)
    apply_cli_session_continuity(agent, "provider-session", auto_save="provider-session")
    assert agent.chat("hi", stream=False) == "hello"
    assert provider.paths == [endpoint]

    tui = AsyncTUI(config=AsyncTUIConfig(model=model))
    tui._handle_command("/cost")
    assert "Total tokens:   1010000" in tui.messages[-1].content
    assert f"${expected:.4f}" in tui.messages[-1].content
    tui._refresh_usage_status()
    assert f"${expected:.4f}" in tui._status_bar_text()
    assert _collect_print_usage(model) == {"in": 1_000_000, "out": 10_000, "cost": pytest.approx(expected)}
    if endpoint != "/v1/responses":  # the agent does not read ``input_tokens_details`` yet
        assert agent._total_cost == pytest.approx(expected)

    usage = accumulate_session_usage("provider-session", model)
    assert usage["cost"] == pytest.approx(expected)
    assert read_session_usage("provider-session") == usage
