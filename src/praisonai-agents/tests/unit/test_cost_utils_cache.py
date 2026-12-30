"""Cache-aware and provider-reported cost accounting (issue #5995)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from praisonaiagents.utils.cost_utils import _estimate_cost, calculate_llm_cost


def test_no_cache_data_keeps_flat_pricing():
    # 1M in @ 0.15 + 1M out @ 0.60
    assert calculate_llm_cost(1_000_000, 1_000_000, "gpt-4o-mini") == pytest.approx(0.75)


def test_cached_tokens_priced_at_cache_read_rate():
    # 1M prompt of which 800k cached at 50%: (200k + 400k) * 2.50/1M
    cost = calculate_llm_cost(1_000_000, 0, "gpt-4o", cached_tokens=800_000)
    assert cost == pytest.approx(1.5)


def test_cached_tokens_read_from_openai_style_response():
    usage = SimpleNamespace(
        prompt_tokens=1_000_000,
        completion_tokens=0,
        prompt_tokens_details=SimpleNamespace(cached_tokens=1_000_000),
    )
    cost = calculate_llm_cost(1_000_000, 0, "gpt-4o", response=SimpleNamespace(usage=usage))
    assert cost == pytest.approx(1.25)


def test_anthropic_cache_read_and_write_from_dict_response():
    response = {
        "usage": {
            "prompt_tokens": 1_000_000,
            "cache_read_input_tokens": 500_000,
            "cache_creation_input_tokens": 100_000,
        }
    }
    # 400k * 1 + 500k * 0.1 + 100k * 1.25 = 575k tokens @ 3.00/1M
    cost = calculate_llm_cost(1_000_000, 0, "claude-3-5-sonnet-20241022", response=response)
    assert cost == pytest.approx(1.725)


@pytest.mark.parametrize("as_dict", [True, False])
def test_cached_tokens_read_from_responses_api_usage(as_dict):
    # litellm's Responses route hands over the API's own field names.
    usage = {
        "input_tokens": 1_000_000,
        "output_tokens": 10_000,
        "input_tokens_details": {"cached_tokens": 900_000},
    }
    if not as_dict:
        details = SimpleNamespace(cached_tokens=900_000)
        usage = SimpleNamespace(input_tokens=1_000_000, output_tokens=10_000, input_tokens_details=details)
    response = {"usage": usage} if as_dict else SimpleNamespace(usage=usage)
    # 100k @ 2.50 + 900k @ 1.25 + 10k @ 10.00
    assert calculate_llm_cost(1_000_000, 10_000, "gpt-4o", response=response) == pytest.approx(1.475)


@pytest.mark.parametrize("details", ["prompt_tokens_details", "input_tokens_details"])
def test_openai_cache_writes_priced_at_cache_write_rate(details):
    usage = {details: {"cached_tokens": 600_000, "cache_write_tokens": 200_000}}
    # gpt-5.6 at 4.00/1M: 200k * 1 + 600k * 0.1 + 200k * 1.25 = 510k tokens
    cost = calculate_llm_cost(1_000_000, 0, "gpt-5.6", response={"usage": usage})
    assert cost == pytest.approx(2.04)


@pytest.mark.parametrize("prefix", ["prompt", "input"])
def test_fast_path_usage_is_read_without_loading_the_sdk(monkeypatch, prefix):
    from praisonaiagents.llm import _fast_views

    usage = {f"{prefix}_tokens": 1_000_000, f"{prefix}_tokens_details": {"cached_tokens": 900_000}}
    if prefix == "prompt":
        response = _fast_views.FastView({"usage": usage})
    else:
        response = _fast_views.ResponseView({"usage": usage}, "Response")
    counts = response.usage  # the cost helpers get this view, without a cache-write count

    def no_sdk(*args, **kwargs):
        raise AssertionError("built an openai SDK object to price a response")

    monkeypatch.setattr(_fast_views, "build_sdk_object", no_sdk)
    # 100k @ 2.50 + 900k @ 1.25
    cost = _estimate_cost(1_000_000, 0, "gpt-4o", SimpleNamespace(usage=counts), False, None, None)
    assert cost == pytest.approx(1.375)


def test_cached_tokens_clamped_to_prompt_tokens():
    assert calculate_llm_cost(100, 0, "gpt-4o", cached_tokens=10_000) == pytest.approx(
        calculate_llm_cost(100, 0, "gpt-4o", cached_tokens=100)
    )


def test_unknown_model_cache_defaults_to_input_rate():
    assert calculate_llm_cost(1_000_000, 0, "some-model", cached_tokens=500_000) == pytest.approx(1.0)


def test_reported_cost_above_estimate_wins():
    # Estimate is 12.5 (1M in @ 2.50 + 1M out @ 10.00); provider says more
    usage = SimpleNamespace(prompt_tokens=1_000_000, completion_tokens=1_000_000, cost=20.0)
    cost = calculate_llm_cost(1_000_000, 1_000_000, "gpt-4o", response=SimpleNamespace(usage=usage))
    assert cost == pytest.approx(20.0)


def test_tiny_reported_cost_cannot_undercut_estimate():
    # A misreporting endpoint/proxy must not shrink spend below the estimate
    usage = SimpleNamespace(prompt_tokens=1_000_000, completion_tokens=1_000_000, cost=1e-6)
    response = SimpleNamespace(usage=usage, _hidden_params={"response_cost": 1e-6})
    cost = calculate_llm_cost(1_000_000, 1_000_000, "gpt-4o", response=response)
    assert cost == pytest.approx(12.5)


def test_tiny_reported_cost_undercut_does_not_disable_budget_guard():
    from praisonaiagents import Agent

    agent = Agent(name="b", instructions="x", llm="gpt-4o")
    response = SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=1_000_000, completion_tokens=0, cost=1e-9)
    )
    assert agent._calculate_llm_cost(1_000_000, 0, response=response) == pytest.approx(2.5)


def test_tiny_reported_cost_is_not_rounded_to_zero():
    # Estimate for 1 token rounds to 0.0; the reported 2e-7 must survive
    usage = SimpleNamespace(prompt_tokens=1, completion_tokens=0, cost=2e-7)
    cost = calculate_llm_cost(1, 0, "gpt-4o-mini", response=SimpleNamespace(usage=usage))
    assert cost == pytest.approx(2e-7)
    assert cost > 0


def test_reported_zero_cost_falls_back_to_estimate():
    # A 0.0 from an unpriced model/proxy must not disable the budget guard
    response = SimpleNamespace(usage=SimpleNamespace(cost=0.0), _hidden_params={"response_cost": 0.0})
    assert calculate_llm_cost(1_000_000, 1_000_000, "unknown-model", response=response) == pytest.approx(4.0)


def test_reported_zero_cost_does_not_disable_budget_guard():
    from praisonaiagents import Agent

    agent = Agent(name="b", instructions="x", llm="custom-proxy-model")
    response = SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=1_000_000, completion_tokens=0, cost=0.0)
    )
    assert agent._calculate_llm_cost(1_000_000, 0, response=response) > 0


def test_mock_response_does_not_leak_into_cost():
    assert calculate_llm_cost(1_000_000, 0, "gpt-4o-mini", response=MagicMock()) == pytest.approx(0.15)


def test_agent_accounting_uses_cached_tokens():
    from praisonaiagents import Agent

    agent = Agent(name="t", instructions="x", llm="gpt-4o")
    usage = SimpleNamespace(
        prompt_tokens=1_000_000,
        completion_tokens=0,
        prompt_tokens_details=SimpleNamespace(cached_tokens=1_000_000),
    )
    response = SimpleNamespace(usage=usage)
    assert agent._calculate_llm_cost(1_000_000, 0, response=response) == pytest.approx(1.25)


def test_litellm_usage_carries_cache_counts():
    from praisonaiagents.utils.cost_utils import _litellm_usage

    usage = _litellm_usage(1_000, 10, 800, 100)
    assert usage["prompt_tokens_details"]["cached_tokens"] == 800
    assert usage["cache_read_input_tokens"] == 800
    assert usage["cache_creation_input_tokens"] == 100


def test_streamed_response_keeps_cache_and_reported_cost():
    from praisonaiagents.llm.openai_client import process_stream_chunks

    delta = SimpleNamespace(content="hi", tool_calls=None)
    content = SimpleNamespace(
        id="c", created=0, model="gpt-4o", system_fingerprint=None, usage=None,
        choices=[SimpleNamespace(delta=delta, finish_reason="stop")],
    )
    usage_chunk = SimpleNamespace(
        id="c", created=0, model="gpt-4o", system_fingerprint=None, choices=[],
        usage=SimpleNamespace(
            prompt_tokens=1_000_000, completion_tokens=0,
            prompt_tokens_details=SimpleNamespace(cached_tokens=1_000_000),
        ),
    )
    combined = process_stream_chunks([content, usage_chunk])
    assert combined.usage.prompt_tokens_details.cached_tokens == 1_000_000
    assert calculate_llm_cost(1_000_000, 0, "gpt-4o", response=combined) == pytest.approx(1.25)

    usage_chunk.usage.cost = 2.0
    combined = process_stream_chunks([content, usage_chunk])
    assert calculate_llm_cost(1_000_000, 0, "gpt-4o", response=combined) == pytest.approx(2.0)
