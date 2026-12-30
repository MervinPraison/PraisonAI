"""Responses API usage details must survive the Chat Completion conversion.

The Responses API reports cached and reasoning tokens under
``input_tokens_details`` / ``output_tokens_details``. The conversion to a
ChatCompletion kept only the totals, so token tracking on the native
Responses route always recorded 0 cached and 0 reasoning tokens.
"""

from types import SimpleNamespace

import pytest

from praisonaiagents.llm.openai_client import OpenAIClient
from praisonaiagents.telemetry import token_collector


def _usage(as_dict):
    usage = {
        "input_tokens": 100,
        "output_tokens": 40,
        "total_tokens": 140,
        "input_tokens_details": {"cached_tokens": 64},
        "output_tokens_details": {"reasoning_tokens": 32},
    }
    if as_dict:
        return usage
    return SimpleNamespace(
        input_tokens=100,
        output_tokens=40,
        total_tokens=140,
        input_tokens_details=SimpleNamespace(cached_tokens=64),
        output_tokens_details=SimpleNamespace(reasoning_tokens=32),
    )


def _response(as_dict):
    message = {"type": "message", "content": [{"type": "output_text", "text": "hi"}]}
    if as_dict:
        return {"id": "resp_1", "model": "gpt-4o-mini", "status": "completed",
                "output": [message], "usage": _usage(True)}
    return SimpleNamespace(
        id="resp_1", model="gpt-4o-mini", status="completed", error=None,
        incomplete_details=None, output=[message], usage=_usage(False),
    )


@pytest.mark.parametrize("as_dict", [False, True])
def test_responses_usage_keeps_cached_and_reasoning_tokens(monkeypatch, as_dict):
    collector = token_collector.TokenCollector()
    monkeypatch.setattr(token_collector, "_token_collector", collector)
    client = OpenAIClient(api_key="test-key")
    completion = client._responses_to_chat_completion(_response(as_dict))

    usage = completion.usage
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (100, 40, 140)
    assert usage.prompt_tokens_details.cached_tokens == 64
    assert usage.completion_tokens_details.reasoning_tokens == 32

    client._track_token_usage(completion, "gpt-4o-mini")
    metrics = client.last_token_metrics
    assert metrics.cached_tokens == 64
    assert metrics.reasoning_tokens == 32
    assert collector.get_session_summary()["total_tokens"] == 140


def test_responses_usage_without_details():
    client = OpenAIClient(api_key="test-key")
    response = _response(True)
    response["usage"] = {"input_tokens": 7, "output_tokens": 3, "total_tokens": 10}
    usage = client._responses_to_chat_completion(response).usage
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (7, 3, 10)
    assert usage.prompt_tokens_details is None
    assert usage.completion_tokens_details is None
