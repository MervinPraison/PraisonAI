"""Unit tests for OpenAICompatProvider handling of advertised claude-sonnet-5-5."""

from __future__ import annotations

from types import SimpleNamespace

import litellm

from praisonai.endpoints.providers.openai_compat import OpenAICompatProvider


def _fake_completion_response(model: str = "anthropic/claude-sonnet-5-5"):
    return SimpleNamespace(
        id="chatcmpl-test",
        model=model,
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(role="assistant", content="hello", tool_calls=None),
                finish_reason="stop",
            )
        ],
        usage=SimpleNamespace(prompt_tokens=5, completion_tokens=3, total_tokens=8),
    )


def test_the_model_list_offers_no_ended_model():
    models = OpenAICompatProvider()._handle_models().data["data"]
    ids = {model["id"] for model in models}
    assert {"gpt-6-luna", "claude-sonnet-5-5"} <= ids
    assert not ids & {"gpt-4o", "gpt-4o-mini", "gpt-3.5-turbo"}


def test_openai_compat_chat_completions_prefixes_claude_sonnet_5_5_and_omits_temperature(monkeypatch):
    seen = {}

    def fake_completion(**kwargs):
        seen.update(kwargs)
        return _fake_completion_response(kwargs["model"])

    monkeypatch.setattr(litellm, "completion", fake_completion)

    provider = OpenAICompatProvider()
    result = provider._handle_chat_completions(
        {
            "model": "claude-sonnet-5-5",
            "messages": [{"role": "user", "content": "Say hi"}],
        }
    )

    assert result.ok, result.error
    assert seen["model"] == "anthropic/claude-sonnet-5-5"
    assert "temperature" not in seen


def test_openai_compat_chat_completions_rejects_sampling_params_for_claude_sonnet_5_5(monkeypatch):
    called = False

    def fake_completion(**kwargs):
        nonlocal called
        called = True
        return _fake_completion_response(kwargs["model"])

    monkeypatch.setattr(litellm, "completion", fake_completion)

    provider = OpenAICompatProvider()
    result = provider._handle_chat_completions(
        {
            "model": "claude-sonnet-5-5",
            "messages": [{"role": "user", "content": "Say hi"}],
            "temperature": 0.5,
        }
    )

    assert result.ok is False
    assert "does not support sampling parameters" in (result.error or "")
    assert called is False


def test_openai_compat_chat_completions_preserves_temperature_for_other_models(monkeypatch):
    seen = {}

    def fake_completion(**kwargs):
        seen.update(kwargs)
        return _fake_completion_response(kwargs["model"])

    monkeypatch.setattr(litellm, "completion", fake_completion)

    provider = OpenAICompatProvider()
    result = provider._handle_chat_completions(
        {
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "Say hi"}],
        }
    )

    assert result.ok, result.error
    assert seen["model"] == "gpt-4o-mini"
    assert seen["temperature"] == 1.0
