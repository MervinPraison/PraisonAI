"""The text completion default works through the supported provider API."""

import json
from types import SimpleNamespace

import httpx
import litellm
import pytest

from praisonai.capabilities import completions
from praisonai.endpoints.providers.openai_compat import OpenAICompatProvider


@pytest.fixture
async def provider_requests(monkeypatch, request):
    monkeypatch.setenv("OPENAI_API_KEY", f"sk-test-{request.node.name}")
    monkeypatch.setenv("OPENAI_API_BASE", "https://openai.invalid/v1")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    requests = []

    def reply(request):
        assert request.url.path == "/v1/chat/completions"
        requests.append(json.loads(request.content))
        return httpx.Response(200, json={
            "object": "chat.completion",
            "id": "chatcmpl-1",
            "created": 1,
            "model": "gpt-5.6-terra",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop",
            }],
        })

    transport = httpx.MockTransport(reply)
    with httpx.Client(transport=transport) as sync_client:
        async with httpx.AsyncClient(transport=transport) as async_client:
            monkeypatch.setattr(litellm, "client_session", sync_client)
            monkeypatch.setattr(litellm, "aclient_session", async_client)
            yield requests


def test_default_completion_uses_supported_chat_transport(provider_requests):
    result = completions.text_completion("Say hi", temperature=0.8, max_tokens=10)

    assert result.content == "ok"
    assert len(provider_requests) == 1
    assert provider_requests[0]["model"] == "gpt-5.6-terra"
    assert provider_requests[0]["temperature"] == 0.8
    assert provider_requests[0]["max_completion_tokens"] == 10
    assert provider_requests[0]["reasoning_effort"] == "none"


async def test_async_default_completion_uses_supported_chat_transport(provider_requests):
    result = await completions.atext_completion("Say hi")

    assert result.content == "ok"
    assert len(provider_requests) == 1
    assert provider_requests[0]["messages"] == [{"role": "user", "content": "Say hi"}]


def test_openai_compat_completions_retains_text_response_shape(provider_requests):
    provider = OpenAICompatProvider()
    result = provider._handle_completions({"prompt": "Say hi"})
    endpoint = next(ep for ep in provider.list_endpoints() if ep.name == "completions")

    assert result.ok, result.error
    assert result.data["model"] == "gpt-5.6-terra"
    assert result.data["choices"][0]["text"] == "ok"
    assert endpoint.input_schema["properties"]["model"]["default"] == result.data["model"]


def test_explicit_legacy_model_keeps_text_completion_route(monkeypatch):
    seen = {}

    def fake(**kwargs):
        seen.update(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(text="ok")])

    monkeypatch.setattr(litellm, "text_completion", fake)

    assert completions.text_completion("Say hi", model="vendor/legacy-model").content == "ok"
    assert seen["model"] == "vendor/legacy-model"
