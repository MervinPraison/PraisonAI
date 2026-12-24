"""What the real OpenAI service showed: an account without credit is refused on both
endpoints, and a streamed gpt-4* call must not import litellm before its first request."""
from contextlib import nullcontext

import httpx
import openai
import pytest
from types import SimpleNamespace

import praisonaiagents.llm.model_capabilities as mc
from praisonaiagents.llm.error_classifier import ErrorCategory, classify_error
from praisonaiagents.llm.openai_client import OpenAIClient, _normalize_chat_params

# As api.openai.com answered on 2026-12-24.
NO_CREDIT = {"code": "credit_balance_exhausted", "type": "insufficient_quota", "param": None,
             "message": "You have no credits remaining. Add credits to continue using the API."}
RATE_LIMITED = {"code": "rate_limit_exceeded", "type": "requests", "param": None, "message": "Rate limit reached."}


def _error(body):
    request = httpx.Request("POST", "https://api.openai.com/v1/responses")
    return openai.RateLimitError(body["message"], response=httpx.Response(429, request=request), body=body)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async", "sync_stream", "async_stream"])
@pytest.mark.parametrize("body,expected", [(NO_CREDIT, ["responses"]), (RATE_LIMITED, ["responses", "chat"])])
async def test_no_credit_is_not_sent_to_chat_completions(mode, body, expected, monkeypatch):
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    calls = []

    def refuse(endpoint):
        def create(**kwargs):
            calls.append(endpoint)
            raise _error(body)

        async def acreate(**kwargs):
            create()
        return acreate if mode.startswith("async") else create

    fake = SimpleNamespace(responses=SimpleNamespace(create=refuse("responses")),
                           chat=SimpleNamespace(completions=SimpleNamespace(create=refuse("chat"))))
    client = OpenAIClient(api_key="sk-test-not-real")
    client._sync_client = client._async_client = fake
    messages = [{"role": "user", "content": "hi"}]
    # The stream helpers log a provider error and return None; the plain calls raise it.
    with nullcontext() if mode.endswith("stream") else pytest.raises(openai.RateLimitError):
        if mode == "sync":
            client.create_completion(messages, model="gpt-5.4-nano")
        elif mode == "async":
            await client.acreate_completion(messages, model="gpt-5.4-nano")
        elif mode == "sync_stream":
            client.process_stream_response(messages, model="gpt-5.4-nano")
        else:
            await client.process_stream_response_async(messages, model="gpt-5.4-nano")
    assert calls == expected


@pytest.mark.parametrize("field", ["code", "type"])
def test_no_credit_is_permanent(field):
    assert classify_error(_error({**RATE_LIMITED, field: NO_CREDIT[field]})) is ErrorCategory.PERMANENT


@pytest.mark.parametrize("model", ["gpt-4o-mini", "gpt-4.1-mini", "openai/gpt-4o", "gpt-3.5-turbo"])
def test_gpt4_sampling_check_does_not_load_litellm(model, monkeypatch):
    def load():
        raise AssertionError("litellm was loaded")

    monkeypatch.setattr(mc, "_get_litellm", load)
    mc.is_reasoning_model.cache_clear()
    params = _normalize_chat_params({"model": model, "messages": [], "temperature": 0.5, "max_tokens": 5})
    assert params["temperature"] == 0.5 and params["max_tokens"] == 5
