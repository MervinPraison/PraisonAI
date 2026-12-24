"""What the real OpenAI service showed: an account without credit is refused on both
endpoints, and a streamed gpt-4* call must not import litellm before its first request."""
from contextlib import nullcontext
from types import SimpleNamespace

import openai
import pytest
from openai import _base_client

import praisonaiagents.llm.model_capabilities as mc
from praisonaiagents.llm.error_classifier import ErrorCategory, classify_error
from praisonaiagents.llm.openai_client import OpenAIClient, _normalize_chat_params

# The HTTP library the installed openai SDK uses; only one of the two may be installed.
httpx = getattr(_base_client, "httpx2", None) or _base_client.httpx

# As api.openai.com answered on 2026-12-24.
NO_CREDIT = {"code": "credit_balance_exhausted", "type": "insufficient_quota", "param": None,
             "message": "You have no credits remaining. Add credits to continue using the API."}
RATE_LIMITED = {"code": "rate_limit_exceeded", "type": "requests", "param": None, "message": "Rate limit reached."}
NOT_FOUND = {"code": None, "type": "invalid_request_error", "param": None, "message": "Invalid URL (POST /v1/responses)"}


def _error(body):
    kind, status = (openai.NotFoundError, 404) if body is NOT_FOUND else (openai.RateLimitError, 429)
    request = httpx.Request("POST", "https://api.openai.com/v1/responses")
    return kind(body["message"], response=httpx.Response(status, request=request), body=body)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async", "sync_stream", "async_stream"])
@pytest.mark.parametrize("body,expected", [
    (NO_CREDIT, ["responses"]), (RATE_LIMITED, ["responses", "chat"]), (NOT_FOUND, ["responses", "chat"])])
async def test_no_credit_is_not_sent_to_chat_completions(mode, body, expected, monkeypatch):
    monkeypatch.setattr(OpenAIClient, "_use_responses_api", lambda self, model: True)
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
    # The stream helpers log a rate limit and return None; every other case raises.
    quiet = mode.endswith("stream") and body is RATE_LIMITED
    with nullcontext() if quiet else pytest.raises(openai.APIStatusError):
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
