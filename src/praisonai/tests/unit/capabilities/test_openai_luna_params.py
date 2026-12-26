"""Requests the GPT-6 Luna defaults put on the wire, and the ones left alone."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import litellm
import pytest

from praisonai.adapters.rerankers import LLMReranker
from praisonai.capabilities import completions, guardrails, rag, responses
from praisonai.capabilities._openai_params import prepare_chat_options
from praisonai.endpoints.providers.openai_compat import OpenAICompatProvider

MESSAGES = [{"role": "user", "content": "Say hi"}]
TOOLS = [{"type": "function", "function": {
    "name": "lookup", "parameters": {"type": "object", "properties": {}},
}}]
ANSWER = '{"passed": true, "violations": []}'


@pytest.fixture
async def sent(monkeypatch, request):
    """JSON bodies LiteLLM sends; nothing leaves the process."""
    monkeypatch.setenv("OPENAI_API_KEY", f"sk-test-{request.node.name}")
    for name in ("OPENAI_API_BASE", "OPENAI_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    bodies = []

    def reply(request):
        body = json.loads(request.content)
        bodies.append(body)
        return httpx.Response(200, json={
            "id": "chatcmpl-1", "object": "chat.completion", "created": 1, "model": body["model"],
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": ANSWER}}],
        })

    transport = httpx.MockTransport(reply)
    with httpx.Client(transport=transport) as sync_client:
        async with httpx.AsyncClient(transport=transport) as async_client:
            monkeypatch.setattr(litellm, "client_session", sync_client)
            monkeypatch.setattr(litellm, "aclient_session", async_client)
            yield bodies


def _params(body):
    return {k: v for k, v in body.items() if k not in ("messages", "stream")}


async def test_chat_completion_default_sends_what_luna_accepts(sent):
    options = dict(messages=MESSAGES, max_tokens=20, temperature=0.3, tools=TOOLS)
    completions.chat_completion(**options)
    await completions.achat_completion(**options)

    for body in sent:
        assert _params(body) == {
            "model": "gpt-6-luna", "reasoning_effort": "none",
            "max_completion_tokens": 20, "temperature": 0.3, "tools": TOOLS,
        }
    assert len(sent) == 2


def test_chat_completion_omits_the_default_temperature(sent):
    completions.chat_completion(MESSAGES)

    assert _params(sent[0]) == {"model": "gpt-6-luna", "reasoning_effort": "none"}


def test_a_chosen_reasoning_effort_is_kept(sent):
    completions.chat_completion(MESSAGES, reasoning_effort="high", max_tokens=500)

    assert _params(sent[0]) == {
        "model": "gpt-6-luna", "reasoning_effort": "high", "max_completion_tokens": 500,
    }


def test_sampling_options_luna_refuses_are_left_out(sent):
    completions.chat_completion(MESSAGES, temperature=0.2, presence_penalty=0.5, frequency_penalty=0.5)
    completions.chat_completion(MESSAGES, temperature=0.2, top_p=0.5, reasoning_effort="high")

    assert _params(sent[0]) == {"model": "gpt-6-luna", "reasoning_effort": "none", "temperature": 0.2}
    assert _params(sent[1]) == {"model": "gpt-6-luna", "reasoning_effort": "high"}


def test_stop_is_left_out_because_luna_refuses_it(sent):
    completions.chat_completion(MESSAGES, stop=["END"])

    assert _params(sent[0]) == {"model": "gpt-6-luna", "reasoning_effort": "none"}


def test_a_custom_endpoint_receives_the_callers_sampling_options(sent, monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:8000/v1")
    completions.chat_completion(MESSAGES, temperature=0.2, top_p=0.5, stop=["END"])

    assert _params(sent[0]) == {
        "model": "gpt-6-luna", "temperature": 0.2, "top_p": 0.5, "stop": ["END"],
        "reasoning_effort": "none",  # the server may be a gateway to OpenAI
    }


def test_another_model_keeps_its_request(sent):
    completions.chat_completion(MESSAGES, model="gpt-4o-mini", max_tokens=20)

    assert _params(sent[0]) == {"model": "gpt-4o-mini", "temperature": 1.0, "max_tokens": 20}


@pytest.mark.parametrize("options", [
    {"model": "gpt-4o-mini", "max_tokens": 5, "temperature": 0.1},
    {"model": "azure/gpt-6-luna", "max_tokens": 5},
    {"model": "gpt-6-luna", "custom_llm_provider": "azure", "max_tokens": 5},
    {"model": "openai/gpt-6-luna", "api_base": "http://localhost:8000/v1", "reasoning_effort": "low"},
])
def test_other_models_and_a_chosen_effort_are_untouched(options):
    assert prepare_chat_options(options) == options


@pytest.mark.parametrize("bases", [
    {"api_base": "http://localhost:8000/v1"},
    {"api_base": "https://api.openai.com/v1", "base_url": "http://localhost:8000/v1"},
])
def test_a_custom_endpoint_gets_reasoning_off_and_nothing_else(bases):
    options = {"model": "openai/gpt-6-luna", "max_tokens": 5, **bases}
    assert prepare_chat_options(dict(options)) == {**options, "extra_body": {"reasoning_effort": "none"}}
    chosen = {**options, "extra_body": {"reasoning_effort": "low"}}
    assert prepare_chat_options(dict(chosen)) == chosen


@pytest.mark.parametrize("variable", ["OPENAI_BASE_URL", "OPENAI_API_BASE"])
def test_an_endpoint_from_the_environment_counts_as_custom(monkeypatch, variable):
    for name in ("OPENAI_API_BASE", "OPENAI_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(variable, "http://localhost:8000/v1")

    assert prepare_chat_options({"model": "gpt-6-luna", "max_tokens": 5, "temperature": 1.0}) == {
        "model": "openai/gpt-6-luna", "max_tokens": 5, "temperature": 1.0,
        "extra_body": {"reasoning_effort": "none"},
    }


async def test_guardrail_default_gets_a_verdict(sent):
    assert guardrails.apply_guardrail("text").passed
    assert (await guardrails.aapply_guardrail("text")).passed

    for body in sent:
        assert _params(body) == {
            "model": "gpt-6-luna", "reasoning_effort": "none",
            "response_format": {"type": "json_object"},
        }
    assert len(sent) == 2


async def test_rag_default(sent):
    rag.rag_query("q", documents=["d"], max_tokens=30)
    await rag.arag_query("q", documents=["d"], max_tokens=30)

    for body in sent:
        assert _params(body) == {
            "model": "gpt-6-luna", "reasoning_effort": "none", "max_completion_tokens": 30,
        }
    assert len(sent) == 2


def test_reranker_default_leaves_its_small_limit_for_the_answer(sent):
    LLMReranker().rerank("q", ["d"])

    assert _params(sent[0]) == {
        "model": "gpt-6-luna", "reasoning_effort": "none", "max_completion_tokens": 10,
    }


def test_openai_compat_default(sent):
    result = OpenAICompatProvider()._handle_chat_completions({"messages": MESSAGES, "tools": TOOLS})

    assert result.ok, result.error
    assert _params(sent[0]) == {"model": "gpt-6-luna", "reasoning_effort": "none", "tools": TOOLS}


async def test_responses_create_omits_the_default_temperature_for_luna(monkeypatch):
    for name in ("OPENAI_API_BASE", "OPENAI_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    # LiteLLM's Responses client ignores ``client_session``, so stop at its entry point.
    reply = SimpleNamespace(id="resp-1", output=[])
    with (
        patch.object(litellm, "responses", return_value=reply) as create,
        patch.object(litellm, "aresponses", new_callable=AsyncMock, return_value=reply) as acreate,
    ):
        responses.responses_create("gpt-6-luna", "hi", max_output_tokens=50)
        await responses.aresponses_create("gpt-6-luna", "hi", max_output_tokens=50)
        for call in (create, acreate):
            options = call.call_args.kwargs
            assert options["model"] == "openai/gpt-6-luna"
            assert options["max_output_tokens"] == 50
            assert "temperature" not in options

        responses.responses_create("gpt-4o-mini", "hi")
        assert create.call_args.kwargs["model"] == "gpt-4o-mini"
        assert create.call_args.kwargs["temperature"] == 1.0


@pytest.mark.parametrize("model, expected", [
    ("gpt-6-luna", {"max_completion_tokens": 500, "reasoning_effort": "none"}),
    ("gpt-4o-mini", {"max_tokens": 500}),
])
def test_judge_image_description_is_not_spent_on_reasoning(monkeypatch, model, expected):
    from praisonai.replay.judge import _read_image_for_judge

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    for name in ("OPENAI_API_BASE", "OPENAI_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(litellm, "api_base", None)
    reply = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="A square."))])
    with patch("praisonaiagents.llm.LLM._completion_with_retry", return_value=reply) as complete:
        assert "A square." in _read_image_for_judge("https://example.com/a.png", model=model)

    sent = complete.call_args.kwargs
    limits = ("max_tokens", "max_completion_tokens", "reasoning_effort", "temperature")
    assert {k: sent[k] for k in limits if k in sent} == expected


def test_core_llm_options_only_turn_reasoning_off_on_openai(monkeypatch):
    from praisonai.capabilities._openai_params import core_llm_options

    for name in ("OPENAI_API_BASE", "OPENAI_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(litellm, "api_base", None)
    assert core_llm_options("gpt-6-luna") == ("openai/gpt-6-luna", {"reasoning_effort": "none"})
    assert core_llm_options("gpt-4o-mini") == ("gpt-4o-mini", {})

    monkeypatch.setattr(litellm, "api_base", "http://localhost:8000/v1")
    assert core_llm_options("gpt-6-luna") == ("openai/gpt-6-luna", {})
