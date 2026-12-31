"""``achat(stream=True)`` sends stream events on LiteLLM models, like on the OpenAI client."""

import asyncio
import json

import pytest

from praisonaiagents.llm.llm import LLM
from tests.unit.contract.test_chat_path_contract import REQUESTS, _agent, lookup, stub  # noqa: F401


def _listen(agent):
    events = []
    agent.stream_emitter.add_callback(events.append)
    return events


def _names(events):
    return [event.type.name for event in events]


@pytest.mark.parametrize("output", ["silent", "verbose"])
def test_events_match_the_openai_client(stub, output):
    seen = {}
    for route in ("openai_client", "litellm_chat"):
        agent = _agent(route, stub, output=output)
        events = _listen(agent)
        assert asyncio.run(agent.achat("go", stream=True)) == "hello"
        seen[route] = [name for name in _names(events) if name != "HEADERS_RECEIVED"]
        assert "".join(e.content or "" for e in events if e.type.name in ("FIRST_TOKEN", "DELTA_TEXT")) == "hello"
    assert seen["litellm_chat"] == seen["openai_client"]


def test_events_on_the_responses_route(stub):
    agent = _agent("litellm_responses", stub)
    events = _listen(agent)
    assert asyncio.run(agent.achat("go", stream=True)) == "hello"
    assert "".join(e.content or "" for e in events) == "hello"


def test_a_tool_turn_sends_the_call_and_the_answer(stub):
    agent = _agent("litellm_chat", stub, tools=[lookup])
    events = _listen(agent)
    assert asyncio.run(agent.achat("go", stream=True)) == "hello"
    names = _names(events)
    assert names.index("DELTA_TOOL_CALL") < names.index("FIRST_TOKEN")
    assert len(REQUESTS) == 2


@pytest.mark.parametrize("stream", [False, None])
def test_no_events_without_streaming(stub, stream):
    agent = _agent("litellm_chat", stub)
    events = _listen(agent)
    assert asyncio.run(agent.achat("go", stream=stream)) == "hello"
    assert events == []


def _break_streams(monkeypatch, error):
    """Every streamed reply breaks after its first chunk."""
    original = LLM._acompletion_with_retry

    async def broken(self, **params):
        reply = await original(self, **params)
        if not params.get("stream"):
            return reply

        async def first_chunk_then_error():
            async for chunk in reply:
                yield chunk
                raise error
        return first_chunk_then_error()

    monkeypatch.setattr(LLM, "_acompletion_with_retry", broken)


def test_a_listener_gets_the_answer_of_a_stream_that_is_asked_again(stub, monkeypatch):
    original = LLM._acompletion_with_retry

    async def broken(self, **params):
        reply = await original(self, **params)
        if not params.get("stream"):
            return reply

        async def error_at_once():
            raise json.JSONDecodeError("Expecting property name", "{", 1)
            yield  # makes this a generator
        return error_at_once()
    monkeypatch.setattr(LLM, "_acompletion_with_retry", broken)
    agent = _agent("litellm_chat", stub)
    events = _listen(agent)
    assert asyncio.run(agent.achat("go", stream=True)) == "hello"
    assert "".join(e.content or "" for e in events if e.type.name in ("FIRST_TOKEN", "DELTA_TEXT")) == "hello"
    assert _names(events)[-1] == "STREAM_END"


def test_an_unreadable_chunk_is_asked_again_without_streaming(stub, monkeypatch):
    _break_streams(monkeypatch, json.JSONDecodeError("Expecting property name", "{", 1))
    assert asyncio.run(_agent("litellm_chat", stub).achat("go", stream=True)) == "hello"
    assert [request.get("stream", False) for _, request in REQUESTS] == [True, False]


@pytest.mark.parametrize("error", [json.JSONDecodeError("Expecting property name", "{", 1),
                                   ConnectionError("connection reset")])
def test_no_second_request_once_a_listener_has_text(stub, monkeypatch, error):
    _break_streams(monkeypatch, error)
    agent = _agent("litellm_chat", stub, fallback_models=["openai/other-model"])
    events = _listen(agent)
    asyncio.run(agent.achat("go", stream=True))
    assert _names(events).count("FIRST_TOKEN") == 1
    assert len(REQUESTS) == 1


def test_a_lost_connection_is_not_asked_again(stub, monkeypatch):
    _break_streams(monkeypatch, ConnectionError("connection reset"))
    asyncio.run(_agent("litellm_chat", stub).achat("go", stream=True))
    assert len(REQUESTS) == 1


def test_metrics_only_does_not_block_unreadable_chunk_retry(stub, monkeypatch):
    _break_streams(monkeypatch, json.JSONDecodeError("Expecting property name", "{", 1))
    agent = _agent("litellm_chat", stub)
    agent.stream_emitter.enable_metrics()
    assert asyncio.run(agent.achat("go", stream=True)) == "hello"
    assert [request.get("stream", False) for _, request in REQUESTS] == [True, False]
    assert agent.stream_emitter.get_metrics().token_count >= 1


def test_metrics_only_does_not_block_fallback_model(stub, monkeypatch):
    original = LLM._acompletion_with_retry

    async def break_primary_only(self, **params):
        reply = await original(self, **params)
        if params.get("model") != "openai/other-model" and params.get("stream"):
            async def first_chunk_then_error():
                async for chunk in reply:
                    yield chunk
                    raise ConnectionError("connection reset")
            return first_chunk_then_error()
        return reply

    monkeypatch.setattr(LLM, "_acompletion_with_retry", break_primary_only)
    agent = _agent("litellm_chat", stub, fallback_models=["openai/other-model"])
    agent.stream_emitter.enable_metrics()
    assert asyncio.run(agent.achat("go", stream=True)) == "hello"
    assert len(REQUESTS) == 2
    assert REQUESTS[-1][1]["model"] == "other-model"

