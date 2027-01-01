"""OpenAI Responses API streaming in OpenAIClient.process_stream_response(_async).

Verifies that sync ``chat(stream=True)`` / ``process_stream_response`` and async
``achat(stream=True)`` / ``process_stream_response_async`` stream Responses API
SSE events incrementally (``stream=True``) instead of answering in one piece,
while preserving tool calls, usage, reasoning/refusal, error handling,
unverified-org non-streaming fallback, and plain non-streaming mock responses.
"""

import asyncio
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from praisonaiagents.llm.llm import LLMResponseError
from praisonaiagents.llm.openai_client import OpenAIClient
from praisonaiagents.streaming.events import StreamEventType


def _resp_sse(event_type, data):
    return f"event: {event_type}\ndata: {json.dumps(data)}\n\n".encode()


def _resp_obj(*output, status="completed", error=None, incomplete_details=None, usage=None):
    return {
        "id": "resp_stream_1",
        "object": "response",
        "created_at": 1700000000,
        "status": status,
        "error": error,
        "incomplete_details": incomplete_details,
        "instructions": None,
        "max_output_tokens": None,
        "model": "gpt-4o-mini-2024-07-18",
        "output": list(output),
        "parallel_tool_calls": True,
        "previous_response_id": None,
        "reasoning": {"effort": None, "summary": None},
        "store": True,
        "temperature": 1,
        "text": {"format": {"type": "text"}},
        "tool_choice": "auto",
        "tools": [],
        "top_p": 1.0,
        "truncation": "disabled",
        "usage": usage,
        "user": None,
        "metadata": {},
    }


_USAGE = {
    "input_tokens": 12,
    "input_tokens_details": {"cached_tokens": 4},
    "output_tokens": 6,
    "output_tokens_details": {"reasoning_tokens": 2},
    "total_tokens": 18,
}

_MSG_HELLO = {
    "id": "msg_1",
    "type": "message",
    "status": "completed",
    "role": "assistant",
    "content": [{"type": "output_text", "text": "Hello world!", "annotations": []}],
}

_TOOL_CALL_ITEM = {
    "id": "fc_1",
    "type": "function_call",
    "status": "completed",
    "call_id": "call_weather_1",
    "name": "get_weather",
    "arguments": '{"city":"Paris"}',
}


def _text_events():
    return [
        SimpleNamespace(type="response.created", response=_resp_obj(status="in_progress")),
        SimpleNamespace(type="response.output_text.delta", delta="Hello "),
        SimpleNamespace(type="response.output_text.delta", delta="world"),
        SimpleNamespace(type="response.output_text.delta", delta="!"),
        SimpleNamespace(type="response.completed", response=_resp_obj(_MSG_HELLO, usage=_USAGE)),
    ]


def _tool_events():
    return [
        SimpleNamespace(type="response.created", response=_resp_obj(status="in_progress")),
        SimpleNamespace(
            type="response.output_item.added",
            output_index=0,
            item={**_TOOL_CALL_ITEM, "status": "in_progress", "arguments": ""},
        ),
        SimpleNamespace(
            type="response.function_call_arguments.delta",
            output_index=0,
            item_id="fc_1",
            delta='{"city":',
        ),
        SimpleNamespace(
            type="response.function_call_arguments.delta",
            output_index=0,
            item_id="fc_1",
            delta='"Paris"}',
        ),
        SimpleNamespace(
            type="response.output_item.done",
            output_index=0,
            item=_TOOL_CALL_ITEM,
        ),
        SimpleNamespace(type="response.completed", response=_resp_obj(_TOOL_CALL_ITEM, usage=_USAGE)),
    ]


def _reasoning_and_refusal_events():
    refusal_msg = {
        "id": "msg_ref",
        "type": "message",
        "status": "incomplete",
        "role": "assistant",
        "content": [{"type": "refusal", "refusal": "Cannot comply."}],
    }
    return [
        SimpleNamespace(type="response.reasoning_summary_text.delta", delta="Thinking "),
        SimpleNamespace(type="response.reasoning_summary_text.delta", delta="carefully"),
        SimpleNamespace(type="response.refusal.delta", delta="Cannot comply."),
        SimpleNamespace(
            type="response.incomplete",
            response=_resp_obj(
                refusal_msg,
                status="incomplete",
                incomplete_details={"reason": "content_filter"},
                usage=_USAGE,
            ),
        ),
    ]


async def _aiter(items):
    for item in items:
        yield item


def _make_client():
    client = OpenAIClient(api_key="sk-test")
    client._sync_client = MagicMock()
    client._async_client = MagicMock()
    return client


def _text_deltas(events):
    return [
        (e.type, e.content)
        for e in events
        if e.type in (StreamEventType.FIRST_TOKEN, StreamEventType.DELTA_TEXT) and not e.is_reasoning
    ]


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_responses_stream_emits_incremental_deltas_and_preserves_usage(mode):
    client = _make_client()
    sent_kwargs = []

    def _sync_create(**kw):
        sent_kwargs.append(kw)
        return iter(_text_events())

    async def _async_create(**kw):
        sent_kwargs.append(kw)
        return _aiter(_text_events())

    client._sync_client.responses.create.side_effect = _sync_create
    client._async_client.responses.create = AsyncMock(side_effect=_async_create)

    events = []
    messages = [{"role": "user", "content": "hi"}]
    if mode == "sync":
        resp = client.process_stream_response(
            messages=messages,
            model="gpt-4o-mini",
            stream_callback=events.append,
            emit_events=True,
        )
    else:
        resp = asyncio.run(
            client.process_stream_response_async(
                messages=messages,
                model="gpt-4o-mini",
                stream_callback=events.append,
                emit_events=True,
            )
        )

    assert len(sent_kwargs) == 1
    assert sent_kwargs[0]["stream"] is True

    assert resp is not None
    assert resp.choices[0].message.content == "Hello world!"
    assert resp.choices[0].finish_reason == "stop"
    assert resp.usage is not None
    assert resp.usage.prompt_tokens == 12
    assert resp.usage.completion_tokens == 6
    assert resp.usage.total_tokens == 18
    assert resp.usage.prompt_tokens_details.cached_tokens == 4
    assert resp.usage.completion_tokens_details.reasoning_tokens == 2

    # Incremental delivery: FIRST_TOKEN + two DELTA_TEXT events (NOT one lump!)
    assert _text_deltas(events) == [
        (StreamEventType.FIRST_TOKEN, "Hello "),
        (StreamEventType.DELTA_TEXT, "world"),
        (StreamEventType.DELTA_TEXT, "!"),
    ]
    types = [e.type for e in events]
    assert types[0] == StreamEventType.REQUEST_START
    assert StreamEventType.HEADERS_RECEIVED in types
    assert types[-2] == StreamEventType.LAST_TOKEN
    assert types[-1] == StreamEventType.STREAM_END


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_responses_stream_updates_live_display_incrementally(mode, monkeypatch):
    client = _make_client()
    client._sync_client.responses.create.side_effect = lambda **kw: iter(_text_events())
    client._async_client.responses.create = AsyncMock(side_effect=lambda **kw: _aiter(_text_events()))

    # Advance perf_counter enough between updates so _live_update does not throttle
    ticks = iter([10.0 + i * 0.2 for i in range(50)])
    monkeypatch.setattr("praisonaiagents.llm.openai_client.time.perf_counter", lambda: next(ticks))

    rendered = []

    def display_fn(text, start_time):
        rendered.append(text)
        return text

    messages = [{"role": "user", "content": "hi"}]
    if mode == "sync":
        resp = client.process_stream_response(
            messages=messages,
            model="gpt-4o-mini",
            display_fn=display_fn,
        )
    else:
        resp = asyncio.run(
            client.process_stream_response_async(
                messages=messages,
                model="gpt-4o-mini",
                display_fn=display_fn,
            )
        )

    assert resp.choices[0].message.content == "Hello world!"
    assert "Hello " in rendered
    assert "Hello world" in rendered
    assert "Hello world!" in rendered


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_responses_stream_preserves_tool_calls_and_emits_tool_deltas(mode):
    client = _make_client()
    client._sync_client.responses.create.side_effect = lambda **kw: iter(_tool_events())
    client._async_client.responses.create = AsyncMock(side_effect=lambda **kw: _aiter(_tool_events()))

    events = []
    messages = [{"role": "user", "content": "weather in Paris"}]
    if mode == "sync":
        resp = client.process_stream_response(
            messages=messages,
            model="gpt-4o-mini",
            stream_callback=events.append,
            emit_events=True,
        )
    else:
        resp = asyncio.run(
            client.process_stream_response_async(
                messages=messages,
                model="gpt-4o-mini",
                stream_callback=events.append,
                emit_events=True,
            )
        )

    assert resp is not None
    assert resp.choices[0].finish_reason == "tool_calls"
    assert len(resp.choices[0].message.tool_calls) == 1
    tc = resp.choices[0].message.tool_calls[0]
    assert tc.id == "call_weather_1"
    assert tc.function["name"] == "get_weather"
    assert tc.function["arguments"] == '{"city":"Paris"}'
    assert resp.usage.total_tokens == 18

    tool_deltas = [e.tool_call for e in events if e.type == StreamEventType.DELTA_TOOL_CALL]
    assert tool_deltas
    assert any(d["name"] == "get_weather" for d in tool_deltas)
    assert "".join(d.get("arguments") or "" for d in tool_deltas) == '{"city":"Paris"}'


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_responses_stream_preserves_reasoning_refusal_and_incomplete(mode):
    client = _make_client()
    client._sync_client.responses.create.side_effect = lambda **kw: iter(_reasoning_and_refusal_events())
    client._async_client.responses.create = AsyncMock(
        side_effect=lambda **kw: _aiter(_reasoning_and_refusal_events())
    )

    events = []
    messages = [{"role": "user", "content": "secret"}]
    if mode == "sync":
        resp = client.process_stream_response(
            messages=messages,
            model="gpt-4o-mini",
            stream_callback=events.append,
            emit_events=True,
        )
    else:
        resp = asyncio.run(
            client.process_stream_response_async(
                messages=messages,
                model="gpt-4o-mini",
                stream_callback=events.append,
                emit_events=True,
            )
        )

    assert resp is not None
    assert resp.choices[0].finish_reason == "content_filter"
    assert resp.choices[0].message.refusal == "Cannot comply."
    assert resp.choices[0].message.reasoning_content == "Thinking carefully"
    reasoning = [e.content for e in events if e.type == StreamEventType.DELTA_TEXT and e.is_reasoning]
    assert reasoning == ["Thinking ", "carefully"]


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("kind", ["response.failed", "error"])
def test_responses_stream_failure_event_raises_without_chat_fallback(mode, kind):
    client = _make_client()
    if kind == "response.failed":
        evts = [
            SimpleNamespace(type="response.created", response=_resp_obj(status="in_progress")),
            SimpleNamespace(
                type="response.failed",
                response=_resp_obj(
                    status="failed",
                    error={"code": "server_error", "message": "model failed"},
                ),
            ),
        ]
    else:
        evts = [
            SimpleNamespace(type="response.created", response=_resp_obj(status="in_progress")),
            SimpleNamespace(type="error", code="rate_limit_exceeded", message="Slow down"),
        ]

    client._sync_client.responses.create.side_effect = lambda **kw: iter(evts)
    client._async_client.responses.create = AsyncMock(side_effect=lambda **kw: _aiter(evts))

    messages = [{"role": "user", "content": "hi"}]
    with pytest.raises(LLMResponseError, match="Responses API failed"):
        if mode == "sync":
            client.process_stream_response(messages=messages, model="gpt-4o-mini")
        else:
            asyncio.run(client.process_stream_response_async(messages=messages, model="gpt-4o-mini"))

    assert client._sync_client.chat.completions.create.call_count == 0
    assert client._async_client.chat.completions.create.call_count == 0


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("shape", ["namespace", "dict"])
def test_responses_non_streaming_mock_object_still_works(mode, shape):
    client = _make_client()
    if shape == "dict":
        plain = _resp_obj(_MSG_HELLO, usage=_USAGE)
    else:
        plain = SimpleNamespace(
            id="resp_plain",
            model="gpt-4o-mini",
            status="completed",
            output=[
                SimpleNamespace(
                    type="message",
                    content=[SimpleNamespace(type="output_text", text="Plain mock")],
                )
            ],
            usage=SimpleNamespace(input_tokens=3, output_tokens=2, total_tokens=5),
        )

    client._sync_client.responses.create.return_value = plain
    client._async_client.responses.create = AsyncMock(return_value=plain)

    events = []
    messages = [{"role": "user", "content": "hi"}]
    if mode == "sync":
        resp = client.process_stream_response(
            messages=messages,
            model="gpt-4o-mini",
            stream_callback=events.append,
            emit_events=True,
        )
    else:
        resp = asyncio.run(
            client.process_stream_response_async(
                messages=messages,
                model="gpt-4o-mini",
                stream_callback=events.append,
                emit_events=True,
            )
        )

    expected = "Hello world!" if shape == "dict" else "Plain mock"
    assert resp.choices[0].message.content == expected
    assert _text_deltas(events) == [(StreamEventType.FIRST_TOKEN, expected)]


@pytest.mark.parametrize("native", ["0", "1"])
@pytest.mark.parametrize("mode", ["sync", "async"])
def test_responses_stream_over_real_sse_http(monkeypatch, native, mode):
    """End-to-end SSE streaming over HTTP with both SDK and FastStream transports."""
    sse_pieces = [
        _resp_sse("response.created", {"type": "response.created", "sequence_number": 0,
                                       "response": _resp_obj(status="in_progress")}),
        _resp_sse("response.output_text.delta", {"type": "response.output_text.delta",
                                                 "item_id": "msg_1", "output_index": 0,
                                                 "content_index": 0, "delta": "Alpha ",
                                                 "sequence_number": 1, "logprobs": []}),
        _resp_sse("response.output_text.delta", {"type": "response.output_text.delta",
                                                 "item_id": "msg_1", "output_index": 0,
                                                 "content_index": 0, "delta": "Beta",
                                                 "sequence_number": 2, "logprobs": []}),
        _resp_sse("response.completed", {"type": "response.completed", "sequence_number": 3,
                                         "response": _resp_obj({
                                             **_MSG_HELLO,
                                             "content": [{"type": "output_text", "text": "Alpha Beta", "annotations": []}],
                                         }, usage=_USAGE)}),
    ]
    recorded_bodies = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            recorded_bodies.append(json.loads(self.rfile.read(int(self.headers["content-length"]))))
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.send_header("transfer-encoding", "chunked")
            self.end_headers()
            for piece in sse_pieces:
                self.wfile.write(b"%x\r\n%s\r\n" % (len(piece), piece))
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("PRAISONAI_NATIVE", native)
    monkeypatch.setattr(OpenAIClient, "_use_responses_api", lambda self, m: True)

    try:
        client = OpenAIClient(api_key="sk-local", base_url=f"http://127.0.0.1:{server.server_port}/v1")
        events = []
        messages = [{"role": "user", "content": "hi"}]
        if mode == "sync":
            resp = client.process_stream_response(
                messages=messages,
                model="gpt-4o-mini",
                stream_callback=events.append,
                emit_events=True,
            )
        else:
            resp = asyncio.run(
                client.process_stream_response_async(
                    messages=messages,
                    model="gpt-4o-mini",
                    stream_callback=events.append,
                    emit_events=True,
                )
            )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)

    assert len(recorded_bodies) == 1
    assert recorded_bodies[0]["stream"] is True
    assert resp.choices[0].message.content == "Alpha Beta"
    assert resp.usage.total_tokens == 18
    assert _text_deltas(events) == [
        (StreamEventType.FIRST_TOKEN, "Alpha "),
        (StreamEventType.DELTA_TEXT, "Beta"),
    ]


@pytest.mark.parametrize("mode", ["achat", "sync_tool_loop"])
def test_agent_achat_and_sync_tool_loop_stream_incrementally_on_responses_api(monkeypatch, tmp_path, mode):
    """Agent.achat(stream=True) and OpenAIClient.chat_completion_with_tools(stream=True) stream Responses SSE."""
    from praisonaiagents import Agent

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)

    sse_pieces = [
        _resp_sse("response.created", {"type": "response.created", "sequence_number": 0,
                                       "response": _resp_obj(status="in_progress")}),
        _resp_sse("response.output_text.delta", {"type": "response.output_text.delta",
                                                 "item_id": "msg_1", "output_index": 0,
                                                 "content_index": 0, "delta": "One ",
                                                 "sequence_number": 1, "logprobs": []}),
        _resp_sse("response.output_text.delta", {"type": "response.output_text.delta",
                                                 "item_id": "msg_1", "output_index": 0,
                                                 "content_index": 0, "delta": "two",
                                                 "sequence_number": 2, "logprobs": []}),
        _resp_sse("response.completed", {"type": "response.completed", "sequence_number": 3,
                                         "response": _resp_obj({
                                             **_MSG_HELLO,
                                             "content": [{"type": "output_text", "text": "One two", "annotations": []}],
                                         }, usage=_USAGE)}),
    ]
    recorded_bodies = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            recorded_bodies.append(json.loads(self.rfile.read(int(self.headers["content-length"]))))
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.send_header("transfer-encoding", "chunked")
            self.end_headers()
            for piece in sse_pieces:
                self.wfile.write(b"%x\r\n%s\r\n" % (len(piece), piece))
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}/v1"
    monkeypatch.setenv("OPENAI_BASE_URL", base_url)
    monkeypatch.setattr(OpenAIClient, "_use_responses_api", lambda self, m: True)

    try:
        events = []
        if mode == "achat":
            agent = Agent(name="stream-agent", instructions="Be brief.", llm="gpt-4o-mini", output="silent")
            agent.stream_emitter.add_callback(events.append)
            answer = asyncio.run(agent.achat("count", stream=True))
        else:
            client = OpenAIClient(api_key="sk-local", base_url=base_url)
            resp = client.chat_completion_with_tools(
                messages=[{"role": "user", "content": "count"}],
                model="gpt-4o-mini",
                stream=True,
                verbose=False,
                stream_callback=events.append,
                emit_events=True,
            )
            answer = resp.choices[0].message.content
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)

    assert answer == "One two"
    assert len(recorded_bodies) == 1
    assert recorded_bodies[0]["stream"] is True
    assert _text_deltas(events) == [
        (StreamEventType.FIRST_TOKEN, "One "),
        (StreamEventType.DELTA_TEXT, "two"),
    ]


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("mid_event", ["reasoning", "tool_call"])
def test_mid_stream_error_after_non_text_delta_never_falls_back_to_chat(mode, mid_event):
    """Once a Responses stream is opened, a mid-stream error after reasoning/tool deltas must not fall back."""
    client = _make_client()

    if mid_event == "reasoning":
        first = SimpleNamespace(type="response.reasoning_summary_text.delta", delta="thinking...")
    else:
        first = SimpleNamespace(
            type="response.function_call_arguments.delta",
            output_index=0,
            item_id="fc_1",
            delta='{"city":',
        )

    def _sync_stream(**kw):
        def _gen():
            yield first
            raise ConnectionError("connection dropped mid-stream")

        return _gen()

    async def _async_stream(**kw):
        async def _agen():
            yield first
            raise ConnectionError("connection dropped mid-stream")

        return _agen()

    client._sync_client.responses.create.side_effect = _sync_stream
    client._async_client.responses.create = AsyncMock(side_effect=_async_stream)

    messages = [{"role": "user", "content": "hi"}]
    if mode == "sync":
        resp = client.process_stream_response(messages=messages, model="gpt-4o-mini")
        assert resp is None
        assert client._sync_client.chat.completions.create.call_count == 0
    else:
        with pytest.raises(ConnectionError, match="connection dropped mid-stream"):
            asyncio.run(
                client.process_stream_response_async(
                    messages=messages,
                    model="gpt-4o-mini",
                    _raise_errors=True,
                )
            )
        assert client._async_client.chat.completions.create.call_count == 0


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_cut_responses_stream_raises_on_openai_url(mode):
    """On OpenAI's URL, a stream ending without response.completed raises LLMResponseError."""
    client = _make_client()
    cut_events = [
        SimpleNamespace(type="response.created", response=_resp_obj(status="in_progress")),
        SimpleNamespace(type="response.output_text.delta", delta="Partial"),
    ]
    client._sync_client.responses.create.side_effect = lambda **kw: iter(cut_events)
    client._async_client.responses.create = AsyncMock(side_effect=lambda **kw: _aiter(cut_events))

    messages = [{"role": "user", "content": "hi"}]
    with pytest.raises(LLMResponseError, match="cut before it finished"):
        if mode == "sync":
            client.process_stream_response(messages=messages, model="gpt-4o-mini")
        else:
            asyncio.run(client.process_stream_response_async(messages=messages, model="gpt-4o-mini"))


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_cut_responses_stream_with_incomplete_tool_call_raises_on_custom_gateway(mode, monkeypatch):
    """Even on a custom gateway, a tool call that never got output_item.done raises LLMResponseError."""
    client = OpenAIClient(api_key="sk-test", base_url="http://127.0.0.1:9999/v1")
    client._sync_client = MagicMock()
    client._async_client = MagicMock()
    monkeypatch.setattr(client, "_use_responses_api", lambda _m: True)

    cut_tool_events = [
        SimpleNamespace(
            type="response.output_item.added",
            output_index=0,
            item={**_TOOL_CALL_ITEM, "status": "in_progress", "arguments": ""},
        ),
        SimpleNamespace(
            type="response.function_call_arguments.delta",
            output_index=0,
            item_id="fc_1",
            delta='{"city":',
        ),
    ]
    client._sync_client.responses.create.side_effect = lambda **kw: iter(cut_tool_events)
    client._async_client.responses.create = AsyncMock(side_effect=lambda **kw: _aiter(cut_tool_events))

    messages = [{"role": "user", "content": "hi"}]
    with pytest.raises(LLMResponseError, match="cut before it finished"):
        if mode == "sync":
            client.process_stream_response(messages=messages, model="gpt-4o-mini")
        else:
            asyncio.run(client.process_stream_response_async(messages=messages, model="gpt-4o-mini"))


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_custom_gateway_stream_without_completed_warns_and_synthesizes(mode, monkeypatch, caplog):
    """A custom non-OpenAI gateway omitting response.completed warns and synthesizes complete output."""
    import logging

    client = OpenAIClient(api_key="sk-test", base_url="http://127.0.0.1:9999/v1")
    client._sync_client = MagicMock()
    client._async_client = MagicMock()
    monkeypatch.setattr(client, "_use_responses_api", lambda _m: True)

    evts = [
        SimpleNamespace(type="response.output_text.delta", delta="Hi "),
        SimpleNamespace(type="response.output_text.delta", delta="there"),
    ]
    client._sync_client.responses.create.side_effect = lambda **kw: iter(evts)
    client._async_client.responses.create = AsyncMock(side_effect=lambda **kw: _aiter(evts))

    messages = [{"role": "user", "content": "hi"}]
    with caplog.at_level(logging.WARNING):
        if mode == "sync":
            resp = client.process_stream_response(messages=messages, model="gpt-4o-mini")
        else:
            resp = asyncio.run(client.process_stream_response_async(messages=messages, model="gpt-4o-mini"))

    assert resp is not None
    assert resp.choices[0].message.content == "Hi there"
    assert any("ended without response.completed" in rec.message for rec in caplog.records)


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_limited_stream_wrapped_dict_response_is_unwrapped(mode):
    """A LimitedStream wrapping a plain dict response must not be iterated as a stream."""
    from praisonaiagents.utils.turn_limit import LimitedStream

    client = _make_client()
    plain_dict = _resp_obj(_MSG_HELLO, usage=_USAGE)
    wrapped_dict = LimitedStream(lambda: None, plain_dict)

    client._sync_client.responses.create.return_value = wrapped_dict
    client._async_client.responses.create = AsyncMock(return_value=wrapped_dict)

    messages = [{"role": "user", "content": "hi"}]
    if mode == "sync":
        resp = client.process_stream_response(messages=messages, model="gpt-4o-mini")
    else:
        resp = asyncio.run(client.process_stream_response_async(messages=messages, model="gpt-4o-mini"))

    assert resp is not None
    assert resp.choices[0].message.content == "Hello world!"
    assert resp.usage.total_tokens == 18


def test_async_bare_generator_stream_is_closed_via_aclose():
    """Bare Python async generators (which define aclose, not close) are closed on early exit."""
    client = _make_client()
    closed = []

    async def _agen():
        try:
            yield SimpleNamespace(type="response.created", response=_resp_obj(status="in_progress"))
            yield SimpleNamespace(
                type="response.failed",
                response=_resp_obj(status="failed", error={"code": "server_error", "message": "boom"}),
            )
            yield SimpleNamespace(type="response.output_text.delta", delta="never reached")
        finally:
            closed.append(True)

    client._async_client.responses.create = AsyncMock(side_effect=lambda **kw: _agen())

    with pytest.raises(LLMResponseError, match="Responses API failed"):
        asyncio.run(
            client.process_stream_response_async(
                messages=[{"role": "user", "content": "hi"}],
                model="gpt-4o-mini",
            )
        )

    assert closed == [True]


