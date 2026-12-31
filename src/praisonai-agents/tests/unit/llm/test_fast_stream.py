"""Streaming on the fast path: the same chunks, events and errors as ``openai.Stream`` / ``AsyncStream``."""

import asyncio
import copy
import json
import os
import pickle
import socket
import subprocess
import sys
import textwrap
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from praisonaiagents.llm import _fast_client, _fast_views, openai_client
from praisonaiagents.llm._fast_stream import AsyncFastStream, FastStream, _Events
from praisonaiagents.llm._fast_transport import FastTransport
from praisonaiagents.llm.openai_client import OpenAIClient

from ._fake_llm_transport import FakeLLMTransport, LocalProxy, ScriptedServer, tls_files


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    for name in list(os.environ):
        if name.upper().startswith("OPENAI_") or name.upper() in _fast_client._SDK_ONLY_ENV:
            monkeypatch.delenv(name)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-local-fake")
    monkeypatch.setenv("OPENAI_MAX_RETRIES", "0")
    monkeypatch.delenv("PRAISONAI_NATIVE", raising=False)  # the default, whatever the run was started with
    monkeypatch.setattr(openai_client, "_global_client", None)
    monkeypatch.setattr(_fast_client, "_transport", FastTransport())


def _event(delta=None, finish=None, **extra):
    choice = {"index": 0, "delta": delta or {}, "finish_reason": finish}
    data = {"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "m", "choices": [choice], **extra}
    return b"data: " + json.dumps(data).encode() + b"\n\n"


ANSWER = [_event({"role": "assistant", "content": ""}), _event({"content": "Hello "}),
          _event({"content": "w\u00f6rld"}), _event(finish="stop"), b"data: [DONE]\n\n"]
TOOL = [_event({"tool_calls": [{"index": 0, "id": "call_1", "type": "function",
                                "function": {"name": "f", "arguments": ""}}]}),
        _event({"tool_calls": [{"index": 0, "function": {"arguments": "{}"}}]}),
        _event(finish="tool_calls"),
        b'data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"m","choices":[],'
        b'"usage":{"prompt_tokens":1,"completion_tokens":2,"total_tokens":3}}\n\n',
        b"data: [DONE]\n\n"]


class _Server:
    """Sends ``pieces`` as a chunked event stream; a float is a pause, ``None`` cuts the connection."""

    def __init__(self, pieces, status=200, headers=None):
        self.connections, self.requests = set(), []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self):
                outer.connections.add(self.client_address)
                outer.requests.append(self.rfile.read(int(self.headers["content-length"])))
                self.send_response(status)
                self.send_header("content-type", "text/event-stream")
                self.send_header("transfer-encoding", "chunked")
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                    if k.lower() == "connection" and v.lower() == "close":
                        self.close_connection = True
                self.end_headers()
                try:
                    for piece in pieces:
                        if piece is None:
                            self.close_connection = True
                            return
                        if isinstance(piece, float):
                            time.sleep(piece)
                            continue
                        self.wfile.write(b"%x\r\n%s\r\n" % (len(piece), piece))
                        self.wfile.flush()
                    self.wfile.write(b"0\r\n\r\n")
                except OSError:
                    self.close_connection = True

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def serve():
    servers = []

    def start(pieces, **kwargs):
        servers.append(_Server(pieces, **kwargs))
        return servers[-1]
    yield start
    for server in servers:
        server.close()


ARGS = {"model": "m", "messages": [{"role": "user", "content": "x"}], "stream": True}


def _outcome(chunks, error=None):
    cause = getattr(error, "__cause__", None)
    if type(error).__module__.startswith("httpx"):  # an old SDK does not wrap it: the text is the http library's
        return [c.model_dump() for c in chunks], (type(error).__name__,)
    return ([chunk.model_dump() for chunk in chunks],
            error and (type(error).__name__, str(error), type(cause).__name__ if cause else None))


def _sync(url, **extra):
    stream = OpenAIClient(base_url=url).sync_client.chat.completions.create(**ARGS, **extra)
    chunks, error = [], None
    try:
        with stream:
            for chunk in stream:
                chunks.append(chunk)
    except Exception as e:  # noqa: BLE001 - the error itself is compared
        error = e
    return stream, _outcome(chunks, error)


def _async(url, **extra):
    async def run():
        client = OpenAIClient(base_url=url).async_client
        stream = await client.chat.completions.create(**ARGS, **extra)
        chunks, error = [], None
        try:
            async with stream:
                async for chunk in stream:
                    chunks.append(chunk)
        except Exception as e:  # noqa: BLE001
            error = e
        return stream, _outcome(chunks, error)
    return asyncio.run(run())


RUNNERS = [(_sync, FastStream), (_async, AsyncFastStream)]


def _compare(monkeypatch, serve, run, fast_type, pieces, **extra):
    out = []
    for flag in ("0", "1"):
        monkeypatch.setenv("PRAISONAI_NATIVE", flag)
        monkeypatch.setattr(openai_client, "_global_client", None)
        stream, outcome = run(serve(pieces).url, **extra)
        assert isinstance(stream, fast_type) is (flag == "1")
        out.append(outcome)
    assert out[1] == out[0]
    return out[1]


@pytest.mark.parametrize("run,fast_type", RUNNERS)
@pytest.mark.parametrize("pieces", [
    ANSWER, TOOL, [b"".join(ANSWER)], [bytes([byte]) for byte in b"".join(ANSWER)],
    [b": keep-alive\r\n\r\n", b"".join(ANSWER).replace(b"\n", b"\r\n")],
    [b"".join(ANSWER).replace(b"\n", b"\r")],
    ANSWER[:-1],  # no end marker
    ANSWER + [_event({"content": "after the end"})],
    ANSWER[:2] + [_event({"content": "unfinished"})[:-1]],  # no blank line: not an event
], ids=["answer", "tool", "one-read", "byte-by-byte", "crlf-and-comment", "cr-only", "no-done", "after-done", "unfinished"])
def test_chunks_match_the_sdk(monkeypatch, serve, run, fast_type, pieces):
    chunks, error = _compare(monkeypatch, serve, run, fast_type, pieces)
    assert chunks and error is None


@pytest.mark.parametrize("run,fast_type", RUNNERS)
@pytest.mark.parametrize("pieces,extra", [
    (ANSWER[:2] + [b'data: {"error": {"message": "overloaded"}}\n\n'], {}),
    (ANSWER[:2] + [None], {}),
    (ANSWER[:2] + [1.0] + ANSWER[2:], {"timeout": 0.2}),
], ids=["error-event", "cut-off", "stalled"])
def test_errors_match_the_sdk(monkeypatch, serve, run, fast_type, pieces, extra):
    chunks, error = _compare(monkeypatch, serve, run, fast_type, pieces, **extra)
    assert len(chunks) == 2 and error is not None


@pytest.mark.parametrize("run,fast_type", RUNNERS)
def test_an_error_status_matches_the_sdk(monkeypatch, serve, run, fast_type):
    errors = []
    for flag in ("0", "1"):
        monkeypatch.setenv("PRAISONAI_NATIVE", flag)
        monkeypatch.setattr(openai_client, "_global_client", None)
        server = serve([b'{"error": {"message": "nope", "code": "x"}}'], status=400)
        with pytest.raises(Exception) as caught:
            run(server.url)
        errors.append((type(caught.value).__name__, str(caught.value), caught.value.body))
    assert errors[0] == errors[1]


def test_a_read_stream_returns_its_connection(serve):
    server = serve(ANSWER)
    client = OpenAIClient(base_url=server.url).sync_client
    for _ in range(3):
        assert len(list(client.chat.completions.create(**ARGS))) == 4
    assert len(server.connections) == 1


def test_closing_early_drops_the_connection(serve):
    server = serve(ANSWER[:2] + [5.0])
    client = OpenAIClient(base_url=server.url).sync_client
    started = time.monotonic()
    with client.chat.completions.create(**ARGS) as stream:
        next(stream)
    with client.chat.completions.create(**ARGS) as stream:
        next(stream)
    assert len(server.connections) == 2 and time.monotonic() - started < 3


def test_a_blocked_read_can_be_woken_from_another_thread(serve):
    client = OpenAIClient(base_url=serve(ANSWER[:2] + [5.0]).url).sync_client
    stream = client.chat.completions.create(**ARGS)
    sock = stream.response.extensions["network_stream"].get_extra_info("socket")
    next(stream)
    next(stream)
    threading.Timer(0.2, sock.shutdown, (socket.SHUT_RDWR,)).start()
    started = time.monotonic()
    with pytest.raises(Exception):  # noqa: B017 - which error is the SDK's choice of wrapping
        list(stream)
    assert time.monotonic() - started < 3


def test_a_stopped_turn_does_not_wait_for_the_read(serve):
    """On every platform, whether or not the read itself can be woken."""
    from praisonaiagents.utils import turn_limit
    stream = OpenAIClient(base_url=serve(ANSWER[:2] + [5.0]).url).sync_client.chat.completions.create(**ARGS)
    started = time.monotonic()

    def check():
        if time.monotonic() - started > 0.3:
            raise TimeoutError("the turn is over")

    with pytest.raises(TimeoutError, match="the turn is over"):
        turn_limit.call(check, list, stream)
    assert time.monotonic() - started < 3


def test_interruptible_read_survives_pauses_reuses_connection_and_wakes_without_os_shutdown(serve, monkeypatch):
    """Exercises the Windows interruptible reader on every OS: multi-poll pause, keep-alive, and wake-only shutdown."""
    from praisonaiagents.llm import _fast_transport
    from praisonaiagents.llm._fast_client import _sdk_tools

    tools = _sdk_tools()
    openai, hx = tools.openai, tools.hx

    monkeypatch.setattr(_fast_transport, "_USE_INTERRUPTIBLE_READ", True)
    monkeypatch.setattr(_fast_transport, "_WAKE_POLL_SECONDS", 0.02)

    # 1. Chunked pauses longer than _WAKE_POLL_SECONDS must NOT poison the stream, and keep-alive still reuses conn.
    paused = serve([ANSWER[0], 0.12, ANSWER[1], 0.12, *ANSWER[2:]])
    client = OpenAIClient(base_url=paused.url).sync_client
    for _ in range(2):
        stream = client.chat.completions.create(**ARGS)
        assert isinstance(stream, FastStream)
        chunks = list(stream)
        assert len(chunks) == 4
    assert len(paused.connections) == 1

    # 2. Even if OS sock.shutdown() is a no-op (simulating Winsock2), the wake event stops a blocked read promptly.
    stalled = serve(ANSWER[:2] + [5.0])
    client2 = OpenAIClient(base_url=stalled.url).sync_client
    stream = client2.chat.completions.create(**ARGS)
    assert isinstance(stream, FastStream)
    proxy_sock = stream.response.extensions["network_stream"].get_extra_info("socket")
    real_sock = proxy_sock._sock

    class _NoopShutdown:
        def shutdown(self, how):
            return None

    proxy_sock._sock = _NoopShutdown()
    next(stream)
    next(stream)
    threading.Timer(0.15, proxy_sock.shutdown, (socket.SHUT_RDWR,)).start()
    started = time.monotonic()
    with pytest.raises(Exception):  # noqa: B017
        list(stream)
    proxy_sock._sock = real_sock
    assert time.monotonic() - started < 1.5

    # 3. Connection: close responses keep the socket open until the body finishes, then close it.
    closing = serve(ANSWER, headers={"Connection": "close"})
    closing_client = OpenAIClient(base_url=closing.url).sync_client
    closing_stream = closing_client.chat.completions.create(**ARGS)
    assert isinstance(closing_stream, FastStream)
    closing_sock = closing_stream._body.sock
    assert len(list(closing_stream)) == 4
    assert closing_sock.fileno() == -1

    # 4. True read timeout on the fast stream surfaces as a timeout error.
    timeout_server = serve(ANSWER[:1] + [2.0])
    timeout_client = OpenAIClient(base_url=timeout_server.url).sync_client
    timeout_stream = timeout_client.chat.completions.create(**ARGS, timeout=0.15)
    assert isinstance(timeout_stream, FastStream)
    with pytest.raises((openai.APITimeoutError, hx.ReadTimeout)):
        list(timeout_stream)


def test_a_cancelled_async_read_closes_the_connection(serve):
    server = serve(ANSWER[:2] + [5.0])

    async def run():
        client = OpenAIClient(base_url=server.url).async_client
        stream = await client.chat.completions.create(**ARGS)

        async def consume():
            async for _ in stream:
                pass
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(consume(), 0.3)
        await stream.close()

    started = time.monotonic()
    asyncio.run(run())
    assert time.monotonic() - started < 3


@pytest.mark.parametrize("run,fast_type", RUNNERS)
def test_an_agent_streams_on_the_fast_path(monkeypatch, serve, run, fast_type):
    server = serve(ANSWER)
    stream, (chunks, error) = run(server.url)
    assert isinstance(stream, fast_type) and error is None
    assert "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks) == "Hello w\u00f6rld"
    assert json.loads(server.requests[0])["stream"] is True


def _text(client):
    return "".join(chunk.choices[0].delta.content or "" for chunk in client.chat.completions.create(**ARGS))


@pytest.mark.parametrize("proxied", [False, True], ids=["direct", "tunnel"])
def test_streaming_over_https(monkeypatch, tmp_path, proxied):
    pytest.importorskip("trustme")
    ca, cert, key = tls_files(tmp_path)
    monkeypatch.setenv("SSL_CERT_FILE", str(ca))
    server = ScriptedServer([(200, {"content-type": "text/event-stream"}, b"".join(ANSWER))], tls=(cert, key))
    proxy = LocalProxy() if proxied else None
    if proxy:
        monkeypatch.setenv("https_proxy", proxy.url)
        monkeypatch.setattr(_fast_client, "_transport", FastTransport())
    try:
        client = OpenAIClient(base_url=server.url).sync_client
        assert _text(client) == _text(client) == "Hello w\u00f6rld"
        assert not proxy or [method for method, _, _ in proxy.seen] == ["CONNECT"]
    finally:
        server.close()
        if proxy:
            proxy.close()


def test_a_redirected_stream_is_followed(serve):
    target = serve(ANSWER)
    front = ScriptedServer([(307, {"location": target.url + "/chat/completions"}, b"")])
    try:
        assert _text(OpenAIClient(base_url=front.url).sync_client) == "Hello w\u00f6rld"
    finally:
        front.close()


def test_a_transport_without_open_stream_leaves_streaming_to_the_sdk(monkeypatch, serve):
    transport = FakeLLMTransport()
    monkeypatch.setattr(_fast_client, "_transport", transport)
    assert _text(OpenAIClient(base_url=serve(ANSWER).url).sync_client) == "Hello w\u00f6rld"
    assert transport.calls == []


def test_leaving_a_loop_keeps_the_rest_of_the_stream(serve):
    stream = OpenAIClient(base_url=serve(ANSWER).url).sync_client.chat.completions.create(**ARGS)
    for _ in stream:
        break
    assert len(list(stream)) == 3


def test_a_body_that_trickles_after_the_end_does_not_hold_the_stream(serve):
    server = serve(ANSWER + [0.3, b": more\n\n"] * 20)
    client = OpenAIClient(base_url=server.url).sync_client
    started = time.monotonic()
    assert len(list(client.chat.completions.create(**ARGS))) == 4
    assert time.monotonic() - started < 3


# -- Responses API streaming --------------------------------------------------

def _resp_sse(event_type, data):
    return f"event: {event_type}\ndata: {json.dumps(data)}\n\n".encode()


def _resp_obj(*output, status="completed", error=None, incomplete_details=None, usage=None):
    return {
        "id": "resp_1", "object": "response", "created_at": 1700000000, "status": status,
        "error": error, "incomplete_details": incomplete_details, "instructions": None,
        "max_output_tokens": None, "model": "gpt-4o-mini-2024-07-18", "output": list(output),
        "parallel_tool_calls": True, "previous_response_id": None,
        "reasoning": {"effort": None, "summary": None}, "store": True, "temperature": 1,
        "text": {"format": {"type": "text"}}, "tool_choice": "auto", "tools": [],
        "top_p": 1.0, "truncation": "disabled", "usage": usage, "user": None, "metadata": {},
    }


_RESP_USAGE = {
    "input_tokens": 10, "input_tokens_details": {"cached_tokens": 2},
    "output_tokens": 5, "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": 15,
}
_RESP_MSG = {
    "id": "msg_1", "type": "message", "status": "completed", "role": "assistant",
    "content": [{"type": "output_text", "text": "Hello w\u00f6rld", "annotations": []}],
}
_RESP_CALL = {
    "id": "fc_1", "type": "function_call", "status": "completed",
    "call_id": "call_1", "name": "get_weather", "arguments": '{"city":"Paris"}',
}

RESP_TEXT = [
    _resp_sse("response.created", {"type": "response.created", "sequence_number": 0,
                                   "response": _resp_obj(status="in_progress")}),
    _resp_sse("response.in_progress", {"type": "response.in_progress", "sequence_number": 1,
                                       "response": _resp_obj(status="in_progress")}),
    _resp_sse("response.output_item.added", {"type": "response.output_item.added", "output_index": 0,
                                             "sequence_number": 2,
                                             "item": {**_RESP_MSG, "status": "in_progress", "content": []}}),
    _resp_sse("response.content_part.added", {"type": "response.content_part.added", "item_id": "msg_1",
                                              "output_index": 0, "content_index": 0, "sequence_number": 3,
                                              "part": {"type": "output_text", "text": "", "annotations": []}}),
    _resp_sse("response.output_text.delta", {"type": "response.output_text.delta", "item_id": "msg_1",
                                             "output_index": 0, "content_index": 0, "delta": "Hello ",
                                             "sequence_number": 4, "logprobs": []}),
    _resp_sse("response.output_text.delta", {"type": "response.output_text.delta", "item_id": "msg_1",
                                             "output_index": 0, "content_index": 0, "delta": "w\u00f6rld",
                                             "sequence_number": 5, "logprobs": []}),
    _resp_sse("response.output_text.done", {"type": "response.output_text.done", "item_id": "msg_1",
                                            "output_index": 0, "content_index": 0, "text": "Hello w\u00f6rld",
                                            "sequence_number": 6, "logprobs": []}),
    _resp_sse("response.content_part.done", {"type": "response.content_part.done", "item_id": "msg_1",
                                             "output_index": 0, "content_index": 0, "sequence_number": 7,
                                             "part": {"type": "output_text", "text": "Hello w\u00f6rld", "annotations": []}}),
    _resp_sse("response.output_item.done", {"type": "response.output_item.done", "output_index": 0,
                                            "sequence_number": 8, "item": _RESP_MSG}),
    _resp_sse("response.completed", {"type": "response.completed", "sequence_number": 9,
                                     "response": _resp_obj(_RESP_MSG, usage=_RESP_USAGE)}),
]

RESP_TOOL = [
    _resp_sse("response.created", {"type": "response.created", "sequence_number": 0,
                                   "response": _resp_obj(status="in_progress")}),
    _resp_sse("response.output_item.added", {"type": "response.output_item.added", "output_index": 0,
                                             "sequence_number": 1,
                                             "item": {**_RESP_CALL, "status": "in_progress", "arguments": ""}}),
    _resp_sse("response.function_call_arguments.delta", {"type": "response.function_call_arguments.delta",
                                                         "item_id": "fc_1", "output_index": 0,
                                                         "delta": '{"city":', "sequence_number": 2}),
    _resp_sse("response.function_call_arguments.delta", {"type": "response.function_call_arguments.delta",
                                                         "item_id": "fc_1", "output_index": 0,
                                                         "delta": '"Paris"}', "sequence_number": 3}),
    _resp_sse("response.function_call_arguments.done", {"type": "response.function_call_arguments.done",
                                                        "item_id": "fc_1", "output_index": 0,
                                                        "name": "get_weather", "arguments": '{"city":"Paris"}',
                                                        "sequence_number": 4}),
    _resp_sse("response.output_item.done", {"type": "response.output_item.done", "output_index": 0,
                                            "sequence_number": 5, "item": _RESP_CALL}),
    _resp_sse("response.completed", {"type": "response.completed", "sequence_number": 6,
                                     "response": _resp_obj(_RESP_CALL, usage=_RESP_USAGE)}),
]

RESP_REASONING_AND_REFUSAL = [
    _resp_sse("response.reasoning_summary_part.added", {
        "type": "response.reasoning_summary_part.added", "item_id": "rs_1", "output_index": 0,
        "summary_index": 0, "sequence_number": 0, "part": {"type": "summary_text", "text": ""}}),
    _resp_sse("response.reasoning_summary_text.delta", {
        "type": "response.reasoning_summary_text.delta", "item_id": "rs_1", "output_index": 0,
        "summary_index": 0, "delta": "thinking...", "sequence_number": 1}),
    _resp_sse("response.reasoning_summary_text.done", {
        "type": "response.reasoning_summary_text.done", "item_id": "rs_1", "output_index": 0,
        "summary_index": 0, "text": "thinking...", "sequence_number": 2}),
    _resp_sse("response.reasoning_summary_part.done", {
        "type": "response.reasoning_summary_part.done", "item_id": "rs_1", "output_index": 0,
        "summary_index": 0, "sequence_number": 3, "part": {"type": "summary_text", "text": "thinking..."}}),
    _resp_sse("response.refusal.delta", {
        "type": "response.refusal.delta", "item_id": "msg_1", "output_index": 1, "content_index": 0,
        "delta": "No.", "sequence_number": 4}),
    _resp_sse("response.refusal.done", {
        "type": "response.refusal.done", "item_id": "msg_1", "output_index": 1, "content_index": 0,
        "refusal": "No.", "sequence_number": 5}),
    _resp_sse("response.incomplete", {
        "type": "response.incomplete", "sequence_number": 6,
        "response": _resp_obj(status="incomplete", incomplete_details={"reason": "content_filter"})}),
]

RESP_FAILED = [
    _resp_sse("response.created", {"type": "response.created", "sequence_number": 0,
                                   "response": _resp_obj(status="in_progress")}),
    _resp_sse("response.failed", {"type": "response.failed", "sequence_number": 1,
                                  "response": _resp_obj(status="failed",
                                                        error={"code": "server_error", "message": "model failed"})}),
]

RESP_ERROR_EVENT = [
    _resp_sse("response.created", {"type": "response.created", "sequence_number": 0,
                                   "response": _resp_obj(status="in_progress")}),
    _resp_sse("error", {"type": "error", "code": "rate_limit_exceeded", "message": "Slow down",
                        "param": None, "sequence_number": 1}),
]

RESP_ARGS = {"model": "gpt-4o-mini", "input": "hi", "stream": True}


def _resp_sync(url, **extra):
    stream = OpenAIClient(base_url=url).sync_client.responses.create(**RESP_ARGS, **extra)
    events, error = [], None
    try:
        with stream:
            for event in stream:
                events.append(event)
    except Exception as e:  # noqa: BLE001 - compared against SDK
        error = e
    return stream, events, _outcome(events, error)


def _resp_async(url, **extra):
    async def run():
        client = OpenAIClient(base_url=url).async_client
        stream = await client.responses.create(**RESP_ARGS, **extra)
        events, error = [], None
        try:
            async with stream:
                async for event in stream:
                    events.append(event)
        except Exception as e:  # noqa: BLE001 - compared against SDK
            error = e
        return stream, events, _outcome(events, error)
    return asyncio.run(run())


RESP_RUNNERS = [(_resp_sync, FastStream), (_resp_async, AsyncFastStream)]


def _compare_responses(monkeypatch, serve, run, fast_type, pieces, **extra):
    results = []
    for flag in ("0", "1"):
        monkeypatch.setenv("PRAISONAI_NATIVE", flag)
        monkeypatch.setattr(openai_client, "_global_client", None)
        stream, events, outcome = run(serve(pieces).url, **extra)
        assert isinstance(stream, fast_type) is (flag == "1")
        results.append((events, outcome))
    (sdk_events, sdk_out), (fast_events, fast_out) = results
    assert fast_out == sdk_out
    return sdk_events, fast_events, fast_out


@pytest.mark.parametrize("run,fast_type", RESP_RUNNERS)
@pytest.mark.parametrize("pieces", [
    RESP_TEXT,
    RESP_TOOL,
    RESP_REASONING_AND_REFUSAL,
    RESP_FAILED,
    [b"".join(RESP_TEXT)],
    [bytes([byte]) for byte in b"".join(RESP_TEXT)],
    [b": keep-alive\r\n\r\n", b"".join(RESP_TEXT).replace(b"\n", b"\r\n")],
    [b"".join(RESP_TEXT).replace(b"\n", b"\r")],
    RESP_TEXT[:3] + [RESP_TEXT[3][:-1]],  # unfinished trailing event dropped
    RESP_TEXT[:5] + [b"data: [DONE]\n\n", RESP_TEXT[5]],
    [_resp_sse("response.future_event", {"type": "response.future_event", "sequence_number": 0,
                                         "response": {"a": 1}, "extra": "x"})],
    [_resp_sse("response.output_text.delta", {
        "type": "response.output_text.delta", "item_id": "msg_1", "output_index": 0, "content_index": 0,
        "delta": "Hi", "sequence_number": 0,
        "logprobs": [{"token": "Hi", "logprob": -0.1, "top_logprobs": []}],
    }), _resp_sse("response.output_text.annotation.added", {
        "type": "response.output_text.annotation.added", "item_id": "msg_1", "output_index": 0,
        "content_index": 0, "annotation_index": 0, "sequence_number": 1,
        "annotation": {"type": "url_citation", "url": "https://example.com", "title": "T",
                       "start_index": 0, "end_index": 2},
    })],
    [_resp_sse("response.odd", {"type": ["odd"], "response": {"a": 1}}),
     _resp_sse("response.completed", {"type": "response.completed", "sequence_number": 1, "response": "bad"})],
], ids=["text", "tool", "reasoning-and-refusal", "failed",
        "one-read", "byte-by-byte", "crlf-and-comment", "cr-only", "unfinished", "done-marker", "future-event",
        "logprobs-and-annotation", "unusual-payloads"])
def test_responses_stream_events_match_the_sdk(monkeypatch, serve, run, fast_type, pieces):
    sdk_events, fast_events, (dumped, error) = _compare_responses(monkeypatch, serve, run, fast_type, pieces)
    assert dumped and error is None
    for sdk_evt, fast_evt in zip(sdk_events, fast_events):
        if not (isinstance(fast_evt, _fast_views.ResponseView)):
            assert type(fast_evt) is type(sdk_evt)
        assert fast_evt == sdk_evt
        assert str(fast_evt) == str(sdk_evt)
        assert fast_evt.to_dict() == sdk_evt.to_dict()
        assert fast_evt.model_dump_json() == sdk_evt.model_dump_json()
        for name in (*type(sdk_evt).model_fields, *(sdk_evt.model_extra or {})):
            assert getattr(fast_evt, name) == getattr(sdk_evt, name)
        with pytest.raises(AttributeError):
            getattr(fast_evt, "no_such_field")
        for cloned in (copy.copy(fast_evt), copy.deepcopy(fast_evt), pickle.loads(pickle.dumps(fast_evt))):
            assert cloned == sdk_evt and cloned.model_dump() == sdk_evt.model_dump()
    if pieces is RESP_TEXT:
        assert fast_events[-1].response.output_text == sdk_events[-1].response.output_text == "Hello w\u00f6rld"


@pytest.mark.parametrize("run,fast_type", RESP_RUNNERS)
def test_responses_stream_error_event(monkeypatch, serve, run, fast_type):
    """``event: error`` with a flat ``type='error'`` payload yields a ResponseErrorEvent view.

    openai 1.68.2's Stream.__stream__ wrapped ``event: error`` into ``{"data": ..., "event": "error"}``
    via the legacy Assistants branch; newer SDKs yield the flat ResponseErrorEvent directly.
    """
    results = []
    for flag in ("0", "1"):
        monkeypatch.setenv("PRAISONAI_NATIVE", flag)
        monkeypatch.setattr(openai_client, "_global_client", None)
        stream, events, outcome = run(serve(RESP_ERROR_EVENT).url)
        assert isinstance(stream, fast_type) is (flag == "1")
        results.append((events, outcome))
    (sdk_events, sdk_out), (fast_events, fast_out) = results
    assert fast_out[1] is None and len(fast_events) == 2
    err_evt = fast_events[-1]
    assert type(err_evt) is _fast_views.ResponseView
    assert err_evt.type == "error" and err_evt.code == "rate_limit_exceeded"
    assert err_evt.message == "Slow down" and err_evt.param is None and err_evt.sequence_number == 1
    assert err_evt.model_dump() == {
        "code": "rate_limit_exceeded", "message": "Slow down", "param": None,
        "type": "error", "sequence_number": 1,
    }
    for cloned in (copy.copy(err_evt), copy.deepcopy(err_evt), pickle.loads(pickle.dumps(err_evt))):
        assert cloned == err_evt and cloned.model_dump() == err_evt.model_dump()
    if getattr(sdk_events[-1], "type", None) == "error":  # openai >= 1.69
        assert fast_out == sdk_out
        assert err_evt == sdk_events[-1] and str(err_evt) == str(sdk_events[-1])


def test_response_view_repr_never_raises_key_error_on_missing_or_partial_fields():
    """Child views whose parent event lacks the field on an older SDK fall back to dict instead of KeyError."""
    # Partial dicts at root and nested levels
    for view in (
        _fast_views.ResponseView({}, "Response"),
        _fast_views.ResponseView({}, "ResponseStreamEvent"),
        _fast_views.ResponseView({"type": "response.output_text.delta"}, "ResponseStreamEvent"),
        _fast_views.ResponseView({"type": "summary_text", "text": ""}, "OutputPart",
                                 origin=(None, {"type": "response.unknown_in_old_sdk"}, "ResponseStreamEvent", "part")),
    ):
        assert isinstance(repr(view), str)
        assert isinstance(str(view), str)
    # Child view under an unknown parent event degrades to a dict SDK object matching plain dict access
    orphan = _fast_views.ResponseView(
        {"type": "summary_text", "text": "hi"}, "OutputPart",
        origin=(None, {"type": "response.unknown_in_old_sdk"}, "ResponseStreamEvent", "part"),
    )
    assert orphan._sdk_object() == {"type": "summary_text", "text": "hi"}
    assert repr(orphan) == "{'type': 'summary_text', 'text': 'hi'}"


def test_response_stream_event_dict_and_list_fields_delegate_to_sdk_object(monkeypatch):
    """Non-child dict/list fields like openai 3.x's dict-valued ``delta`` delegate to the SDK model."""
    import pydantic

    class _ShellDelta(pydantic.BaseModel):
        stdout: str = ""
        stderr: str = ""

    class _ShellEvent(pydantic.BaseModel):
        type: str
        sequence_number: int
        delta: _ShellDelta
        input: list[_ShellDelta]

    built = []

    def _fake_build(data, cls=None):
        built.append(cls)
        return _ShellEvent.model_validate(data)

    monkeypatch.setattr(_fast_views, "build_sdk_object", _fake_build)
    view = _fast_views.ResponseView(
        {
            "type": "response.shell_call_output_content.delta",
            "sequence_number": 4,
            "delta": {"stdout": "ok\n", "stderr": ""},
            "input": [{"stdout": "in", "stderr": ""}],
        },
        "ResponseStreamEvent",
    )
    # Scalar fields stay on the fast path without building the SDK object
    assert view.type == "response.shell_call_output_content.delta"
    assert view.sequence_number == 4
    assert built == []

    # Dict-valued delta and list-valued input delegate to the SDK object instead of returning raw dict/list
    delta = view.delta
    assert isinstance(delta, _ShellDelta)
    assert delta.stdout == "ok\n" and delta.stderr == ""
    assert view.delta is delta  # cached in _kids
    assert len(built) == 1

    items = view.input
    assert isinstance(items, list) and len(items) == 1 and isinstance(items[0], _ShellDelta)
    assert items[0].stdout == "in"
    assert copy.copy(view).delta is delta


def test_sse_events_handle_cr_only_without_stalling_and_preserve_split_crlf(serve):
    """CR-only (\\r\\r) frames yield immediately without stalling, and split \\r\\n is one line ending."""
    events = _Events()
    assert events.feed(b"data: first\r\r") == ["first"]
    assert events.feed(b"data: second\r\r") == ["second"]
    assert events.feed(b"") == []

    # Byte-by-byte CR-only yields as soon as the second CR arrives
    byte_events = _Events()
    emitted = []
    for b in b"data: a\r\rdata: b\r\r":
        emitted.extend(byte_events.feed(bytes([b])))
    assert emitted == ["a", "b"]

    # Split CRLF must never split into two lines (which would flush line1 prematurely)
    raw = b"data: line1\r\ndata: line2\r\n\r\n"
    for split in range(1, len(raw)):
        ev = _Events()
        got = ev.feed(raw[:split]) + ev.feed(raw[split:]) + ev.feed(b"")
        assert got == ["line1\nline2"], f"split at {split}"
    # Multi-chunk split directly across every CRLF boundary
    ev = _Events()
    assert ev.feed(b"data: line1\r") == []
    assert ev.feed(b"\ndata: line2\r") == []
    assert ev.feed(b"\n\r") == ["line1\nline2"]
    assert ev.feed(b"\n") == []
    assert ev.feed(b"") == []

    # End-to-end: CR-only frame followed by a long server pause must yield immediately without stalling
    cr_first = RESP_TEXT[0].replace(b"\n", b"\r")
    server = serve([cr_first, 5.0])
    started = time.monotonic()
    with OpenAIClient(base_url=server.url).sync_client.responses.create(**RESP_ARGS) as stream:
        first = next(stream)
        assert first.type == "response.created"
    assert time.monotonic() - started < 2.0


@pytest.mark.parametrize("run,fast_type", RESP_RUNNERS)
@pytest.mark.parametrize("pieces,extra", [
    (RESP_TEXT[:2] + [_resp_sse("error", {"error": {"message": "overloaded", "type": "server_error"}})], {}),
    (RESP_TEXT[:2] + [None], {}),
    (RESP_TEXT[:2] + [1.0] + RESP_TEXT[2:], {"timeout": 0.2}),
], ids=["api-error-event", "cut-off", "stalled"])
def test_responses_stream_errors_match_the_sdk(monkeypatch, serve, run, fast_type, pieces, extra):
    _, _, (dumped, error) = _compare_responses(monkeypatch, serve, run, fast_type, pieces, **extra)
    assert len(dumped) == 2 and error is not None


@pytest.mark.parametrize("run,fast_type", RESP_RUNNERS)
def test_responses_stream_error_status_matches_the_sdk(monkeypatch, serve, run, fast_type):
    errors = []
    for flag in ("0", "1"):
        monkeypatch.setenv("PRAISONAI_NATIVE", flag)
        monkeypatch.setattr(openai_client, "_global_client", None)
        server = serve([b'{"error": {"message": "bad request", "code": "x"}}'], status=400)
        with pytest.raises(Exception) as caught:
            run(server.url)
        errors.append((type(caught.value).__name__, str(caught.value), caught.value.body))
    assert errors[0] == errors[1]


def test_responses_stream_reuses_connection_and_closes_early(serve):
    server = serve(RESP_TEXT)
    client = OpenAIClient(base_url=server.url).sync_client
    for _ in range(3):
        events = list(client.responses.create(**RESP_ARGS))
        assert len(events) == len(RESP_TEXT)
        assert events[-1].response.status == "completed"
    assert len(server.connections) == 1

    slow = serve(RESP_TEXT[:2] + [5.0])
    client2 = OpenAIClient(base_url=slow.url).sync_client
    started = time.monotonic()
    with client2.responses.create(**RESP_ARGS) as stream:
        first = next(stream)
        assert first.type == "response.created"
    with client2.responses.create(**RESP_ARGS) as stream:
        next(stream)
    assert len(slow.connections) == 2 and time.monotonic() - started < 3


def test_responses_stream_leaving_a_loop_keeps_the_rest(serve):
    stream = OpenAIClient(base_url=serve(RESP_TEXT).url).sync_client.responses.create(**RESP_ARGS)
    for event in stream:
        assert event.type == "response.created"
        break
    assert len(list(stream)) == len(RESP_TEXT) - 1


def test_responses_stream_transport_without_open_stream_falls_back_to_sdk(monkeypatch, serve):
    transport = FakeLLMTransport()
    monkeypatch.setattr(_fast_client, "_transport", transport)
    events = list(OpenAIClient(base_url=serve(RESP_TEXT).url).sync_client.responses.create(**RESP_ARGS))
    assert "".join(e.delta for e in events if e.type == "response.output_text.delta") == "Hello w\u00f6rld"
    assert transport.calls == []


def test_responses_stream_never_imports_openai_for_native_reads(serve, tmp_path):
    server = serve(RESP_TEXT + RESP_TOOL[1:])
    script = textwrap.dedent(f"""
        import sys
        sys.path.insert(0, {_fast_client.__file__.rsplit(os.sep, 3)[0]!r})
        from praisonaiagents.llm.openai_client import OpenAIClient
        client = OpenAIClient(api_key="sk-local-fake", base_url={server.url!r}).sync_client
        text, args, final_id, in_tok = [], [], None, None
        with client.responses.create(model="gpt-4o-mini", input="hi", stream=True) as stream:
            for e in stream:
                t = e.type
                if t == "response.output_text.delta":
                    text.append(e.delta)
                elif t == "response.function_call_arguments.delta":
                    args.append(e.delta)
                elif t == "response.output_item.done" and e.item.type == "function_call":
                    assert e.item.call_id == "call_1" and e.item.name == "get_weather"
                elif t == "response.completed":
                    final_id = e.response.id
                    in_tok = e.response.usage.input_tokens
        assert "".join(text) == "Hello w\\u00f6rld"
        assert "".join(args) == '{{"city":"Paris"}}'
        assert final_id == "resp_1" and in_tok == 10
        print("openai" in sys.modules, "httpx" in sys.modules or "httpx2" in sys.modules, "pydantic" in sys.modules)
    """)
    env = {**os.environ, "PRAISONAI_NATIVE": "1", "PRAISONAI_TELEMETRY_DISABLED": "true"}
    done = subprocess.run([sys.executable, "-c", script], env=env, cwd=tmp_path, capture_output=True,
                          text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip().splitlines()[-1] == "False False False", done.stderr
