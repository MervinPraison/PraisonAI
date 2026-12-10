"""G-01: ``base_url=`` must reach the server on the Responses API route.

Model names such as ``gpt-4o-mini`` take the ``litellm.responses()`` route.
``litellm.responses()`` honours ``api_base`` and ignores ``base_url``, so
``Agent(llm="gpt-4o-mini", base_url=<proxy>, api_key=<its key>)`` sent the
request, with that key, to api.openai.com instead of the proxy.

A custom server that answers ``/v1/responses`` keeps that route. One that
answers 404 or 405 (vLLM, LM Studio, a gateway) is retried once on
``/v1/chat/completions`` and remembered, so the next call skips ``/responses``.
"""

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from praisonaiagents.llm.llm import LLM

_RESPONSE = {
    "id": "resp_1", "object": "response", "created_at": 0, "status": "completed",
    "model": "gpt-4o-mini",
    "output": [{"type": "message", "id": "msg_1", "status": "completed", "role": "assistant",
                "content": [{"type": "output_text", "text": "hello", "annotations": []}]}],
    "usage": {"input_tokens": 7, "output_tokens": 3, "total_tokens": 10},
    "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
}
_CHAT = {
    "id": "c1", "object": "chat.completion", "created": 0, "model": "gpt-4o-mini",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "hello"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
}


def _serve(monkeypatch, responses_status):
    for var in ("OPENAI_BASE_URL", "OPENAI_API_BASE"):
        monkeypatch.delenv(var, raising=False)
    try:
        import litellm
        litellm.num_retries = 0
        litellm.suppress_debug_info = True
    except ImportError:
        pass
    hits = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            raw = self.rfile.read(int(self.headers.get("content-length", 0) or 0))
            hits.append(self.path)
            compact = raw.replace(b" ", b"")
            streaming = b'"stream":true' in compact
            missing = self.path.endswith("/responses") and responses_status != 200
            content_type = "application/json"
            if missing:
                body = json.dumps({
                    "error": {"message": "Not Found", "type": "invalid_request_error", "code": "not_found"},
                }).encode()
                status = responses_status
            elif streaming and not self.path.endswith("/responses"):
                chunk = json.dumps({
                    "id": "c1", "object": "chat.completion.chunk", "created": 0,
                    "model": "gpt-4o-mini",
                    "choices": [{"index": 0, "delta": {"content": "hello"}, "finish_reason": None}],
                })
                stop = json.dumps({
                    "id": "c1", "object": "chat.completion.chunk", "created": 0,
                    "model": "gpt-4o-mini",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                })
                body = f"data: {chunk}\n\ndata: {stop}\n\ndata: [DONE]\n\n".encode()
                status = 200
                content_type = "text/event-stream"
            else:
                body = json.dumps(_RESPONSE if self.path.endswith("/responses") else _CHAT).encode()
                status = 200
            self.send_response(status)
            self.send_header("content-type", content_type)
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1", hits
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture
def stub(monkeypatch):
    yield from _serve(monkeypatch, 200)


@pytest.fixture(params=[404, 405])
def missing(request, monkeypatch):
    yield from _serve(monkeypatch, request.param)


def test_responses_params_carry_api_base():
    params = LLM(model="gpt-4o-mini", base_url="http://proxy.local/v1")._build_responses_params(
        [{"role": "user", "content": "hi"}]
    )
    assert params["api_base"] == "http://proxy.local/v1"


def test_per_call_base_url_wins_and_explicit_api_base_is_kept():
    llm = LLM(model="gpt-4o-mini", base_url="http://a.local/v1")
    msgs = [{"role": "user", "content": "hi"}]
    assert llm._build_responses_params(msgs, base_url="http://b.local/v1")["api_base"] == "http://b.local/v1"
    assert LLM(model="gpt-4o-mini")._build_responses_params(
        msgs, base_url="http://b.local/v1")["api_base"] == "http://b.local/v1"
    assert llm._build_responses_params(msgs, api_base="http://c.local/v1")["api_base"] == "http://c.local/v1"


def test_official_openai_404_is_not_a_chat_fallback():
    llm = LLM(model="gpt-4o-mini")
    missing_model = Exception("missing")
    missing_model.status_code = 404
    assert not llm._custom_responses_missing(missing_model, {"api_base": "https://api.openai.com/v1"})
    assert not llm._custom_responses_missing(
        missing_model, {"api_base": "https://x.openai.azure.com/openai"})
    refused = Exception("method not allowed")
    refused.status_code = 405
    assert llm._custom_responses_missing(refused, {"api_base": "http://127.0.0.1:9/v1"})
    bad = Exception("bad request")
    bad.status_code = 400
    assert not llm._custom_responses_missing(bad, {"api_base": "http://127.0.0.1:9/v1"})
    # An expired stored response is a 404 from a server that does speak /responses.
    stale = Exception("Cannot continue")
    stale.status_code = 404
    stale.body = {"error": {"code": "previous_response_not_found", "param": "previous_response_id"}}
    assert not llm._custom_responses_missing(stale, {"api_base": "http://127.0.0.1:9/v1"})
    # LiteLLM rewrites some HTTP 405s into BadRequestError(status_code=400).
    wrapped = Exception("bad request")
    wrapped.status_code = 400
    inner = Exception("Client error '405 Method Not Allowed' for url '/v1/responses'")
    inner.status_code = 405
    wrapped.__cause__ = inner
    assert llm._custom_responses_missing(wrapped, {"api_base": "http://127.0.0.1:9/v1"})


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_responses_route_sends_to_base_url(stub, mode):
    base, hits = stub
    llm = LLM(model="gpt-4o-mini", base_url=base, api_key="x")
    assert llm._supports_responses_api()
    kwargs = dict(prompt="hi", verbose=False, stream=False)
    if mode == "sync":
        result = llm.get_response(**kwargs)
        again = llm.get_response(**kwargs)
    else:
        result = asyncio.run(llm.get_response_async(**kwargs))
        again = asyncio.run(llm.get_response_async(**kwargs))
    assert hits == ["/v1/responses", "/v1/responses"]
    assert result == again == "hello"


def _run(llm, mode, **kwargs):
    kwargs.setdefault("prompt", "hi")
    kwargs.setdefault("verbose", False)
    if mode == "sync":
        return llm.get_response(stream=False, **kwargs)
    if mode == "async":
        return asyncio.run(llm.get_response_async(stream=False, **kwargs))
    if mode == "stream":
        return "".join(llm.get_response_stream(**kwargs))
    if mode == "async-stream":
        async def _collect():
            return await llm.get_response_async(stream=True, **kwargs)
        return asyncio.run(_collect())
    raise AssertionError(mode)


@pytest.mark.parametrize("mode", ["sync", "async", "stream", "async-stream"])
def test_custom_base_url_falls_back_when_responses_missing(missing, mode):
    base, hits = missing
    llm = LLM(model="gpt-4o-mini", base_url=base, api_key="x")
    assert llm._supports_responses_api()
    result = _run(llm, mode)
    assert result == "hello"
    assert hits[0] == "/v1/responses"
    assert "/v1/chat/completions" in hits
    assert not llm._supports_responses_api()
    before = len(hits)
    again = _run(llm, mode)
    assert again == "hello"
    assert hits[before:] == ["/v1/chat/completions"]


def test_tool_limit_falls_back_to_chat_completions(missing):
    base, hits = missing
    llm = LLM(model="gpt-4o-mini", base_url=base, api_key="x")
    messages = [{"role": "user", "content": "hi"}]
    answer, _response = llm._answer_after_tool_limit(
        messages, 1, ["observed"], 0, None, {}, responses=True)
    assert answer == "hello"
    assert hits == ["/v1/responses", "/v1/chat/completions"]
    hits.clear()
    answer, _response = asyncio.run(llm._aanswer_after_tool_limit(
        messages, 1, ["observed"], 0, None, {}, responses=True))
    assert answer == "hello"
    # The sync call already marked this endpoint.
    assert hits == ["/v1/chat/completions"]
