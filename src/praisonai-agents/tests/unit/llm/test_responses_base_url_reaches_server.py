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


@pytest.fixture(autouse=True)
def _isolated_home(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


class _Hits(list):
    """Request paths, plus the parsed JSON body of each POST."""

    def __init__(self):
        super().__init__()
        self.bodies = []


def _serve(monkeypatch, responses_status):
    for var in ("OPENAI_BASE_URL", "OPENAI_API_BASE"):
        monkeypatch.delenv(var, raising=False)
    try:
        import litellm
        monkeypatch.setattr(litellm, "num_retries", 0)
        monkeypatch.setattr(litellm, "suppress_debug_info", True)
    except ImportError:
        pass
    hits = _Hits()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            raw = self.rfile.read(int(self.headers.get("content-length", 0) or 0))
            hits.append(self.path)
            try:
                hits.bodies.append(json.loads(raw.decode() or "{}"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                hits.bodies.append({})
            compact = raw.replace(b" ", b"")
            streaming = b'"stream":true' in compact
            response_status = responses_status(self.path) if callable(responses_status) else responses_status
            missing = self.path.endswith("/responses") and response_status != 200
            content_type = "application/json"
            if missing:
                body = json.dumps({"detail": "Method Not Allowed"} if response_status == 405 else {
                    "error": {"message": "Not Found", "type": "invalid_request_error", "code": "not_found"},
                }).encode()
                status = response_status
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


@pytest.fixture
def missing_404(monkeypatch):
    yield from _serve(monkeypatch, 404)


@pytest.fixture
def mixed_gateway(monkeypatch):
    yield from _serve(monkeypatch, lambda path: 404 if path.startswith("/v1/") else 200)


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
    # A server error raised while an earlier 404 was being handled is not a missing route.
    outage = Exception("upstream down")
    outage.status_code = 500
    outage.__context__ = inner
    assert not llm._custom_responses_missing(outage, {"api_base": "http://127.0.0.1:9/v1"})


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


@pytest.mark.parametrize("stored", [False, True], ids=["plain", "server_side_conversation"])
@pytest.mark.parametrize("mode", ["sync", "async", "stream", "async-stream"])
def test_custom_base_url_falls_back_when_responses_missing(missing, mode, stored):
    base, hits = missing
    llm = LLM(model="gpt-4o-mini", base_url=base, api_key="x", server_side_conversation=stored)
    assert llm._supports_responses_api()
    result = _run(llm, mode)
    assert result == "hello"
    assert hits == ["/v1/responses", "/v1/chat/completions"]  # the missing route is not tried again
    assert llm._responses_fallback_marked(base)
    before = len(hits)
    again = _run(llm, mode)
    assert again == "hello"
    assert hits[before:] == ["/v1/chat/completions"]


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("after_output", [False, True], ids=["before-output", "partial-output"])
def test_lazy_stream_missing_route_respects_emitted_output(monkeypatch, mode, after_output):
    import litellm

    from praisonaiagents.llm.llm import _ResponsesEndpointMissing

    base = "http://127.0.0.1:9/v1"
    llm = LLM(model="gpt-4o-mini", base_url=base, api_key="x")
    error = RuntimeError("Responses route not found")
    error.status_code = 404
    event = {"type": "response.output_text.delta", "delta": "partial"}
    emitted = []

    def responses(**params):
        def stream():
            if after_output:
                yield event
            raise error

        return stream()

    async def aresponses(**params):
        async def stream():
            if after_output:
                yield event
            raise error

        return stream()

    monkeypatch.setattr(litellm, "responses", responses)
    monkeypatch.setattr(litellm, "aresponses", aresponses)
    params = {"model": llm.model, "input": [{"role": "user", "content": "hi"}], "api_base": base}
    stream_opts = dict(stream_callback=emitted.append, emit_events=True)
    expected = RuntimeError if after_output else _ResponsesEndpointMissing
    with pytest.raises(expected) as raised:
        if mode == "sync":
            list(llm._responses_stream_events(params, **stream_opts))
        else:
            asyncio.run(llm._stream_responses_api_async_impl(params, **stream_opts))

    assert llm._responses_fallback_marked(base) == (not after_output)
    assert [e.content for e in emitted] == (["partial"] if after_output else [])
    if after_output:
        assert raised.value is error


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("refused", ["route", "store"])
def test_a_stored_conversation_tells_a_missing_route_from_a_refused_store(monkeypatch, mode, refused):
    """The first turn is stored; the second one continues it and gets the error."""
    import litellm

    from praisonaiagents.llm.llm import _ResponsesEndpointMissing

    class ServerError(Exception):
        status_code = 405 if refused == "route" else 404
        body = {"error": {"message": "Method Not Allowed"} if refused == "route"
                else {"message": "Unsupported parameter: store", "param": "store"}}

    sent = []

    def responses(**params):
        sent.append(params)
        if len(sent) > 1 and "store" in params:
            raise ServerError("refused")
        return [{"type": "response.output_text.delta", "delta": "hello"},
                {"type": "response.completed", "response": {"id": "resp_1", "status": "completed", "output": []}}]

    async def aresponses(**params):
        async def stream(events):
            for event in events:
                yield event

        return stream(responses(**params))

    def turn(*messages):
        params = llm._build_responses_params([{"role": role, "content": text} for role, text in messages])
        if mode == "sync":
            return llm._stream_responses_api_impl(params, verbose=False)[0]
        return asyncio.run(llm._stream_responses_api_async_impl(params))[0]

    monkeypatch.setattr(litellm, "responses", responses)
    monkeypatch.setattr(litellm, "aresponses", aresponses)
    base = "http://127.0.0.1:9/v1"
    llm = LLM(model="gpt-4o-mini", base_url=base, api_key="x", server_side_conversation=True)
    llm._retry_delay = 0.01
    history = [("user", "one"), ("assistant", "hello"), ("user", "two")]
    assert turn(history[0]) == "hello"
    if refused == "route":
        with pytest.raises(_ResponsesEndpointMissing):
            turn(*history)
        assert len(sent) == 2
    else:
        assert turn(*history) == "hello"
        assert len(sent) == 3
        assert "previous_response_id" not in sent[2] and len(sent[2]["input"]) == 3
    assert sent[1]["previous_response_id"] == "resp_1"
    assert llm._responses_fallback_marked(base) == (refused == "route")


def test_fallback_chat_request_carries_response_format(missing_404):
    """A 404 with output_pydantic must send response_format to /chat/completions."""
    from pydantic import BaseModel

    class City(BaseModel):
        name: str

    base, hits = missing_404
    llm = LLM(model="gpt-4o-mini", base_url=base, api_key="x")
    result = llm.get_response(
        prompt="hi", output_pydantic=City, verbose=False, stream=False,
        stop=["END"], seed=3,
    )
    assert result == "hello"
    responses = [body for path, body in zip(hits, hits.bodies) if path.endswith("/responses")]
    chats = [body for path, body in zip(hits, hits.bodies) if path.endswith("/chat/completions")]
    assert responses and responses[0]["text"]["format"]["type"] == "json_schema"
    assert chats, hits
    fmt = chats[0]["response_format"]
    assert fmt["type"] == "json_schema"
    assert fmt["json_schema"]["name"] == "City"
    assert fmt["json_schema"]["strict"] is True
    assert "name" in fmt["json_schema"]["schema"]["properties"]
    assert chats[0]["stop"] == ["END"]
    assert chats[0]["seed"] == 3


@pytest.mark.parametrize("mode", ["sync", "async", "async-stream"])
def test_unknown_previous_response_id_is_not_a_missing_route(missing_404, mode):
    """vLLM answers it with a plain 404: chat would answer without the earlier turns."""
    base, hits = missing_404
    llm = LLM(model="gpt-4o-mini", base_url=base, api_key="x")
    with pytest.raises(Exception, match="Not Found"):
        _run(llm, mode, previous_response_id="resp_gone")
    assert "/v1/chat/completions" not in hits
    assert not llm._responses_fallback_marked(base)


def test_missing_responses_cache_is_scoped_to_one_route():
    llm = LLM(model="gpt-4o-mini", base_url="https://example.invalid/legacy/v1")
    llm._mark_responses_fallback("https://example.invalid/legacy/v1/")
    assert llm._responses_fallback_marked("https://example.invalid:443/legacy/v1")
    assert not llm._responses_fallback_marked("https://example.invalid/modern/v1")
    assert not llm._responses_fallback_marked("http://example.invalid/legacy/v1")


@pytest.mark.parametrize("mode", ["sync", "async", "stream", "async-stream"])
def test_missing_responses_fallback_counts_each_network_attempt(missing_404, mode):
    base, hits = missing_404
    llm = LLM(model="gpt-4o-mini", base_url=base, api_key="x")
    permits = []

    class Limiter:
        def acquire(self):
            permits.append(True)

        async def acquire_async(self):
            permits.append(True)

    llm._rate_limiter = Limiter()
    assert _run(llm, mode) == "hello"
    assert hits == ["/v1/responses", "/v1/chat/completions"]
    assert len(permits) == 2


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_per_call_route_can_use_responses_after_default_fell_back(mixed_gateway, mode):
    default, hits = mixed_gateway
    override = default.removesuffix("/v1") + "/modern/v1"
    llm = LLM(model="gpt-4o-mini", base_url=default, api_key="x")
    assert _run(llm, mode) == "hello"
    json_result = _run(llm, mode, base_url=override)
    assert json_result == "hello"
    assert hits == ["/v1/responses", "/v1/chat/completions", "/modern/v1/responses"]


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("message,finish_reason,expected", [
    ({"content": "hello"}, "length", "length_truncated"),
    ({"content": None, "refusal": "I can't help with that."}, "stop", "refused"),
])
def test_first_chat_fallback_turn_keeps_its_outcome(
        missing_404, monkeypatch, mode, message, finish_reason, expected):
    base, _hits = missing_404
    monkeypatch.setitem(_CHAT["choices"][0], "message", {"role": "assistant", **message})
    monkeypatch.setitem(_CHAT["choices"][0], "finish_reason", finish_reason)
    llm = LLM(model="gpt-4o-mini", base_url=base, api_key="x")
    _run(llm, mode, output_continuation=False)
    assert llm._last_stop_reason == expected


@pytest.mark.parametrize("mode", ["sync", "async", "stream", "async-stream"])
def test_per_call_api_base_keeps_its_server_after_falling_back(mixed_gateway, mode):
    """completion() prefers base_url, so the instance server must not get the next turn."""
    missing, hits = mixed_gateway
    default = missing.removesuffix("/v1") + "/modern/v1"
    llm = LLM(model="gpt-4o-mini", base_url=default, api_key="x")
    assert _run(llm, mode, api_base=missing) == "hello"
    assert _run(llm, mode, api_base=missing) == "hello"
    assert hits == ["/v1/responses", "/v1/chat/completions", "/v1/chat/completions"]


def test_fallback_log_leaves_out_url_credentials(caplog):
    llm = LLM(model="gpt-4o-mini")
    with caplog.at_level("INFO", logger="praisonaiagents.llm.llm"):
        llm._mark_responses_fallback("https://user:hunter2@gw.invalid/v1?key=hunter3")
    assert "gw.invalid" in caplog.text
    assert "hunter" not in caplog.text


def test_fallback_request_is_the_ordinary_chat_request(missing_404):
    """Attachments and call options reach the server as the caller wrote them."""
    content = [
        {"type": "text", "text": "hi"},
        {"type": "image_url", "image_url": {"url": "https://example.invalid/a.png", "detail": "high"}},
        {"type": "file", "file": {"filename": "a.pdf", "file_data": "data:application/pdf;base64,AA=="}},
    ]
    base, hits = missing_404
    llm = LLM(model="gpt-5", base_url=base, api_key="x")
    assert _run(llm, "sync", prompt=content, reasoning_effort="low",
                response_format={"type": "json_object"}) == "hello"
    assert hits == ["/v1/responses", "/v1/chat/completions"]
    body = hits.bodies[1]
    assert body["messages"][-1]["content"] == content
    assert body["reasoning_effort"] == "low"
    assert body["response_format"] == {"type": "json_object"}


def test_first_fallback_turn_reports_detailed_usage(missing_404, monkeypatch):
    base, _hits = missing_404
    monkeypatch.setitem(_CHAT, "usage", {
        "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15,
        "prompt_tokens_details": {"cached_tokens": 4},
        "completion_tokens_details": {"reasoning_tokens": 3},
    })
    llm = LLM(model="gpt-4o-mini", base_url=base, api_key="x")
    _text, usage = _run(llm, "sync", return_token_usage=True)
    assert (usage.prompt_tokens, usage.cached_tokens, usage.reasoning_tokens) == (10, 4, 3)


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_tool_loop_runs_on_chat_completions_after_the_fallback(missing_404, monkeypatch, mode):
    base, hits = missing_404
    call = {"id": "t1", "type": "function", "function": {"name": "look", "arguments": '{"q": "a"}'}}
    monkeypatch.setitem(_CHAT["choices"][0], "message",
                        {"role": "assistant", "content": None, "tool_calls": [call]})
    monkeypatch.setitem(_CHAT["choices"][0], "finish_reason", "tool_calls")
    seen = []

    def look(q: str) -> str:
        """Look something up."""

    def execute(name, arguments, **_kwargs):
        seen.append((name, arguments))
        _CHAT["choices"][0]["message"] = {"role": "assistant", "content": "hello"}
        _CHAT["choices"][0]["finish_reason"] = "stop"
        return "found"

    llm = LLM(model="gpt-4o-mini", base_url=base, api_key="x")
    assert _run(llm, mode, tools=[look], execute_tool_fn=execute) == "hello"
    assert seen == [("look", {"q": "a"})]
    assert hits == ["/v1/responses", "/v1/chat/completions", "/v1/chat/completions"]
    assert [m["role"] for m in hits.bodies[-1]["messages"]][-2:] == ["assistant", "tool"]


@pytest.mark.parametrize("mode", ["sync", "async", "stream", "async-stream"])
def test_turn_tries_responses_only_once_when_the_server_is_not_the_instance_one(
        missing_404, monkeypatch, mode):
    """A failover profile sets its own URL, which the route check cannot see."""
    base, hits = missing_404
    llm = LLM(model="gpt-4o-mini", base_url=base, api_key="x")
    monkeypatch.setattr(llm, "_responses_fallback_marked", lambda _url: False)
    assert _run(llm, mode) == "hello"
    assert hits == ["/v1/responses", "/v1/chat/completions"]


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_responses_only_options_survive_on_every_chat_turn(missing_404, mode):
    """The turn that falls back and the later ones must send the same options."""
    def lookup(city: str) -> str:
        """Look a city up."""
        return city

    base, hits = missing_404
    llm = LLM(model="gpt-4o-mini", base_url=base, api_key="x")
    for _ in range(2):
        _run(llm, mode, tools=[lookup], max_output_tokens=10,
             text={"format": {"type": "json_object"}},
             tool_choice={"type": "function", "name": "lookup"})
    chats = [body for path, body in zip(hits, hits.bodies) if path.endswith("/chat/completions")]
    assert hits == ["/v1/responses", "/v1/chat/completions", "/v1/chat/completions"]
    for body in chats:
        assert body["max_tokens"] == 10
        assert body["response_format"] == {"type": "json_object"}
        assert body["tool_choice"] == {"type": "function", "function": {"name": "lookup"}}
        assert not {"max_output_tokens", "text"} & set(body)


def test_responses_style_schema_becomes_a_chat_schema():
    llm = LLM(model="gpt-4o-mini", base_url="http://gw.local/v1", max_output_tokens=7)
    schema = {"name": "City", "schema": {"type": "object"}, "strict": True}
    options = {"messages": [], "text": {"format": {"type": "json_schema", **schema}}}
    llm._mark_responses_fallback("http://gw.local/v1")
    chat = llm._build_completion_params(**options)
    assert chat["response_format"] == {"type": "json_schema", "json_schema": schema}
    assert chat["max_tokens"] == 7
    assert not {"max_output_tokens", "text"} & set(chat)


@pytest.mark.parametrize("mode", ["chat", "achat", "iter_stream"])
@pytest.mark.parametrize("retry", [False, True], ids=["answers", "retries"])
def test_error_handling_model_hook_does_not_hide_the_fallback(missing_404, mode, retry):
    """A hook that handles provider errors must not answer for a missing route."""
    from praisonaiagents import Agent
    from praisonaiagents.hooks import ModelResponse, wrap_model_call

    @wrap_model_call
    def guard(request, call_next):
        try:
            return call_next(request)
        except Exception:
            return call_next(request) if retry else ModelResponse(content="unavailable")

    base, hits = missing_404
    agent = Agent(name="a", instructions="x", llm="gpt-4o-mini", base_url=base, api_key="x",
                  hooks=[guard], output="silent")
    for _ in range(2):
        if mode == "chat":
            reply = agent.chat("hi")
        elif mode == "achat":
            reply = asyncio.run(agent.achat("hi"))
        else:
            reply = "".join(agent.iter_stream("hi"))
        assert reply == "hello"
    assert hits == ["/v1/responses", "/v1/chat/completions", "/v1/chat/completions"]
