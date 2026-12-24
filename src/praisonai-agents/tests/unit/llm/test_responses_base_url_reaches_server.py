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
                body = json.dumps({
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
    assert llm._responses_fallback_marked(base)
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


def test_chat_fallback_keeps_schema_passthrough_and_reasoning():
    """json_object, copied kwargs, and reasoning survive the chat translation."""
    llm = LLM(model="gpt-5", base_url="http://gw.local/v1")
    params = llm._build_responses_params(
        [{"role": "user", "content": "hi"}],
        response_format={"type": "json_object"},
        stop=["END"],
        seed=3,
        extra_body={"keep": True},
        reasoning_effort="low",
    )
    params["stream"] = True
    chat = llm._chat_params_from_responses(params)
    assert chat["response_format"] == {"type": "json_object"}
    assert chat["stop"] == ["END"]
    assert chat["seed"] == 3
    assert chat["extra_body"] == {"keep": True}
    assert chat["reasoning_effort"] == "low"
    assert "stream" not in chat
    assert "text" not in chat
    assert "reasoning" not in chat
    assert "input" not in chat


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


def test_missing_responses_cache_is_scoped_to_one_route():
    llm = LLM(model="gpt-4o-mini", base_url="https://example.invalid/legacy/v1")
    llm._mark_responses_fallback("https://example.invalid/legacy/v1/")
    assert llm._responses_fallback_marked("https://example.invalid:443/legacy/v1")
    assert not llm._responses_fallback_marked("https://example.invalid/modern/v1")
    assert not llm._responses_fallback_marked("http://example.invalid/legacy/v1")


@pytest.mark.parametrize("finish_reason,expected", [
    ("length", "max_output_tokens"), ("content_filter", "content_filter"),
])
def test_chat_fallback_preserves_incomplete_reason(finish_reason, expected):
    llm = LLM(model="gpt-4o-mini")
    response = llm._as_responses_response({
        "choices": [{"message": {"content": "partial"}, "finish_reason": finish_reason}],
    })
    assert response["status"] == "incomplete"
    assert response["incomplete_details"] == {"reason": expected}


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


def test_stream_selected_before_the_mark_still_falls_back(missing_404):
    base, hits = missing_404
    llm = LLM(model="gpt-4o-mini", base_url=base, api_key="x")
    params = llm._build_responses_params([{"role": "user", "content": "hi"}])
    llm._mark_responses_fallback(base)
    text, _calls, _response = llm._stream_responses_api(dict(params))
    assert text == "hello"
    text, _calls, _response = asyncio.run(llm._stream_responses_api_async(dict(params)))
    assert text == "hello"
    assert hits == ["/v1/chat/completions"] * 2


def test_chat_fallback_keeps_image_detail_and_files():
    content = [
        {"type": "image_url", "image_url": {"url": "https://example.invalid/a.png", "detail": "high"}},
        {"type": "file", "file": {"filename": "a.pdf", "file_data": "data:application/pdf;base64,AA=="}},
    ]
    llm = LLM(model="gpt-4o-mini")
    params = llm._build_responses_params([{"role": "user", "content": content}])
    assert [part["type"] for part in params["input"][0]["content"]] == ["input_image", "input_file"]
    assert llm._chat_params_from_responses(params)["messages"][0]["content"] == content


def test_chat_fallback_keeps_token_details():
    llm = LLM(model="gpt-4o-mini")
    usage = llm._as_responses_response({"choices": [], "usage": {
        "prompt_tokens": 10, "completion_tokens": 5,
        "prompt_tokens_details": {"cached_tokens": 4},
        "completion_tokens_details": {"reasoning_tokens": 3},
    }})["usage"]
    assert usage["prompt_tokens_details"] == {"cached_tokens": 4}
    assert usage["completion_tokens_details"] == {"reasoning_tokens": 3}


def test_fallback_log_leaves_out_url_credentials(caplog):
    llm = LLM(model="gpt-4o-mini")
    with caplog.at_level("INFO", logger="praisonaiagents.llm.llm"):
        llm._mark_responses_fallback("https://user:hunter2@gw.invalid/v1?key=hunter3", 404)
    assert "gw.invalid" in caplog.text
    assert "hunter" not in caplog.text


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


def test_plain_text_and_reasoning_overrides_survive_on_every_chat_turn(missing_404):
    base, hits = missing_404
    llm = LLM(model="gpt-5", base_url=base, api_key="x", response_format={"type": "json_object"})
    for _ in range(2):
        _run(llm, "sync", text={"format": {"type": "text"}}, reasoning={"effort": "low"})
    assert hits == ["/v1/responses", "/v1/chat/completions", "/v1/chat/completions"]
    for body in hits.bodies[1:]:
        assert body["reasoning_effort"] == "low"
        assert not {"response_format", "reasoning", "text"} & set(body)


@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_model_hooks_see_the_fallback_reply(missing_404, mode):
    """One request to the caller, even when the first turn takes two on the wire."""
    from praisonaiagents import Agent
    from praisonaiagents.hooks import after_model, before_model

    asked = []

    @before_model
    def redact(request):
        asked.append(request)
        for message in request.messages:
            message["content"] = message["content"].replace("s3cret", "[redacted]")
        return request

    @after_model
    def shout(response):
        response.content = response.content.upper()
        return response

    base, hits = missing_404
    agent = Agent(instructions="x", llm={"model": "gpt-4o-mini", "base_url": base, "api_key": "x"},
                  hooks=[redact, shout], output="silent")
    for turn in (1, 2):
        prompt = "my key is s3cret"
        answer = agent.chat(prompt) if mode == "chat" else asyncio.run(agent.achat(prompt))
        assert answer == "HELLO"
        assert len(asked) == turn
    assert hits == ["/v1/responses", "/v1/chat/completions", "/v1/chat/completions"]
    assert "s3cret" not in str(hits.bodies)
