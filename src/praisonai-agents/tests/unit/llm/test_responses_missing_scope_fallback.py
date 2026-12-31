"""An API key can be allowed on Chat Completions but not on Responses.

OpenAI then answers /v1/responses with "Missing scopes: api.responses.write", and
the agent must answer through Chat Completions. A wrong key is refused on both
endpoints, so it is sent once.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from praisonaiagents import Agent
from praisonaiagents.llm.openai_client import OpenAIClient, _responses_error_should_fallback

MODEL = "gpt-4o-mini"
MESSAGES = [{"role": "user", "content": "hi"}]
SCOPE = (
    "You have insufficient permissions for this operation. Missing scopes: api.responses.write. "
    "Check that you have the correct role in your organization (Reader, Writer, Owner) and project "
    "(Member, Owner), and if you're using a restricted API key, that it has the necessary scopes."
)
BAD_KEY = "Incorrect API key provided: sk-test. You can find your API key at https://platform.openai.com."
COMPLETION = {
    "id": "c1", "object": "chat.completion", "created": 1, "model": MODEL,
    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}
CHUNK = {
    "id": "c1", "object": "chat.completion.chunk", "created": 1, "model": MODEL,
    "choices": [{"index": 0, "finish_reason": "stop", "delta": {"role": "assistant", "content": "ok"}}],
}


def _body(message, code=None):
    return {"error": {"message": message, "type": "invalid_request_error", "param": None, "code": code}}


@pytest.fixture
def server(monkeypatch):
    """Refuses /v1/responses with ``server.refusal`` and answers Chat Completions."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["content-length"])))
            endpoint = self.path.rsplit("/", 1)[-1]
            httpd.calls.append(endpoint)
            status, body = httpd.refusal if endpoint == "responses" else (200, COMPLETION)
            kind, data = "application/json", json.dumps(body).encode()
            if status == 200 and request.get("stream"):
                kind = "text/event-stream"
                data = b"data: " + json.dumps(CHUNK).encode() + b"\n\ndata: [DONE]\n\n"
            self.send_response(status)
            self.send_header("content-type", kind)
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.calls, httpd.refusal = [], None
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_BASE_URL", f"http://127.0.0.1:{httpd.server_port}/v1")
    # A custom base URL normally goes straight to Chat Completions.
    monkeypatch.setattr(OpenAIClient, "_use_responses_api", lambda self, model: True)
    yield httpd
    httpd.shutdown()
    httpd.server_close()
    thread.join(5)


async def _call(mode):
    if mode in ("chat", "achat"):
        agent = Agent(instructions="x", llm=MODEL, output="silent")
        return agent.chat("hi") if mode == "chat" else await agent.achat("hi")
    client = OpenAIClient()
    if mode == "stream":
        response = client.process_stream_response(MESSAGES, MODEL)
    elif mode == "astream":
        response = await client.process_stream_response_async(MESSAGES, MODEL)
    elif mode == "create":
        response = client.create_completion(MESSAGES, model=MODEL)
    else:
        response = await client.acreate_completion(MESSAGES, model=MODEL)
    return response and response.choices[0].message.content


@pytest.mark.asyncio
@pytest.mark.parametrize("native", ["0", "1"])
@pytest.mark.parametrize("mode", ["chat", "achat", "create", "acreate", "stream", "astream"])
@pytest.mark.parametrize("status,code", [(401, None), (401, "missing_scope"), (403, "missing_scope")])
async def test_missing_scope_answers_through_chat_completions(server, monkeypatch, native, mode, status, code):
    monkeypatch.setenv("PRAISONAI_NATIVE", native)
    server.refusal = (status, _body(SCOPE, code))
    assert await _call(mode) == "ok"
    assert server.calls == ["responses", "completions"]


@pytest.mark.asyncio
@pytest.mark.parametrize("native", ["0", "1"])
@pytest.mark.parametrize("mode", ["chat", "achat", "stream", "astream"])
async def test_wrong_key_is_sent_once(server, monkeypatch, native, mode):
    monkeypatch.setenv("PRAISONAI_NATIVE", native)
    server.refusal = (401, _body(BAD_KEY, "invalid_api_key"))
    assert await _call(mode) is None
    assert server.calls == ["responses"]


@pytest.mark.asyncio
@pytest.mark.parametrize("native", ["0", "1"])
@pytest.mark.parametrize("mode", ["create", "acreate", "stream", "astream"])
async def test_unsupported_endpoint_still_falls_back(server, monkeypatch, native, mode):
    monkeypatch.setenv("PRAISONAI_NATIVE", native)
    server.refusal = (404, _body("Invalid URL (POST /v1/responses)"))
    assert await _call(mode) == "ok"
    assert server.calls == ["responses", "completions"]


@pytest.mark.parametrize("message,code,status,expected", [
    (SCOPE, None, 401, True),
    (SCOPE, "missing_scope", 401, True),
    # Text only, as a wrapper that drops the SDK's fields leaves it.
    (f"Error code: 401 - {_body(SCOPE)}", None, None, True),
    ("Refused", "missing_scope", 403, True),
    (BAD_KEY, "invalid_api_key", 401, False),
    (BAD_KEY, None, 401, False),
    ("Your request IP is not authorized", None, 401, False),
    ("Country, region, or territory not supported", "unsupported_country_region_territory", 403, False),
    ("Project `p` does not have access to model `m`", "model_not_found", 403, False),
    ("You have no credits remaining.", "insufficient_quota", 429, False),
])
def test_only_a_permission_refusal_falls_back(message, code, status, expected):
    error = RuntimeError(message)
    error.code, error.status_code = code, status
    assert _responses_error_should_fallback(error) is expected
