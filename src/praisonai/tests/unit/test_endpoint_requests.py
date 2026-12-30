"""Requests of the endpoint providers and of `praisonai endpoints invoke`, against a local server."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

SSE = (
    'event: started\ndata: {"run_id": 7}\n\n'
    "data: plain text\n\n"
    "event: no-data\n\n"
    'event: error\ndata: {"message": "from server"}\n\n'
)


@pytest.fixture
def server():
    """Local server: ``replies[path] = (status, body)``; requests are kept in ``seen``."""

    class Handler(BaseHTTPRequestHandler):
        def _reply(self):
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            httpd.seen.append((self.command, self.path, dict(self.headers), json.loads(body) if body else None))
            status, reply = httpd.replies.get(self.path, (404, {"message": "no such path"}))
            data = (reply if isinstance(reply, str) else json.dumps(reply)).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        do_GET = do_POST = _reply

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    httpd.replies, httpd.seen = {}, []
    httpd.url = f"http://127.0.0.1:{httpd.server_port}"
    thread = threading.Thread(target=httpd.serve_forever)
    thread.start()
    yield httpd
    httpd.shutdown()
    thread.join()
    httpd.server_close()


@pytest.mark.parametrize("provider_type, method, path, default_event", [
    ("recipe", "POST", "/v1/recipes/stream", "message"),
    ("a2a", "POST", "/a2a", "message"),
    ("a2u", "GET", "/a2u/events/demo", "event"),
])
def test_invoke_stream(server, provider_type, method, path, default_event):
    from praisonai.endpoints import get_provider

    server.replies[path] = (200, SSE)
    provider = get_provider(provider_type, base_url=server.url, api_key="secret")

    assert list(provider.invoke_stream("demo", {"message": "hi"})) == [
        {"event": "started", "data": {"run_id": 7}},
        {"event": default_event, "data": "plain text"},
        {"event": "error", "data": {"message": "from server"}},
    ]
    [(seen_method, seen_path, headers, body)] = server.seen
    assert (seen_method, seen_path) == (method, path)
    assert headers["Accept"] == "text/event-stream"
    assert headers["X-Api-Key"] == "secret"
    assert headers.get("Content-Type") == ("application/json" if method == "POST" else None)
    if provider_type == "a2a":
        assert body["method"] == "message/stream"
        assert body["params"]["message"]["parts"] == [{"type": "text", "text": "hi"}]
    elif provider_type == "recipe":
        assert body == {"recipe": "demo", "input": {"message": "hi"}, "config": {}}


@pytest.mark.parametrize("provider_type", ["recipe", "a2a", "a2u"])
def test_invoke_stream_failure_is_an_error_event(server, provider_type):
    from praisonai.endpoints import get_provider

    provider = get_provider(provider_type, base_url=server.url)
    assert list(provider.invoke_stream("demo")) == [
        {"event": "error", "data": {"error": "HTTP Error 404: Not Found"}}
    ]


@pytest.mark.parametrize("provider_type, streaming", [
    ("a2a", "sse"), ("a2u", "sse"), ("mcp", "mcp-stream"), ("tools-mcp", "none"), ("agents-api", "none"),
])
def test_list_endpoints_from_discovery(server, provider_type, streaming):
    from praisonai.endpoints import get_provider

    server.replies["/__praisonai__/discovery"] = (200, {"endpoints": [
        {"name": "mine", "provider_type": provider_type, "tags": ["t"]},
        {"name": "other", "provider_type": "recipe"},
    ]})
    [endpoint] = get_provider(provider_type, base_url=server.url).list_endpoints()

    assert (endpoint.name, endpoint.provider_type, endpoint.tags) == ("mine", provider_type, ["t"])
    assert (endpoint.streaming, endpoint.auth_modes) == ([streaming], ["none"])
    assert (endpoint.version, endpoint.input_schema) == ("1.0.0", None)
    assert len(server.seen) == 1


@pytest.mark.parametrize("provider_type", ["recipe", "agents-api", "mcp", "tools-mcp", "a2a", "a2u"])
def test_provider_failures(provider_type):
    from praisonai.endpoints import get_provider

    provider = get_provider(provider_type, base_url="http://127.0.0.1:1")
    result, health = provider.invoke("demo"), provider.health()

    assert (result.ok, result.status) == (False, "error")
    assert result.error.startswith("Connection error: ")
    assert (health.healthy, health.status, health.provider_type) == (False, "unhealthy", provider_type)
    assert health.metadata == {"error": result.error}


def _invoke(capsys, url, *args):
    from praisonai.cli.features.endpoints import EndpointsHandler

    code = EndpointsHandler().handle(["invoke", "demo", "--url", url, *args])
    return code, capsys.readouterr().out


INVOKES = {
    "agents-api": ("/demo", {"response": "R"}, "✓ Endpoint 'demo' invoked successfully\n  Response: R\n"),
    "mcp": ("/mcp/tools/call", {"result": "R"}, "✓ Tool 'demo' invoked successfully\n  Result: R\n"),
    "a2a": ("/a2a", {"result": "R"}, "✓ A2A message sent to 'demo'\n  Result: R\n"),
    "a2u": ("/a2u/subscribe", {"stream_url": "R"}, "✓ Subscribed to A2U stream 'demo'\n  Stream URL: R\n"),
}


@pytest.mark.parametrize("provider_type", INVOKES)
def test_cli_invoke(server, capsys, provider_type):
    path, reply, text = INVOKES[provider_type]
    server.replies[path] = (200, reply)
    args = ("--type", provider_type, "--api-key", "secret")

    assert _invoke(capsys, server.url, *args) == (0, text)
    assert _invoke(capsys, server.url, *args, "--json") == (0, json.dumps(reply, indent=2) + "\n")
    for method, seen_path, headers, _ in server.seen:
        assert (method, seen_path, headers["X-Api-Key"]) == ("POST", path, "secret")


@pytest.mark.parametrize("provider_type", INVOKES)
def test_cli_invoke_failure(server, capsys, provider_type):
    path = INVOKES[provider_type][0]
    server.replies[path] = (500, {"message": "boom"})

    assert _invoke(capsys, server.url, "--type", provider_type) == (8, "Error: boom\n")
    code, out = _invoke(capsys, "http://127.0.0.1:1", "--type", provider_type)
    assert code == 8 and out.startswith("Error: Connection error: ")


def test_cli_stream(server, capsys):
    server.replies["/a2u/events/demo"] = (200, SSE)
    server.replies["/v1/recipes/stream"] = (200, SSE)

    assert _invoke(capsys, server.url, "--type", "a2u", "--stream") == (
        0,
        "Streaming events from 'demo'...\n  [started] {'run_id': 7}\n  [message] plain text\n"
        "  [error] {'message': 'from server'}\n",
    )
    assert _invoke(capsys, server.url, "--type", "recipe", "--stream") == (
        3, "Streaming output...\n  Started: 7\nError: from server\n"
    )
    assert [(method, headers["Content-Type"]) for method, _, headers, _ in server.seen] == [
        ("POST", "application/json"), ("POST", "application/json")
    ]
    code, out = _invoke(capsys, "http://127.0.0.1:1", "--type", "recipe", "--stream")
    assert code == 8 and out.startswith("Streaming output...\nError: <urlopen error ")


def test_cli_dry_run_sends_nothing_that_would_run(server, capsys):
    code, out = _invoke(capsys, server.url, "--type", "agents-api", "--dry-run")
    assert code == 2 and "--dry-run is not supported" in out
    assert server.seen == []
