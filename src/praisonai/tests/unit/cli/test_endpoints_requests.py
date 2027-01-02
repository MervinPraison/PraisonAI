"""``praisonai endpoints``: what the client really sends to the server."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from typer.testing import CliRunner

from praisonai.cli.features.endpoints import EndpointsHandler
from praisonai_code.cli.commands.endpoints import app

KEY = "a-key"


@pytest.fixture
def server(monkeypatch):
    """A server that wants a key and offers one event stream, for GET only.

    ``replies[path] = (status, body)`` overrides what a path answers.
    """
    monkeypatch.delenv("PRAISONAI_ENDPOINTS_API_KEY", raising=False)
    replies = {
        "/__praisonai__/discovery": (200, {
            "schema_version": "1.0.0",
            "providers": [{"type": "a2u"}],
            "endpoints": [{"name": "news", "provider_type": "a2u"}],
        }),
        "/health": (200, {"status": "healthy"}),
        "/a2u/events/news": (200, 'event: tick\ndata: {"n": 1}\n\n'),
    }

    class _Handler(BaseHTTPRequestHandler):
        def _answer(self):
            httpd.seen.append((self.command, self.path))
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if self.headers.get("X-API-Key") != KEY:
                status, body = httpd.refusal, {"message": "no key"}
            elif self.path.startswith("/a2u/events/") and self.command != "GET":
                status, body = 405, {"message": "Method Not Allowed"}
            else:
                status, body = replies.get(self.path, (404, {"message": "not found"}))
            data = (body if isinstance(body, str) else json.dumps(body)).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        do_GET = do_POST = _answer

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), _Handler)
    httpd.replies, httpd.seen, httpd.refusal = replies, [], 401
    httpd.url = f"http://127.0.0.1:{httpd.server_port}"
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield httpd
    httpd.shutdown()
    httpd.server_close()
    thread.join()


READING = [
    ["list", "--format", "json"],
    ["describe", "news"],
    ["health", "--format", "json"],
    ["discovery"],
]


def test_a2u_stream_uses_get_and_finds_the_type_with_the_key(server, capsys):
    args = ["invoke", "news", "--stream", "--json", "--url", server.url, "--api-key", KEY]

    assert EndpointsHandler().handle(args) == 0
    assert '{"event": "tick", "data": {"n": 1}}' in capsys.readouterr().out
    assert server.seen[-1] == ("GET", "/a2u/events/news")


@pytest.mark.parametrize("command", READING, ids=lambda command: command[0])
def test_every_reading_command_sends_the_key(server, command, capsys):
    assert EndpointsHandler().handle([*command, "--url", server.url, "--api-key", KEY]) == 0
    assert "a2u" in capsys.readouterr().out


@pytest.mark.parametrize("command", READING, ids=lambda command: command[0])
def test_the_registered_command_accepts_and_sends_the_key(server, command):
    result = CliRunner().invoke(app, [*command, "--url", server.url, "--api-key", KEY])

    assert result.exit_code == 0, result.output
    assert "a2u" in result.output


def test_types_accepts_the_global_key():
    result = CliRunner().invoke(app, ["types", "--api-key", KEY])

    assert result.exit_code == 0, result.output


def test_the_test_command_sends_the_key(server, monkeypatch):
    monkeypatch.setenv("PRAISONAI_ENDPOINTS_URL", server.url)
    server.replies["/a2u/subscribe"] = (200, {"stream_url": "/a2u/events/news"})

    result = CliRunner().invoke(app, ["test", "news", "--api-key", KEY])

    assert result.exit_code == 0, result.output
    assert server.seen[-1] == ("POST", "/a2u/subscribe")


@pytest.mark.parametrize("status", [401, 403])
@pytest.mark.parametrize(
    "options",
    [[], ["--schema"], ["--type", "recipe"], ["--type", "agents-api"]],
    ids=["any-type", "schema", "recipe", "agents-api"],
)
def test_describe_invents_nothing_when_the_server_refuses(server, status, options, capsys):
    server.refusal = status

    code = EndpointsHandler().handle(["describe", "news", "--url", server.url, *options])

    out = capsys.readouterr().out
    assert code == EndpointsHandler.EXIT_AUTH_ERROR
    assert "Authentication required" in out
    assert "Agent endpoint" not in out


def test_describe_still_assumes_an_agent_on_a_server_without_discovery(server, capsys):
    server.replies.clear()

    args = ["describe", "helper", "--url", server.url, "--api-key", KEY]

    assert EndpointsHandler().handle(args) == 0
    assert json.loads(capsys.readouterr().out)["provider_type"] == "agents-api"


def test_openai_compat_is_a_built_in_type(capsys):
    assert EndpointsHandler().handle(["types", "--format", "json"]) == 0

    types = {row["type"]: row for row in json.loads(capsys.readouterr().out)}
    assert types["openai-compat"]["description"] == "OpenAI-compatible HTTP API"
