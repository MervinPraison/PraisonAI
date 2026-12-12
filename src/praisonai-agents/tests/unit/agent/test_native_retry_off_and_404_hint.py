"""retry=False is one attempt on the built-in client, and a base_url 404 says what to check."""

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from praisonaiagents import Agent

HITS = []


def _server(code, body=b""):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            self.rfile.read(int(self.headers.get("content-length", 0)))
            HITS.append(self.path)
            payload = body or json.dumps({"error": {"message": f"stub {code}", "type": "server_error"}}).encode()
            self.send_response(code)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    HITS.clear()
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-local-fake")
    for name in ("OPENAI_BASE_URL", "OPENAI_API_BASE", "OPENAI_MAX_RETRIES"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENAI_TIMEOUT", "2")
    yield
    from praisonaiagents.context import budgeter
    budgeter._bundled_model_cost.cache_clear()


def test_retry_false_is_one_attempt_on_the_default_route(monkeypatch):
    server, root = _server(500)
    try:
        monkeypatch.setenv("OPENAI_BASE_URL", root + "/v1")  # the env route, no base_url=
        agent = Agent(instructions="x", model="gpt-4o-mini", retry=False, output="silent")
        try:
            agent.start("hi")
        except Exception:
            pass
        assert len(HITS) == 1
    finally:
        server.shutdown()


def test_default_retries_unchanged_without_retry_false(monkeypatch):
    agent = Agent(instructions="x", model="gpt-4o-mini", output="silent")
    assert "max_retries" not in agent._llm_option_kwargs  # SDK keeps its own default


def _start_text(agent):
    try:
        return str(agent.start("hi"))
    except Exception as exc:  # noqa: BLE001 - the message is what is checked
        return str(exc)


def test_base_url_404_on_the_built_in_client_names_what_to_check(monkeypatch):
    server, root = _server(404, b"404 page not found")
    try:
        monkeypatch.setitem(sys.modules, "litellm", None)
        agent = Agent(instructions="x", model="llama3", base_url=root, retry=False, output="silent")
        text = _start_text(agent) + str(getattr(agent, "_last_error", ""))
        assert "/v1" in text and "praisonaiagents[llm]" in text
    finally:
        server.shutdown()


def test_other_errors_get_no_hint(monkeypatch):
    server, root = _server(500)
    try:
        monkeypatch.setitem(sys.modules, "litellm", None)
        agent = Agent(instructions="x", model="llama3", base_url=root + "/v1", retry=False, output="silent")
        text = _start_text(agent) + str(getattr(agent, "_last_error", ""))
        assert "praisonaiagents[llm]" not in text
    finally:
        server.shutdown()
