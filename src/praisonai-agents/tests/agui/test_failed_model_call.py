"""A failed model call ends an AG-UI run with RUN_ERROR, not with RUN_FINISHED."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from praisonaiagents import Agent, AgentTeam, Task
from praisonaiagents.ui.agui import AGUI

pytest.importorskip("fastapi")
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


class _SyncOnlyAgent(Agent):
    @property
    def achat(self):
        raise AttributeError("achat")


@pytest.fixture
def refusing_model(monkeypatch):
    """A local model server that refuses every key."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            body = json.dumps({"error": {"message": "bad key at host-7", "code": "invalid_api_key"}}).encode()
            self.send_response(401)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    monkeypatch.setenv("OPENAI_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
    yield
    server.shutdown()
    server.server_close()


def _post(agui):
    app = FastAPI()
    app.include_router(agui.get_router())
    body = {"threadId": "t1", "runId": "r1", "messages": [{"id": "m1", "role": "user", "content": "hi"}]}
    text = TestClient(app).post("/agui", json=body).text
    return text, [json.loads(line[len("data: "):])["type"] for line in text.splitlines() if line]


@pytest.mark.parametrize("agent_class", [Agent, _SyncOnlyAgent])
def test_a_refused_model_call_of_an_agent_is_a_run_error(refusing_model, agent_class):
    text, types = _post(AGUI(agent=agent_class(name="a", instructions="x", llm="gpt-4o-mini")))
    assert types[-1] == "RUN_ERROR" and "RUN_FINISHED" not in types
    assert "host-7" not in text


def test_a_refused_model_call_of_a_team_is_a_run_error(refusing_model):
    agent = Agent(name="a", instructions="x", llm="gpt-4o-mini")
    task = Task(description="d", expected_output="e", agent=agent, max_retries=0)
    text, types = _post(AGUI(agents=AgentTeam(agents=[agent], tasks=[task])))
    assert types[-1] == "RUN_ERROR" and "RUN_FINISHED" not in types
    assert "host-7" not in text
