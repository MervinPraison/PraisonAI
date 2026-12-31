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
def refusing_model(monkeypatch, tmp_path):
    """A local model server that refuses every key, but not an agent that always answers."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            answers = b"You always answer" in self.rfile.read(int(self.headers.get("Content-Length", 0)))
            body = json.dumps({
                "id": "x", "object": "chat.completion", "created": 1, "model": "gpt-4o-mini",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "all done"}, "finish_reason": "stop"}],
            } if answers else {"error": {"message": "bad key at host-7", "code": "invalid_api_key"}}).encode()
            self.send_response(200 if answers else 401)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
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


def test_a_team_that_goes_on_after_a_failed_task_finishes(refusing_model):
    first, last = (Agent(name=name, instructions=name, llm="gpt-4o-mini") for name in ("x", "You always answer"))
    tasks = [Task(name="t1", description="d", agent=first, max_retries=0, on_error="continue"),
             Task(name="t2", description="d", agent=last)]
    text, types = _post(AGUI(agents=AgentTeam(agents=[first, last], tasks=tasks)))
    assert types[-1] == "RUN_FINISHED" and "all done" in text


def test_a_turn_without_an_answer_and_without_an_error_finishes(refusing_model, monkeypatch):
    agent = Agent(name="a", instructions="x", llm="gpt-4o-mini")

    async def nothing(*args, **kwargs):
        return None

    monkeypatch.setattr(agent, "achat", nothing)
    assert _post(AGUI(agent=agent))[1][-1] == "RUN_FINISHED"


def test_a_refused_model_call_of_a_team_is_a_run_error(refusing_model):
    agent = Agent(name="a", instructions="x", llm="gpt-4o-mini")
    task = Task(description="d", expected_output="e", agent=agent, max_retries=0)
    text, types = _post(AGUI(agents=AgentTeam(agents=[agent], tasks=[task])))
    assert types[-1] == "RUN_ERROR" and "RUN_FINISHED" not in types
    assert "host-7" not in text


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
def test_custom_team_with_scalar_status_finishes(use_async):
    class SyncTeam:
        def start(self, _prompt):
            return {"output": "all done", "task_status": "completed"}

    class AsyncTeam:
        async def astart(self, _prompt):
            return {"output": "all done", "task_status": "completed"}

    text, types = _post(AGUI(agents=AsyncTeam() if use_async else SyncTeam()))
    assert types[-1] == "RUN_FINISHED" and "RUN_ERROR" not in types
    assert "all done" in text


def test_agent_flushes_state_snapshot_before_run_error_on_exception():
    from praisonaiagents.tools.injected import get_host_metadata

    agent = Agent(name="a", instructions="x", llm="gpt-4o-mini")

    async def mutate_and_raise(*_args, **_kwargs):
        get_host_metadata()["state"]["progress"] = "partial"
        raise RuntimeError("boom")

    agent.achat = mutate_and_raise
    text, types = _post(AGUI(agent=agent))
    assert "STATE_SNAPSHOT" in types and types[-1] == "RUN_ERROR"
    assert types.index("STATE_SNAPSHOT") < types.index("RUN_ERROR")
    assert '"progress":"partial"' in text.replace(" ", "")


def test_agent_flushes_state_snapshot_before_stream_error_event():
    from praisonaiagents.streaming.events import StreamEvent, StreamEventType
    from praisonaiagents.tools.injected import get_host_metadata

    agent = Agent(name="a", instructions="x", llm="gpt-4o-mini")

    async def mutate_and_emit_error(*_args, **_kwargs):
        get_host_metadata()["state"]["progress"] = "before-stream-err"
        agent.stream_emitter.emit(StreamEvent(type=StreamEventType.ERROR, error="stream-boom"))
        return None

    agent.achat = mutate_and_emit_error
    text, types = _post(AGUI(agent=agent))
    assert "STATE_SNAPSHOT" in types and types[-1] == "RUN_ERROR"
    assert types.index("STATE_SNAPSHOT") < types.index("RUN_ERROR")
    assert '"progress":"before-stream-err"' in text.replace(" ", "")


@pytest.mark.parametrize("mode", ["failed_summary", "exception"])
def test_team_flushes_state_snapshot_before_run_error(mode):
    from praisonaiagents.tools.injected import get_host_metadata

    class Team:
        def start(self, _prompt):
            get_host_metadata()["state"]["step"] = mode
            if mode == "exception":
                raise RuntimeError("team-boom")
            return {"task_status": {"t1": "failed"}, "task_errors": "task-boom"}

    text, types = _post(AGUI(agents=Team()))
    assert "STATE_SNAPSHOT" in types and types[-1] == "RUN_ERROR"
    assert types.index("STATE_SNAPSHOT") < types.index("RUN_ERROR")
    assert f'"step":"{mode}"' in text.replace(" ", "")
