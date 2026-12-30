"""An agent served with ``launch()`` reports a turn that a limit or a cancel cut as an error on every route.

LiteLLM replies to such a turn with a notice, where the OpenAI-native route raises.
Uses the local server of ``test_turn_time_limit``; nothing leaves the machine.
"""
import pytest

pytest.importorskip("litellm")
pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")

from fastapi.testclient import TestClient  # noqa: E402

from praisonaiagents import AgentTeam, Task  # noqa: E402
from praisonaiagents.agent.server_registry import _server_registry  # noqa: E402

from .test_turn_time_limit import LIMIT, ROUTES, _own_home, make, server  # noqa: E402,F401

NOTICE = "Task interrupted: timeout"
PORT = 1  # only names the shared app; nothing listens


@pytest.fixture
def launched(monkeypatch):
    """``launched(agents)``: a client of the app that ``launch()`` builds, without a running server."""
    from fastapi import FastAPI

    monkeypatch.delenv("PRAISONAI_LAUNCH_AUTH_TOKEN", raising=False)
    app = FastAPI()
    monkeypatch.setattr(_server_registry, "get_or_create_app", lambda *args, **kwargs: (app, False))
    monkeypatch.setattr(_server_registry, "reserve_route", lambda port, path, owner: (path, None))
    monkeypatch.setattr(_server_registry, "register_route", lambda *args: None)
    monkeypatch.setattr(_server_registry, "start_server_if_needed", lambda *args, **kwargs: False)
    monkeypatch.setattr(_server_registry, "keep_alive_at_exit", lambda: None)

    def launch(target):
        target.launch(path="/ask", port=PORT)
        return TestClient(app)
    return launch


def _team(*agents):
    return AgentTeam(agents=list(agents), tasks=[Task(description="t", agent=agents[0])], output="silent")


@pytest.mark.parametrize("entry", ["agent", "member of a team"])
@pytest.mark.parametrize("route", ROUTES)
def test_a_turn_out_of_time_is_an_error(server, launched, route, entry):
    agent = make(server, route)
    client = launched(agent if entry == "agent" else _team(agent))
    url = "/ask" if entry == "agent" else "/ask/t"
    server.mode, agent.max_execution_time = "silent", LIMIT
    answer = client.post(url, json={"query": "go"})
    assert answer.status_code == 500 and "timeout" in answer.json()["error"]

    server.mode, agent.max_execution_time = "ok", None
    assert client.post(url, json={"query": "go"}).json()["response"] == "late"


@pytest.mark.parametrize("route", ROUTES)
def test_the_notice_is_not_the_input_of_the_next_agent(server, launched, monkeypatch, route):
    slow, following = make(server, route), make(server, route)
    asked = []
    monkeypatch.setattr(following, "chat", lambda prompt: asked.append(prompt) or "done")
    client = launched(_team(slow, following))
    server.mode, slow.max_execution_time = "silent", LIMIT
    answer = client.post("/ask", json={"query": "go"}).json()
    assert "timeout" in answer["results"][0]["error"]
    assert (asked, answer["final_response"]) == (["go"], "done")


def test_an_answer_that_reads_like_the_notice_is_an_answer(server, launched, monkeypatch):
    agent = make(server, "litellm")
    monkeypatch.setattr(agent.llm_instance, "get_response", lambda **kwargs: NOTICE)
    assert launched(agent).post("/ask", json={"query": "go"}).json() == {"response": NOTICE}
