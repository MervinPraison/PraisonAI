import threading

import pytest

from praisonaiagents import Agent, Agents, Task


class Model:
    model = "mine"

    def get_response(self, *args, **kwargs):
        return "x"


def _copy(agent):
    from praisonaiagents.ui._conversations import Conversations

    class Server:
        agents = None

    server = Server()
    server.agent = agent
    return Conversations(server).get("c1")


def test_a_copy_keeps_the_model_settings():
    agent = Agent(name="a", instructions="i", llm={"model": "gpt-6-luna", "base_url": "http://h/v1",
                                                   "api_key": "k", "temperature": 0.1})
    assert _copy(agent)._llm_init_params == agent._llm_init_params
    assert agent._llm_init_params["base_url"] == "http://h/v1"


def test_a_copy_keeps_a_model_object():
    model = Model()
    copy = _copy(Agent(name="a", instructions="i", llm=model))
    assert copy._llm_instance is model and copy._using_custom_llm


def test_a_copy_counts_its_usage_and_the_shared_total():
    agent = Agent(name="a", instructions="i")
    copy = _copy(agent)
    copy._record_llm_usage(10, 2, 0.25)
    assert (copy.total_cost, agent.total_cost) == (0.25, 0.25)


def test_a_turn_cancelled_while_it_waits_is_not_run():
    from praisonaiagents.ui._conversations import _TeamConversation

    ran = []

    class Team:
        def start(self, content):
            ran.append(content)
            return content

    conversation = _TeamConversation(Team(), threading.Lock())
    assert conversation.start("a", wanted=lambda: False) is None
    assert conversation.start("b") == "b" and ran == ["b"]


def test_a_team_keeps_the_history_of_a_stored_member_and_of_an_agent_a_task_kept(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    stored = Agent(name="stored", instructions="i", memory={"session_id": "s1"})
    task = Task(description="d", agent=stored)
    team = Agents(agents=[stored], tasks=[task])
    histories = {}
    with team._conversation_histories(histories):
        assert id(stored) not in histories
        made = Agent(name="made", instructions="i")
        task.agent = made
        histories[id(made)] = object()
    assert id(made) in histories


def test_an_allowed_page_may_read_a_refusal_and_preflight_a2a():
    FastAPI = pytest.importorskip("fastapi").FastAPI
    from fastapi.testclient import TestClient

    from praisonaiagents.ui.a2a import A2A

    a2a = A2A(agent=Agent(name="a", instructions="i"), auth_token="secret",
              allowed_origins=["https://app.example"])
    app = FastAPI()
    app.include_router(a2a.get_router())
    client = TestClient(app)
    origin = {"origin": "https://app.example"}
    before = client.options("/a2a", headers=origin)
    assert before.status_code == 204
    assert "a2a-version" in before.headers["access-control-allow-headers"]
    refused = client.post("/a2a", headers=origin, json={})
    assert refused.status_code == 401
    assert refused.headers["access-control-allow-origin"] == "https://app.example"
    served = client.post("/a2a", headers={**origin, "authorization": "Bearer secret"},
                         json={"jsonrpc": "2.0", "id": 1, "method": "tasks/get", "params": {"id": "none"}})
    assert served.headers["access-control-allow-origin"] == "https://app.example"


def test_copy_warns_on_closure_chat_override_and_rebinds_bound_method(caplog):
    import logging
    import types

    # 1. Plain function / closure override warns via module logger
    agent = Agent(name="warn-agent", instructions="i")
    agent.chat = lambda prompt, **kw: f"closed:{prompt}"
    with caplog.at_level(logging.WARNING, logger="praisonaiagents.ui._conversations"):
        copy = _copy(agent)
    assert copy.chat("hi") == "closed:hi"
    assert "warn-agent" in caplog.text and "chat" in caplog.text

    # 2. Bound method on agent is rebound to the copy so self is the per-conversation copy
    caplog.clear()
    agent2 = Agent(name="rebind-agent", instructions="i")

    def custom_chat(self, prompt, **kw):
        return self

    agent2.chat = types.MethodType(custom_chat, agent2)
    with caplog.at_level(logging.WARNING, logger="praisonaiagents.ui._conversations"):
        copy2 = _copy(agent2)
    assert isinstance(copy2.chat, types.MethodType)
    assert copy2.chat.__self__ is copy2
    assert copy2.chat("hi") is copy2
    assert caplog.text == ""
