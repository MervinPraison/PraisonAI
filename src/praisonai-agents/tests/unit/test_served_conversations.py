"""Each conversation of the A2A and AG-UI servers has a history of its own."""
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

pytest.importorskip("litellm")
pytest.importorskip("fastapi")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from praisonaiagents import Agent, AgentTeam, MemoryConfig, Task  # noqa: E402
from praisonaiagents.config.feature_configs import ExecutionConfig  # noqa: E402
from praisonaiagents.ui import _conversations  # noqa: E402
from praisonaiagents.ui.a2a import A2A  # noqa: E402
from praisonaiagents.ui.agui import AGUI  # noqa: E402

from .agent.test_turn_time_limit import _own_home, server  # noqa: E402,F401

WAYS = ("a2a-send", "a2a-background", "a2a-stream", "agui")


def make(**kw):
    return Agent(name="t", instructions="x", llm="gpt-4o-mini", output="silent", **kw)


def team(**kw):
    first, second = make(**kw), Agent(name="u", instructions="y", llm="gpt-4o-mini", output="silent")
    tasks = [Task(name="one", description="Answer.", agent=first), Task(name="two", description="Sum up.", agent=second)]
    return AgentTeam(agents=[first, second], tasks=tasks, output="silent")


def client_of(kind, way, **options):
    source = {"agent": make()} if kind == "agent" else {"agents": team()}
    return serve((AGUI if way == "agui" else A2A)(**source, **options))


def serve(ui):
    app = FastAPI()
    app.include_router(ui.get_router())
    return TestClient(app)


def rpc(client, method, params, **headers):
    return client.post("/a2a", json={"jsonrpc": "2.0", "id": "1", "method": method, "params": params}, headers=headers)


def say(client, way, conversation, text):
    if way == "agui":
        reply = client.post("/agui", json={
            "threadId": conversation, "runId": "r", "state": {}, "tools": [], "context": [], "forwardedProps": {},
            "messages": [{"id": "1", "role": "user", "content": text}]})
        assert "RUN_FINISHED" in reply.text, reply.text
        return
    message = {"messageId": "m", "role": "user", "contextId": conversation, "parts": [{"text": text}]}
    method = "message/stream" if way == "a2a-stream" else "message/send"
    reply = rpc(client, method, {
        "message": message, "configuration": {"returnImmediately": way == "a2a-background"}})
    if way == "a2a-background":
        task = reply.json()["result"]["id"]
        for _ in range(500):
            state = rpc(client, "tasks/get", {"id": task}).json()["result"]["status"]["state"]
            if state == "completed":
                return
            threading.Event().wait(0.01)
        raise AssertionError(state)
    assert "completed" in reply.text, reply.text


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("kind", ["agent", "team"])
def test_one_after_the_other(server, kind, way):
    with client_of(kind, way) as client:
        say(client, way, "a", "ALICE")
        say(client, way, "b", "BOB")
        assert server.bodies and not [b for b in server.bodies if "ALICE" in b and "BOB" in b]
        server.bodies.clear()
        say(client, way, "a", "AGAIN")
    assert "ALICE" in server.bodies[0] and "BOB" not in "".join(server.bodies)


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("kind", ["agent", "team"])
def test_at_once(server, kind, way):
    names = ["ALICE", "BOB", "CAROL", "DAVE"]
    with client_of(kind, way) as client, ThreadPoolExecutor(4) as pool:
        for turn in range(2):
            list(pool.map(lambda name: say(client, way, name.lower(), f"{name} {turn}"), names))
    assert len(server.bodies) == 4 * 2 * (1 if kind == "agent" else 2)
    for body in server.bodies:
        assert sum(name in body for name in names) == 1


@pytest.mark.parametrize("way", ["a2a-send", "agui"])
def test_stored_sessions_and_memory_stay_apart(server, way):
    def start():
        agent = make(memory=MemoryConfig(session_id="shop", auto_save="shop"))
        return serve((AGUI if way == "agui" else A2A)(agent=agent))

    with start() as client:
        say(client, way, "a", "ALICE")
        say(client, way, "b", "BOB")
    server.bodies.clear()
    with start() as client:  # the server was started again
        say(client, way, "a", "AGAIN")
        say(client, way, "c", "CAROL")
    assert "ALICE" in server.bodies[0] and "BOB" not in server.bodies[0]
    assert "ALICE" not in server.bodies[1] and "BOB" not in server.bodies[1]


def test_what_an_agent_remembers_stays_in_the_conversation(server):
    agent = make(memory=True)
    a2a = A2A(agent=agent)
    with serve(a2a) as client:
        say(client, "a2a-send", "a", "ALICE")
        a2a._conversations.get("a").store_memory("the user is ALICE", memory_type="long_term")
        say(client, "a2a-send", "b", "who is the user")
        assert "ALICE" not in server.bodies[-1]


def test_a_copy_keeps_the_settings_of_its_agent(server):
    agent = make(web=True, execution=ExecutionConfig(max_budget=1.0))  # web fetch is off for this model
    agent.max_execution_time, seen = 7, []
    agent.stream_emitter.add_callback(seen.append)
    copy = A2A(agent=agent)._conversations.get("a")
    assert copy is not agent and copy.max_execution_time == 7
    assert [t.__name__ for t in copy.tools] == [t.__name__ for t in agent.tools]
    copy._record_llm_usage(5, 5, 0.25)
    assert agent._budget_cost() == copy._budget_cost() == 0.25


def test_the_conversations_kept_are_limited(monkeypatch):
    monkeypatch.setattr(_conversations, "_MAX_CONVERSATIONS", 2)
    kept = A2A(agent=make())._conversations
    first = kept.get("a")
    kept.get("b")
    assert kept.get("a") is first  # used again: "b" is the oldest now
    kept.get("c")
    assert kept.get("a") is first and len(kept._kept) == 2


def test_a_shared_backend_is_named(caplog):
    agent = make()
    agent.backend = object()
    assert A2A(agent=agent)._conversations.get("a") is agent
    assert "one conversation" in caplog.text


@pytest.mark.parametrize("method", ["tasks/list", "ListTasks"])
def test_tasks_of_other_contexts_need_the_token(server, method):
    with client_of("agent", "a2a-send") as client:
        say(client, "a2a-send", "a", "ALICE")
        assert rpc(client, method, {}).json()["error"]["code"] == -32602
        other = rpc(client, method, {"contextId": "b"}).json()
        assert "result" in other and "ALICE" not in str(other)
        assert "ALICE" in str(rpc(client, method, {"contextId": "a"}).json()["result"])
    with client_of("agent", "a2a-send", auth_token="secret") as client:
        assert "result" in rpc(client, method, {}, Authorization="Bearer secret").json()


@pytest.mark.parametrize("way", ["a2a-send", "agui"])
def test_who_may_call(server, way):
    path = "/agui" if way == "agui" else "/a2a"

    def status(client, **headers):
        return client.post(path, json={}, headers=headers).status_code

    ok = 422 if way == "agui" else 200  # past the check, the empty request is refused
    client = client_of("agent", way)
    assert status(client) == status(client, Origin="http://localhost:3000") == ok
    assert status(client, Origin="http://testserver") == ok  # a page of the server itself
    assert status(client, Origin="https://other.example") == status(client, Origin="null") == 403
    client = client_of("agent", way, allowed_origins=["https://app.example/"])
    assert status(client, Origin="https://app.example") == ok
    assert status(client, Origin="https://app.example.other.example") == 403
    client = client_of("agent", way, auth_token="secret")
    assert status(client) == status(client, Authorization="Bearer wrong") == 401
    assert status(client, Authorization="Bearer secret", Origin="https://other.example") == ok
    assert not server.bodies


def test_the_browser_is_told_which_pages_may_read(server):
    client = client_of("agent", "agui", allowed_origins=["https://app.example"])
    for origin, answer in (("https://app.example", "https://app.example"), ("https://other.example", None)):
        reply = client.options("/agui", headers={"Origin": origin, "Access-Control-Request-Method": "POST"})
        assert reply.headers.get("access-control-allow-origin") == answer


def test_an_open_router_on_the_network_is_named_once(server, caplog):
    for base, named in (("http://127.0.0.1:8000", 0), ("http://192.0.2.7:8000", 1)):
        caplog.clear()
        client = client_of("agent", "agui")
        client.base_url = base
        for _ in range(2):
            client.post("/agui", json={})
        assert caplog.text.count("without auth_token") == named
