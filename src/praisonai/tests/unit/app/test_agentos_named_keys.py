"""AgentOS: several named API keys, each optionally limited to some agents, teams and flows."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from praisonai.app import AgentOS

SINGLE = "single-key-value"
FULL = "full-key-value"
LIMITED = "limited-key-value"
FLOWS = "flows-key-value"
KEYS = {
    FULL: {"name": "ops"},
    LIMITED: {"name": "crm", "agents": ["support"], "teams": ["desk"]},
    FLOWS: {"name": "etl", "flows": ["nightly"]},
}
NOT_ALLOWED = {"detail": "Not allowed for this API key"}


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.delenv("PRAISONAI_AGENTOS_API_KEY", raising=False)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


def _agent(name):
    return SimpleNamespace(name=name, chat=lambda message: f"{name}:{message}")


def _runner(name):
    return SimpleNamespace(name=name, run=lambda message: f"{name}:{message}")


def _app(**kwargs):
    # "billing" comes first, so it is the default agent of a key without limits.
    app = AgentOS(
        agents=[_agent("billing"), _agent("support")],
        teams=[_runner("desk"), _runner("board")],
        flows=[_runner("nightly"), _runner("weekly")],
        **kwargs,
    )
    app.run_ledger = SimpleNamespace(
        list_all=lambda limit: [], get=lambda run_id: SimpleNamespace(run_id=run_id),
    )
    app.session_store = SimpleNamespace(
        recent=lambda limit: [], get_chat_history=lambda session_id, limit: ["hi"],
    )
    return app


@pytest.fixture
def client():
    return TestClient(_app(api_key=SINGLE, api_keys=KEYS).get_app())


def _auth(key):
    return {"Authorization": f"Bearer {key}"}


def _post(client, path, key, **body):
    return client.post(path, json={"message": "hi", **body}, headers=_auth(key))


def _say(client, key, **body):
    """One WebSocket turn; the first frame."""
    with client.websocket_connect(f"/api/chat/stream?api_key={key}") as ws:
        ws.send_json({"message": "hi", **body})
        return ws.receive_json()


def _assert_socket_refused(client, key):
    with pytest.raises(WebSocketDisconnect) as error:
        _say(client, key)
    assert error.value.code == 1008


@pytest.mark.parametrize("path", ["/api/chat", "/api/chat/stream"])
def test_chat_routes_follow_the_limits(client, path):
    for key in (SINGLE, FULL):
        assert _post(client, path, key, agent_name="support").status_code == 200
        assert _post(client, path, key, agent_name="billing").status_code == 200
        assert _post(client, path, key, agent_name="nobody").status_code == 404

    allowed = _post(client, path, LIMITED, agent_name="support")
    assert allowed.status_code == 200 and "support:hi" in allowed.text
    refused = _post(client, path, LIMITED, agent_name="billing")
    assert (refused.status_code, refused.json()) == (403, NOT_ALLOWED)
    assert _post(client, path, LIMITED, agent_name="nobody").status_code == 404
    # A key with only flows has no agent at all, named or default.
    assert _post(client, path, FLOWS, agent_name="support").status_code == 403
    assert _post(client, path, FLOWS).status_code == 403

    wrong = _post(client, path, "wrong", agent_name="support")
    assert (wrong.status_code, wrong.json()) == (401, {"error": "Unauthorized"})


@pytest.mark.parametrize("kind, own, other, key, closed_key", [
    ("teams", "desk", "board", LIMITED, FLOWS),
    ("flows", "nightly", "weekly", FLOWS, LIMITED),
])
def test_team_and_flow_routes_follow_the_limits(client, kind, own, other, key, closed_key):
    for full in (SINGLE, FULL):
        assert _post(client, f"/api/{kind}/{other}/run", full).status_code == 200
        assert _post(client, f"/api/{kind}/nobody/run", full).status_code == 404

    allowed = _post(client, f"/api/{kind}/{own}/run", key, session_id="s1")
    assert (allowed.status_code, allowed.json()["session_id"]) == (200, "s1")
    refused = _post(client, f"/api/{kind}/{other}/run", key)
    assert (refused.status_code, refused.json()) == (403, NOT_ALLOWED)
    assert _post(client, f"/api/{kind}/nobody/run", key).status_code == 404
    # The kind that this key's entry leaves out is closed.
    assert _post(client, f"/api/{kind}/{own}/run", closed_key).status_code == 403
    assert _post(client, f"/api/{kind}/{own}/run", "wrong").status_code == 401


def test_the_default_agent_is_the_first_that_the_key_may_use(client):
    for key, name in ((SINGLE, "billing"), (FULL, "billing"), (LIMITED, "support")):
        assert _post(client, "/api/chat", key).json()["agent_name"] == name
        assert f"{name}:hi" in _post(client, "/api/chat/stream", key).text
        assert _say(client, key) == {"response": f"{name}:hi"}


def test_the_agent_list_shows_only_what_the_key_may_use(client):
    def listed(key):
        return [a["name"] for a in client.get("/api/agents", headers=_auth(key)).json()["agents"]]

    assert listed(SINGLE) == listed(FULL) == ["billing", "support"]
    assert listed(LIMITED) == ["support"]
    assert listed(FLOWS) == []
    assert client.get("/api/agents", headers=_auth("wrong")).status_code == 401


@pytest.mark.parametrize("path", [
    "/api/runs", "/api/runs/r1", "/api/sessions", "/api/sessions/s1", "/api/approvals",
])
def test_routes_with_the_data_of_all_callers_are_closed_to_limited_keys(client, path):
    for key, status in ((SINGLE, 200), (FULL, 200), (LIMITED, 403), (FLOWS, 403), ("wrong", 401)):
        assert client.get(path, headers=_auth(key)).status_code == status


def test_the_websocket_follows_the_limits(client):
    for key in (SINGLE, FULL):
        assert _say(client, key, agent_name="billing") == {"response": "billing:hi"}
    assert _say(client, FLOWS) == {"error": NOT_ALLOWED["detail"]}
    _assert_socket_refused(client, "wrong")

    # The limit holds for each message, and a refusal leaves the socket open.
    with client.websocket_connect("/api/chat/stream", headers=_auth(LIMITED)) as ws:
        ws.send_json({"message": "hi", "agent_name": "billing"})
        assert ws.receive_json() == {"error": NOT_ALLOWED["detail"]}
        ws.send_json({"message": "hi", "agent_name": "nobody"})
        assert "not found" in ws.receive_json()["error"]
        ws.send_json({"message": "hi", "agent_name": "support"})
        assert ws.receive_json() == {"response": "support:hi"}


def test_callers_with_one_session_id_do_not_share_a_history(client, monkeypatch):
    bound = []

    def bind(agent, session_id):
        bound.append(session_id)
        return agent

    monkeypatch.setattr("praisonai.api.agent_invoke._supports_session_isolation", lambda agent: True)
    monkeypatch.setattr("praisonai.api.agent_invoke._clone_agent", lambda agent: agent)
    monkeypatch.setattr("praisonai.api.agent_invoke.bind_session", bind)

    for key in (SINGLE, FULL, LIMITED):
        assert _post(client, "/api/chat", key, session_id="s1").json()["session_id"] == "s1"
        assert _post(client, "/api/chat/stream", key, session_id="s1").status_code == 200
        _say(client, key, session_id="s1")
    assert bound == ["s1"] * 3 + ["ops:s1"] * 3 + ["crm:s1"] * 3

    # Without an id there is no history to keep.
    bound.clear()
    assert _post(client, "/api/chat", LIMITED).json()["session_id"] is None
    assert bound == [None]


SECRET = "do-not-show-this"


@pytest.mark.parametrize("api_keys", [
    {},
    [SECRET],
    {"": {"name": "crm"}},
    {" ": {"name": "crm"}},
    {1: {"name": "crm"}},
    {SECRET: None},
    {SECRET: "crm"},
    {SECRET: {}},
    {SECRET: {"agents": ["support"]}},
    {SECRET: {"name": ""}},
    {SECRET: {"name": 1}},
    {SECRET: {"name": "a:b"}},
    {SECRET: {"name": "crm\n"}},
    {SECRET: {"name": "ünï"}},
    {"other": {"name": f"{SECRET}!"}},
    {"other": {"name": "crm", SECRET: []}},
    {SECRET: {"name": "crm", "agent": ["support"]}},
    {SECRET: {"name": "crm", "agents": "support"}},
    {SECRET: {"name": "crm", "agents": None}},
    {SECRET: {"name": "crm", "teams": [1]}},
    {SECRET: {"name": "crm", "flows": [""]}},
    {SECRET: {"name": "crm"}, "other": {"name": "crm"}},
])
def test_invalid_keys_are_refused_without_showing_one(api_keys):
    with pytest.raises(ValueError, match="api_keys") as error:
        AgentOS(api_keys=api_keys)
    assert SECRET not in str(error.value)


def test_a_named_key_may_not_be_the_single_key(monkeypatch):
    with pytest.raises(ValueError, match="single API key") as error:
        AgentOS(api_key=SECRET, api_keys={SECRET: {"name": "crm"}})
    assert SECRET not in str(error.value)
    monkeypatch.setenv("PRAISONAI_AGENTOS_API_KEY", SECRET)
    with pytest.raises(ValueError, match="single API key") as error:
        AgentOS(api_keys={SECRET: {"name": "crm"}})
    assert SECRET not in str(error.value)


def test_an_empty_list_is_a_limit_that_closes_everything():
    client = TestClient(_app(api_keys={LIMITED: {"name": "crm", "agents": []}}).get_app())
    assert _post(client, "/api/chat", LIMITED).status_code == 403
    assert _post(client, "/api/teams/desk/run", LIMITED).status_code == 403
    assert client.get("/api/runs", headers=_auth(LIMITED)).status_code == 403
    assert client.get("/api/agents", headers=_auth(LIMITED)).json() == {"agents": []}


def test_no_route_is_open_to_a_key_that_may_use_nothing():
    # Walks the app, so a route added later without a limit check fails here.
    app = _app(api_keys={LIMITED: {"name": "crm", "agents": []}}).get_app()
    client = TestClient(app)
    names = {"team_name": "desk", "flow_name": "nightly", "run_id": "r1", "session_id": "s1"}
    status = {
        (method, route.path): client.request(
            method, route.path.format(**names), json={"message": "hi"}, headers=_auth(LIMITED),
        ).status_code
        for route in app.routes if route.path.startswith("/api/")
        for method in getattr(route, "methods", None) or ()
    }
    # The list is open, and empty for this key (see the test above).
    assert status.pop(("GET", "/api/agents")) == 200
    assert len(status) >= 9 and set(status.values()) == {403}


@pytest.mark.parametrize("config", [{"api_key": SINGLE}, {"api_keys": KEYS}])
def test_a_request_without_a_known_caller_is_refused(monkeypatch, config):
    # The routes do not rely on the middleware alone.
    monkeypatch.setattr(
        "praisonai.app.agentos.build_api_key_middleware", lambda *args, **kwargs: lambda app: app,
    )
    client = TestClient(_app(**config).get_app())
    assert client.get("/api/agents").status_code == client.get("/api/runs").status_code == 401
    assert client.post("/api/chat", json={"message": "hi"}).status_code == 401


def test_one_key_can_be_removed_without_changing_the_others():
    rest = {key: entry for key, entry in KEYS.items() if key != LIMITED}
    client = TestClient(_app(api_keys=rest).get_app())
    assert _post(client, "/api/chat", LIMITED).status_code == 401
    assert _post(client, "/api/chat", FULL).status_code == 200
    assert _post(client, "/api/flows/nightly/run", FLOWS).status_code == 200


def test_named_keys_work_without_a_single_key_and_leave_public_paths_open():
    client = TestClient(_app(api_keys=KEYS).get_app())
    assert client.get("/").status_code == client.get("/health").status_code == 200
    assert client.get("/api/agents").status_code == 401
    assert client.get("/api/agents", headers={"X-API-Key": LIMITED}).status_code == 200
    _assert_socket_refused(client, "")


def test_without_named_keys_nothing_changes(monkeypatch):
    bound = []
    monkeypatch.setattr("praisonai.api.agent_invoke._supports_session_isolation", lambda agent: True)
    monkeypatch.setattr("praisonai.api.agent_invoke._clone_agent", lambda agent: agent)
    monkeypatch.setattr(
        "praisonai.api.agent_invoke.bind_session", lambda agent, sid: bound.append(sid) or agent,
    )
    for config in ({}, {"api_key": SINGLE}):
        client = TestClient(_app(**config).get_app())
        assert _post(client, "/api/chat", SINGLE, session_id="s1").json() == {
            "response": "billing:hi", "agent_name": "billing", "session_id": "s1",
        }
        assert _say(client, SINGLE, session_id="s1") == {"response": "billing:hi"}
        assert client.get("/api/runs", headers=_auth(SINGLE)).status_code == 200
        assert _post(client, "/api/chat", "wrong").status_code == (401 if config else 200)
    assert set(bound) == {"s1", None}


def test_a_key_with_other_characters_gets_401(client):
    headers = {"X-API-Key": "schlüssel".encode("latin-1")}
    assert client.get("/api/agents", headers=headers).status_code == 401
    _assert_socket_refused(client, "schlüssel")


def test_serve_on_all_interfaces_with_only_named_keys(monkeypatch, caplog):
    pytest.importorskip("uvicorn")
    # serve() switches this off for the whole process; monkeypatch restores it.
    monkeypatch.setattr("praisonaiagents.permissions.user_rules._approve", True)
    app = _app(api_keys=KEYS)
    with patch("uvicorn.run") as run:
        app.serve(host="0.0.0.0", port=8000)
    assert run.call_args.kwargs["host"] == "0.0.0.0"
    assert not any(key in caplog.text for key in KEYS)
    served = TestClient(run.call_args.args[0], base_url="http://agents.example.com")
    assert _post(served, "/api/chat", FULL).status_code == 200
    assert _post(served, "/api/chat", "wrong").status_code == 401
