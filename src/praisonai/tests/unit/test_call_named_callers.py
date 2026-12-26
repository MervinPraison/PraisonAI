"""Named callers and request limits on the agent invoke API (issue #8419)."""

from __future__ import annotations

import json
from unittest.mock import Mock

import pytest

pytest.importorskip("fastapi")

SHARED = "shared-token-value"
N8N = "n8n-key-value"
CRM = "crm-key-value"
KEYS = {"CALLER_KEY_N8N": N8N, "CALLER_KEY_CRM": CRM}
SUPPORT_ONLY = {"n8n": {"key_env": "CALLER_KEY_N8N", "agents": ["support"]}}


@pytest.fixture
def api(monkeypatch, tmp_path):
    # Imported here because test_call_server_auth.py reloads the module.
    import praisonai.api._callers as _callers
    import praisonai.api.agent_invoke as agent_invoke

    monkeypatch.delenv("PRAISONAI_CALL_AUTH", raising=False)
    monkeypatch.delenv("PRAISONAI_CALL_CALLERS", raising=False)
    monkeypatch.setenv("CALL_SERVER_TOKEN", SHARED)
    for name, key in KEYS.items():
        monkeypatch.setenv(name, key)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setattr(agent_invoke, "_invoke_idempotency_store", None)
    monkeypatch.setattr(_callers, "_limiters", {})
    return agent_invoke


@pytest.fixture
def agents():
    stubs = {name: Mock() for name in ("support", "billing")}
    for name, agent in stubs.items():
        agent.start.return_value = f"{name} done"
        agent.name, agent.instructions, agent.tools = name, "stub", []
    return stubs


@pytest.fixture
def client(api, agents):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    app = FastAPI()
    app.include_router(api.router)
    for name, agent in agents.items():
        api.register_agent(name, agent)
    yield TestClient(app)
    for name in agents:
        api.unregister_agent(name)


@pytest.fixture
def configure(monkeypatch):
    def _configure(value):
        raw = value if isinstance(value, str) else json.dumps(value)
        monkeypatch.setenv("PRAISONAI_CALL_CALLERS", raw)

    return _configure


def _auth(token):
    return {"Authorization": f"Bearer {token}"}


def _invoke(client, agent, token, session_id=None, **headers):
    return client.post(
        f"/api/v1/agents/{agent}/invoke",
        json={"message": "hi", "session_id": session_id},
        headers={**_auth(token), **headers},
    )


@pytest.mark.parametrize("raw", [None, "", "{}"])
def test_without_callers_answers_are_as_before(client, configure, monkeypatch, raw):
    if raw is not None:
        configure(raw)
    assert _invoke(client, "support", SHARED).status_code == 200
    wrong = _invoke(client, "support", N8N)
    assert (wrong.status_code, wrong.json()) == (401, {"detail": "Unauthorized"})
    monkeypatch.delenv("CALL_SERVER_TOKEN")
    missing = _invoke(client, "support", SHARED)
    assert missing.status_code == 503
    assert "CALL_SERVER_TOKEN is not configured" in missing.json()["detail"]


def test_without_callers_idempotency_key_and_session_id_are_unchanged(
    api, client, monkeypatch
):
    store = Mock()
    monkeypatch.setattr(api, "_invoke_idempotency_store", store)
    resolve = Mock(side_effect=api.resolve_session_agent)
    monkeypatch.setattr(api, "resolve_session_agent", resolve)

    headers = {"Idempotency-Key": "k"}
    assert _invoke(client, "support", SHARED, session_id="s", **headers).status_code == 200
    store.reserve.assert_called_once_with('["invoke", "support", "k"]')
    assert resolve.call_args.args == ("support", "s")


def test_caller_uses_only_its_agents(client, agents, configure):
    configure(SUPPORT_ONLY)
    granted = _invoke(client, "support", N8N)
    assert (granted.status_code, granted.json()["result"]) == (200, "support done")

    other = _invoke(client, "billing", N8N)
    unknown = _invoke(client, "no-such-agent", N8N)
    assert other.status_code == unknown.status_code == 403
    assert other.json() == unknown.json()
    agents["billing"].start.assert_not_called()


def test_agent_info_follows_the_same_rule(client, configure):
    configure(SUPPORT_ONLY)
    assert client.get("/api/v1/agents/support", headers=_auth(N8N)).status_code == 200
    other = client.get("/api/v1/agents/billing", headers=_auth(N8N))
    unknown = client.get("/api/v1/agents/no-such-agent", headers=_auth(N8N))
    assert other.status_code == unknown.status_code == 403
    assert other.json() == unknown.json()


def test_list_shows_only_the_callers_agents(client, configure):
    configure(SUPPORT_ONLY)
    listed = client.get("/api/v1/agents", headers=_auth(N8N)).json()
    assert (listed["agents"], listed["count"]) == (["support"], 1)


def test_star_grants_every_agent(client, configure):
    configure({"n8n": {"key_env": "CALLER_KEY_N8N", "agents": ["*"]}})
    assert _invoke(client, "billing", N8N).status_code == 200
    assert _invoke(client, "no-such-agent", N8N).status_code == 404
    listed = client.get("/api/v1/agents", headers=_auth(N8N)).json()
    assert {"support", "billing"} <= set(listed["agents"])


@pytest.mark.parametrize("granted", [["support"], ["*"]])
def test_caller_cannot_register_or_delete(api, client, configure, granted):
    configure({"n8n": {"key_env": "CALLER_KEY_N8N", "agents": granted}})
    register = client.post("/api/v1/agents/support/register", headers=_auth(N8N))
    delete = client.delete("/api/v1/agents/support", headers=_auth(N8N))
    assert (register.status_code, delete.status_code) == (403, 403)
    assert api.get_agent("support") is not None


def test_rate_limit_is_per_caller_and_only_on_invoke(client, agents, configure):
    configure({
        "n8n": {"key_env": "CALLER_KEY_N8N", "agents": ["support"], "rate_per_minute": 1},
        "crm": {"key_env": "CALLER_KEY_CRM", "agents": ["support"], "rate_per_minute": 1},
    })
    assert _invoke(client, "billing", N8N).status_code == 403  # does not use up the limit
    assert _invoke(client, "support", N8N).status_code == 200
    limited = _invoke(client, "support", N8N)
    assert limited.status_code == 429
    assert 1 <= int(limited.headers["Retry-After"]) <= 60
    assert agents["support"].start.call_count == 1

    assert _invoke(client, "support", CRM).status_code == 200
    assert _invoke(client, "support", SHARED).status_code == 200
    assert client.get("/api/v1/agents", headers=_auth(N8N)).status_code == 200


def test_changed_rate_takes_effect(client, configure):
    entry = {"key_env": "CALLER_KEY_N8N", "agents": ["support"], "rate_per_minute": 1}
    configure({"n8n": entry})
    assert [_invoke(client, "support", N8N).status_code for _ in range(2)] == [200, 429]
    configure({"n8n": {**entry, "rate_per_minute": 2}})
    assert [_invoke(client, "support", N8N).status_code for _ in range(3)] == [200, 200, 429]


def test_callers_do_not_meet_in_sessions_or_idempotency_keys(
    api, client, configure, monkeypatch
):
    configure({
        "n8n": {"key_env": "CALLER_KEY_N8N", "agents": ["support"]},
        "crm": {"key_env": "CALLER_KEY_CRM", "agents": ["support"]},
    })
    resolve = Mock(side_effect=api.resolve_session_agent)
    monkeypatch.setattr(api, "resolve_session_agent", resolve)

    headers = {"Idempotency-Key": "same"}
    for token in (N8N, CRM, SHARED):
        first = _invoke(client, "support", token, session_id="same", **headers)
        assert (first.status_code, first.json()["session_id"]) == (200, "same")
        assert _invoke(client, "support", token, session_id="same", **headers).status_code == 409
    bound = [call.args[1] for call in resolve.call_args_list]
    assert bound[0] == bound[1] and bound[2] == bound[3]
    assert len(set(bound)) == 3

    # The strictest conversation store must accept the id, whatever the client sent.
    from praisonai.persistence.conversation.json_store import _ID_RE
    _invoke(client, "support", N8N, session_id="Ünï côde/" * 40)
    for session_id in (bound[0], resolve.call_args.args[1]):
        assert _ID_RE.match(session_id)

    resolve.reset_mock()
    assert _invoke(client, "support", N8N).json()["session_id"] == "default"
    assert resolve.call_args.args[1] is None


def _entry(**changes):
    return {"n8n": {**SUPPORT_ONLY["n8n"], **changes}}


@pytest.mark.parametrize("value, named", [
    ("{not json", None),
    ("[]", None),
    ({"n8n": "support"}, "n8n"),
    ({"n8n": {"key_env": "CALLER_KEY_N8N"}}, "n8n"),
    ({"n8n": {"agents": ["support"]}}, "n8n"),
    (_entry(agents="support"), "n8n"),
    (_entry(agents=[1]), "n8n"),
    (_entry(key=N8N), "n8n"),
    (_entry(key_env="CALLER_KEY_UNSET"), "n8n"),
    (_entry(key_env="CALLER_KEY_EMPTY"), "n8n"),
    (_entry(key_env=N8N), "n8n"),  # the key itself instead of its variable
    (_entry(key_env="CALL_SERVER_TOKEN"), "n8n"),
    (_entry(rate_per_minute=0), "n8n"),
    (_entry(rate_per_minute=True), "n8n"),
    (_entry(rate_per_minute="60"), "n8n"),
    ({**SUPPORT_ONLY, "crm": SUPPORT_ONLY["n8n"]}, "crm"),
])
def test_invalid_setting_closes_the_routes_without_showing_a_key(
    client, agents, configure, caplog, monkeypatch, value, named
):
    monkeypatch.delenv("CALLER_KEY_UNSET", raising=False)
    monkeypatch.setenv("CALLER_KEY_EMPTY", "")
    configure(value)
    caplog.set_level("DEBUG")
    for token in (N8N, SHARED):
        answer = _invoke(client, "support", token)
        assert answer.status_code == 503
        assert "PRAISONAI_CALL_CALLERS" in answer.json()["detail"]
        assert named is None or repr(named) in answer.json()["detail"]
        for key in (N8N, CRM, SHARED):
            assert key not in answer.text and key not in caplog.text
    agents["support"].start.assert_not_called()


def test_shared_token_keeps_full_access(client, configure):
    configure(SUPPORT_ONLY)
    assert _invoke(client, "billing", SHARED).status_code == 200
    assert client.get("/api/v1/agents/billing", headers=_auth(SHARED)).status_code == 200
    listed = client.get("/api/v1/agents", headers=_auth(SHARED)).json()
    assert {"support", "billing"} <= set(listed["agents"])
    register = client.post("/api/v1/agents/billing/register", headers=_auth(SHARED))
    assert register.status_code == 501
    assert client.delete("/api/v1/agents/billing", headers=_auth(SHARED)).status_code == 200


def test_callers_work_without_a_shared_token(client, configure, monkeypatch):
    configure(SUPPORT_ONLY)
    monkeypatch.delenv("CALL_SERVER_TOKEN")
    assert _invoke(client, "support", N8N).status_code == 200
    for wrong in ("wrong", ""):
        answer = _invoke(client, "support", wrong)
        assert (answer.status_code, answer.json()) == (401, {"detail": "Unauthorized"})


def test_key_is_accepted_as_basic_password_and_query_token(client, configure):
    configure(SUPPORT_ONLY)
    assert client.get("/api/v1/agents", auth=("any", N8N)).json()["agents"] == ["support"]
    assert client.get("/api/v1/agents", params={"token": N8N}).json()["agents"] == ["support"]
    assert client.get("/api/v1/agents", params={"token": "schlüssel"}).status_code == 401


def test_dependency_override_means_full_access(api, client, configure):
    configure(SUPPORT_ONLY)
    client.app.dependency_overrides[api.verify_token] = lambda: "someone"
    assert client.post("/api/v1/agents/billing/invoke", json={"message": "hi"}).status_code == 200


@pytest.mark.asyncio
async def test_verify_token_called_directly(api, configure):
    class _Req:
        query_params = {}

    configure(SUPPORT_ONLY)
    caller = await api.verify_token(_Req(), authorization=f"Bearer {N8N}")
    assert (caller.name, caller.agents, caller.rate_per_minute) == ("n8n", ("support",), None)
    assert await api.verify_token(_Req(), authorization=f"Bearer {SHARED}") is None
