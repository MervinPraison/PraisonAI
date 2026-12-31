"""Operators sign in with their own token from ``gateway.auth.tokens`` / ``auth_scopes``."""

import asyncio
import logging
from types import SimpleNamespace

import httpx
import pytest

pytest.importorskip("starlette")
pytest.importorskip("uvicorn")

from praisonaiagents.gateway.config import GatewayConfig
from praisonai_bot.gateway.auth import (
    GatewayStartupError,
    assert_external_bind_safe,
    check_operator_tokens,
)

from test_policy_reload import _reload
from test_route_auth_guard import TOKEN, _build_app

VIEWER, OPS = "viewer-token-0123456789", "ops-token-0123456789ab"
APPROVER, NOBODY = "approver-token-012345", "no-scope-token-0123456"
POLICY = {
    VIEWER: ["read"],
    OPS: {"scopes": ["read", "write"], "agents": ["support"]},
    APPROVER: ["approvals"],
    NOBODY: [],
    "misspelled-token-0123": ["raed"],
}


def _bearer(token):
    return {"Authorization": f"Bearer {token}"}


async def _client(app, token):
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 50000))
    return httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765", headers=_bearer(token))


def _status(monkeypatch, tmp_path, token, *calls, **app_args):
    async def scenario():
        app = await _build_app(monkeypatch, tmp_path, scopes=POLICY, agents=("finance", "support"), **app_args)
        async with await _client(app, token) as c:
            return [(await c.request(m, p, json=body)).status_code for m, p, body in calls]

    return asyncio.run(scenario())


CHAT = {"messages": [{"role": "user", "content": "hi"}]}


@pytest.mark.parametrize("token, expected", [
    (VIEWER, [200, 200, 403, 403]),
    (OPS, [200, 200, 200, 403]),
    (APPROVER, [403, 403, 403, 200]),
    (NOBODY, [403, 403, 403, 403]),
    ("misspelled-token-0123", [403, 403, 403, 403]),
    ("viewer-token-012345678", [403, 403, 403, 403]),
])
def test_a_listed_token_opens_what_its_scopes_name(monkeypatch, tmp_path, token, expected):
    assert _status(
        monkeypatch, tmp_path, token,
        ("GET", "/info", None), ("GET", "/v1/models", None),
        ("POST", "/v1/chat/completions", {**CHAT, "model": "support"}),
        ("GET", "/api/approval/pending", None),
    ) == expected


def test_the_agent_limit_of_a_listed_token_counts(monkeypatch, tmp_path):
    codes = _status(
        monkeypatch, tmp_path, OPS,
        ("POST", "/v1/chat/completions", {**CHAT, "model": "support"}),
        ("POST", "/v1/chat/completions", {**CHAT, "model": "finance"}),
    )
    assert codes[0] == 200 and codes[1] in (403, 404)


def test_the_shared_token_still_signs_in(monkeypatch, tmp_path):
    codes = _status(monkeypatch, tmp_path, TOKEN, ("GET", "/info", None), ("POST", "/hooks/ping", {}))
    assert codes[0] == 403 and codes[1] not in (401, 403)  # not listed, so no scopes


@pytest.mark.parametrize("token, allowed", [(VIEWER, False), (APPROVER, False), (OPS, True)])
def test_a_hook_needs_write(monkeypatch, tmp_path, token, allowed):
    hook = {"agent": "support"}
    [code] = _status(monkeypatch, tmp_path, token, ("POST", "/hooks/ping", {}), hook=hook)
    assert (code != 403) is allowed


@pytest.mark.parametrize("token, signs_in", [(VIEWER, True), (OPS, True), (NOBODY, False), ("wrong", False)])
def test_websocket_sign_in(monkeypatch, tmp_path, token, signs_in):
    from starlette.testclient import TestClient

    app = asyncio.run(_build_app(monkeypatch, tmp_path, scopes=POLICY, agents=("finance", "support")))
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        with client.websocket_connect("/ws", headers=_bearer(token)) as ws:
            if not signs_in:
                assert ws.receive_json()["code"] == "auth_required"
                return
            ws.send_json({"type": "join", "agent_id": "finance"})
            answer = ws.receive_json()
            refused = answer.get("type") == "error" or "code" in answer
            assert refused is (token == OPS), answer


def test_a_token_removed_by_a_reload_no_longer_signs_in(monkeypatch, tmp_path):
    gateway, closed = _reload(
        monkeypatch, tmp_path,
        {"auth_scopes": {VIEWER: ["read"], "${OPS_TOKEN}": ["read", "write"]}},
        {"auth_scopes": {VIEWER: ["read"]}},
        [VIEWER, OPS],
    )
    assert closed == {OPS}
    assert gateway._operator_token_known(VIEWER)
    assert not gateway._operator_token_known(OPS)


def test_the_request_budget_belongs_to_the_token():
    from praisonai_bot.gateway.api_endpoints import GatewayApiEndpoints
    from praisonai_bot.gateway.server import WebSocketGateway

    gateway = WebSocketGateway(config=GatewayConfig(auth_token=TOKEN, auth_scopes=POLICY))
    api = GatewayApiEndpoints(gateway)

    def key(token):
        api._bind_rate_key(SimpleNamespace(headers={k.lower(): v for k, v in _bearer(token).items()}, client=None))
        return api._rate_key_var.get()

    assert len({key(TOKEN), key(VIEWER), key(OPS)}) == 3
    assert key("made-up-1") == key("made-up-2") == "ip:unknown"


@pytest.mark.parametrize("weak", ["short-token", "change-me"])
def test_an_external_address_needs_long_tokens(weak):
    def start(host, scopes):
        assert_external_bind_safe(GatewayConfig(bind_host=host, auth_token=TOKEN, auth_scopes=scopes))

    start("127.0.0.1", {weak: ["read"]})
    start("0.0.0.0", {VIEWER: ["read"], weak: []})  # cannot sign in
    with pytest.raises(GatewayStartupError, match="number 2") as error:
        start("0.0.0.0", {VIEWER: ["read"], weak: ["read"]})
    assert weak not in str(error.value)


def test_the_shared_token_in_the_list_keeps_its_own_rule():
    check_operator_tokens({"twelve-chars": {"scopes": ["admin"]}}, "twelve-chars")


def test_a_reload_checks_the_length_too():
    from praisonai_bot.gateway.server import WebSocketGateway

    gateway = WebSocketGateway(config=GatewayConfig(auth_token=TOKEN))
    gateway.config.bind_host = "127.0.0.1"
    gateway._check_reloaded_auth_token({}, {"short": ["read"]})
    gateway.config.bind_host = "0.0.0.0"
    gateway._check_reloaded_auth_token({}, {VIEWER: ["read"]})
    with pytest.raises(ValueError, match="number 1"):
        gateway._check_reloaded_auth_token({}, {"short": ["read"]})


def test_the_start_line_names_scopes_and_never_a_token(caplog):
    from praisonai_bot.gateway.server import WebSocketGateway

    gateway = WebSocketGateway(config=GatewayConfig(auth_token=TOKEN, auth_scopes=POLICY))
    with caplog.at_level(logging.INFO):
        gateway._log_operator_tokens()
    line = next(m for m in caplog.messages if m.startswith("Operator tokens"))
    assert "5 listed (read; read, write; approvals; no scopes, cannot sign in; no scopes" in line
    assert not any(token in caplog.text for token in [*POLICY, TOKEN])
