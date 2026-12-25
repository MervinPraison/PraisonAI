"""Unit and integration tests for gateway trusted-proxy authentication (Issue #8279).

Covers startup posture validation (:func:`assert_external_bind_safe`), HTTP
authentication, per-operator scope ceilings, agent confinement, audit identity
attribution, fail-closed checks on untrusted peers / unlisted users / missing
headers, and WebSocket ``/ws`` authentication.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

pytest.importorskip("starlette")
pytest.importorskip("uvicorn")

from praisonai_bot.gateway.auth import GatewayStartupError, assert_external_bind_safe
from praisonai_bot.gateway.exec_approval import ExecApprovalManager
from praisonai_bot.gateway.server import WebSocketGateway
from praisonaiagents.gateway.config import (
    ApiConfig,
    GatewayConfig,
    TrustedProxyAuthConfig,
)


class _Agent:
    def __init__(self, name: str):
        self.name = name

    async def achat(self, content, **kwargs):
        return f"{self.name} ran"


class _PeerInjectMiddleware:
    """ASGI wrapper that stamps ``scope["client"]`` so tests control socket peer IP."""

    def __init__(self, app, peer_ip: str):
        self.app = app
        self.peer_ip = peer_ip

    async def __call__(self, scope, receive, send):
        if scope["type"] in ("http", "websocket"):
            scope = {**scope, "client": (self.peer_ip, 54321)}
        await self.app(scope, receive, send)


async def _build_trusted_proxy_app(
    monkeypatch,
    tmp_path,
    *,
    trusted_proxies=("10.0.0.0/8",),
    identity_header="X-Operator-Id",
    scopes_by_user=None,
    allow_unlisted=False,
    default_scopes=(),
    auth_token=None,
    agents=("agent-a", "agent-b"),
):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.delenv("GATEWAY_AUTH_TOKEN", raising=False)
    monkeypatch.setenv("ALLOW_LOOPBACK_BYPASS", "false")

    manager = ExecApprovalManager(durable=False)
    monkeypatch.setattr(
        "praisonai_bot.gateway.exec_approval.get_exec_approval_manager",
        lambda: manager,
    )
    monkeypatch.setattr(
        "praisonai_bot.gateway.port_utils.check_port_available",
        lambda *a: (True, None),
    )
    lock = SimpleNamespace(acquire_lock=Mock(return_value=True), release_lock=Mock())
    monkeypatch.setattr(
        "praisonai_bot.gateway.port_utils.GatewayPIDLock", lambda **kw: lock
    )
    server = SimpleNamespace(serve=AsyncMock(), should_exit=False)

    def capture(config):
        server.app = config.app
        return server

    monkeypatch.setattr("uvicorn.Server", capture)

    if scopes_by_user is None:
        scopes_by_user = {
            "alice@example.com": ["admin"],
            "bob@example.com": ["read", "approvals"],
            "carol@example.com": {"scopes": ["read"], "agents": ["agent-a"]},
        }

    config = GatewayConfig(
        host="0.0.0.0",
        bind_host="0.0.0.0",
        allowed_origins=["https://gw.example.com"],
        trusted_proxies=list(trusted_proxies),
        auth_token=auth_token,
        auth_mode="trusted-proxy",
        trusted_proxy_auth=TrustedProxyAuthConfig(
            identity_header=identity_header,
            scopes_by_user=scopes_by_user,
            allow_unlisted=allow_unlisted,
            default_scopes=list(default_scopes),
        ),
        api=ApiConfig(openai=True, mcp=True),
    )
    gateway = WebSocketGateway(config=config)
    for agent_id in agents:
        gateway.register_agent(_Agent(agent_id), agent_id=agent_id)
    await gateway.start()
    return server.app, gateway


class TestTrustedProxyStartupSafety:
    def test_external_bind_trusted_proxy_without_token_allows_start(self):
        config = GatewayConfig(
            bind_host="0.0.0.0",
            auth_token=None,
            trusted_proxies=["10.0.0.0/8"],
            auth_mode="trusted-proxy",
            trusted_proxy_auth=TrustedProxyAuthConfig(
                scopes_by_user={"alice@example.com": ["admin"]}
            ),
        )
        assert_external_bind_safe(config)

    def test_trusted_proxy_without_declared_proxies_blocks_start(self):
        config = GatewayConfig(
            bind_host="0.0.0.0",
            auth_token=None,
            trusted_proxies=[],
            auth_mode="trusted-proxy",
            trusted_proxy_auth=TrustedProxyAuthConfig(
                scopes_by_user={"alice@example.com": ["admin"]}
            ),
        )
        with pytest.raises(GatewayStartupError, match="trusted_proxies"):
            assert_external_bind_safe(config)

    def test_trusted_proxy_mode_without_policy_blocks_start(self):
        config = GatewayConfig(
            bind_host="0.0.0.0",
            auth_token=None,
            trusted_proxies=["10.0.0.0/8"],
            auth_mode="trusted-proxy",
            trusted_proxy_auth=None,
        )
        with pytest.raises(GatewayStartupError, match="trusted_proxy"):
            assert_external_bind_safe(config)

    def test_trusted_proxy_with_weak_optional_token_still_blocks_start(self):
        config = GatewayConfig(
            bind_host="0.0.0.0",
            auth_token="changeme",
            trusted_proxies=["10.0.0.0/8"],
            auth_mode="trusted-proxy",
            trusted_proxy_auth=TrustedProxyAuthConfig(
                scopes_by_user={"alice@example.com": ["admin"]}
            ),
        )
        with pytest.raises(GatewayStartupError):
            assert_external_bind_safe(config)


class TestTrustedProxyHTTPAuth:
    @pytest.mark.asyncio
    async def test_trusted_proxy_authenticates_per_operator_scopes_and_agents(
        self, monkeypatch, tmp_path
    ):
        app, _ = await _build_trusted_proxy_app(monkeypatch, tmp_path)
        proxied = _PeerInjectMiddleware(app, "10.0.0.5")
        transport = httpx.ASGITransport(app=proxied)

        async with httpx.AsyncClient(
            transport=transport, base_url="http://gw.test"
        ) as client:
            # Alice has admin scope — no bearer token required
            r = await client.get("/info", headers={"X-Operator-Id": "alice@example.com"})
            assert r.status_code == 200
            body = r.json()
            assert body["scopes"] == ["admin"]
            assert sorted(body["agents"]) == ["agent-a", "agent-b"]

            # Bob has read + approvals — can access /api/approval/pending, blocked on admin/write
            r_info = await client.get(
                "/info", headers={"X-Operator-Id": "bob@example.com"}
            )
            assert r_info.status_code == 200
            assert sorted(r_info.json()["scopes"]) == ["approvals", "read"]

            r_appr = await client.get(
                "/api/approval/pending", headers={"X-Operator-Id": "bob@example.com"}
            )
            assert r_appr.status_code == 200

            r_wake = await client.post(
                "/_wake", headers={"X-Operator-Id": "bob@example.com"}
            )
            assert r_wake.status_code == 403
            assert r_wake.json()["required_scope"] == "admin"

            r_chat = await client.post(
                "/v1/chat/completions",
                headers={"X-Operator-Id": "bob@example.com"},
                json={"model": "agent-a", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r_chat.status_code == 403
            assert r_chat.json()["required_scope"] == "write"

            # Carol is confined to agent-a only
            r_carol = await client.get(
                "/info", headers={"X-Operator-Id": "carol@example.com"}
            )
            assert r_carol.status_code == 200
            assert r_carol.json()["scopes"] == ["read"]
            assert r_carol.json()["agents"] == ["agent-a"]

    @pytest.mark.asyncio
    async def test_fail_closed_for_unlisted_missing_and_untrusted_peers(
        self, monkeypatch, tmp_path
    ):
        app, _ = await _build_trusted_proxy_app(monkeypatch, tmp_path)

        # 1. Trusted proxy with unlisted identity -> 403 (fail-closed)
        proxied = _PeerInjectMiddleware(app, "10.0.0.5")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=proxied), base_url="http://gw.test"
        ) as client:
            r_unlisted = await client.get(
                "/info", headers={"X-Operator-Id": "mallory@example.com"}
            )
            assert r_unlisted.status_code == 403

            # 2. Trusted proxy with missing header -> 401 (never bypassed)
            r_missing = await client.get("/info")
            assert r_missing.status_code == 401

        # 3. Untrusted peer spoofing Alice's header -> 401 (fail-closed)
        untrusted = _PeerInjectMiddleware(app, "203.0.113.9")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=untrusted), base_url="http://gw.test"
        ) as client:
            r_spoof = await client.get(
                "/info", headers={"X-Operator-Id": "alice@example.com"}
            )
            assert r_spoof.status_code == 401

    @pytest.mark.asyncio
    async def test_custom_identity_header(self, monkeypatch, tmp_path):
        app, _ = await _build_trusted_proxy_app(
            monkeypatch,
            tmp_path,
            identity_header="X-Auth-Request-Email",
        )
        proxied = _PeerInjectMiddleware(app, "10.0.0.5")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=proxied), base_url="http://gw.test"
        ) as client:
            # Wrong header name is ignored -> 401
            r_wrong = await client.get(
                "/info", headers={"X-Operator-Id": "alice@example.com"}
            )
            assert r_wrong.status_code == 401

            # Configured header authenticates
            r_ok = await client.get(
                "/info", headers={"X-Auth-Request-Email": "alice@example.com"}
            )
            assert r_ok.status_code == 200
            assert r_ok.json()["scopes"] == ["admin"]


class TestTrustedProxyWebSocketAuth:
    @pytest.mark.asyncio
    async def test_websocket_trusted_proxy_accepts_listed_and_rejects_untrusted_or_unlisted(
        self, monkeypatch, tmp_path
    ):
        from starlette.testclient import TestClient
        from starlette.websockets import WebSocketDisconnect

        app, gateway = await _build_trusted_proxy_app(monkeypatch, tmp_path)
        origin_hdr = {"Origin": "https://gw.example.com"}

        # Untrusted peer spoofing Alice -> receives AUTH_REQUIRED error then closes 4003
        untrusted_client = TestClient(_PeerInjectMiddleware(app, "203.0.113.9"))
        with untrusted_client.websocket_connect(
            "/ws", headers={**origin_hdr, "X-Operator-Id": "alice@example.com"}
        ) as ws:
            err_frame = ws.receive_json()
            assert err_frame["code"] == "auth_required"
            with pytest.raises(WebSocketDisconnect) as exc_spoof:
                ws.receive_json()
            assert exc_spoof.value.code == 4003

        # Trusted proxy with unlisted user -> receives AUTH_REQUIRED error then closes 4003
        trusted_client = TestClient(_PeerInjectMiddleware(app, "10.0.0.5"))
        with trusted_client.websocket_connect(
            "/ws", headers={**origin_hdr, "X-Operator-Id": "mallory@example.com"}
        ) as ws:
            err_frame = ws.receive_json()
            assert err_frame["code"] == "auth_required"
            with pytest.raises(WebSocketDisconnect) as exc_unlisted:
                ws.receive_json()
            assert exc_unlisted.value.code == 4003

        # Trusted proxy with listed user Carol -> accepted with scoped permissions and agent limit
        with trusted_client.websocket_connect(
            "/ws", headers={**origin_hdr, "X-Operator-Id": "carol@example.com"}
        ):
            assert len(gateway._clients) == 1
            client_id = next(iter(gateway._clients))
            assert gateway._client_scopes[client_id] == ["read"]
            assert gateway._client_agents[client_id] == ["agent-a"]
            assert gateway._client_principals[client_id] == "operator:carol@example.com"
