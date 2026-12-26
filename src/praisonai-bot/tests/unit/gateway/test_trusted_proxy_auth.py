"""Unit and integration tests for gateway trusted-proxy authentication (Issue #8279).

Covers startup posture validation (:func:`assert_external_bind_safe`), HTTP
authentication, loopback-bypass disablement, ``--config`` generated-token
handling, per-operator scope ceilings, agent confinement, full-identity owner
isolation across ``/ws`` and ``/v1/*``, repeated header rejection, hot-reload
validation/removal/WebSocket revocation, schema validation, ``gateway doctor``,
and core-1.12.0 backwards compatibility.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
import yaml

pytest.importorskip("starlette")
pytest.importorskip("uvicorn")

from praisonai_bot.bots._config_schema import GatewayConfigSchema
from praisonai_bot.gateway.admin import _check_gateway_secret_strength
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


def _stub_runtime(monkeypatch, tmp_path, *, disable_loopback_env=True):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.delenv("GATEWAY_AUTH_TOKEN", raising=False)
    if disable_loopback_env:
        monkeypatch.setenv("ALLOW_LOOPBACK_BYPASS", "false")
    else:
        monkeypatch.delenv("ALLOW_LOOPBACK_BYPASS", raising=False)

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
    return server


async def _build_trusted_proxy_app(
    monkeypatch,
    tmp_path,
    *,
    host="0.0.0.0",
    bind_host=None,
    trusted_proxies=("10.0.0.0/8",),
    identity_header="X-Operator-Id",
    scopes_by_user=None,
    allow_unlisted=False,
    default_scopes=(),
    auth_token=None,
    agents=("agent-a", "agent-b"),
    disable_loopback_env=True,
):
    server = _stub_runtime(
        monkeypatch, tmp_path, disable_loopback_env=disable_loopback_env
    )

    if scopes_by_user is None:
        scopes_by_user = {
            "alice@example.com": ["admin"],
            "bob@example.com": ["read", "approvals"],
            "carol@example.com": {"scopes": ["read"], "agents": ["agent-a"]},
        }

    config = GatewayConfig(
        host=host,
        bind_host=bind_host or host,
        allowed_origins=["https://gw.example.com"],
        trusted_proxies=list(trusted_proxies),
        auth_token=auth_token,
        api=ApiConfig(openai=True, mcp=True),
        trusted_proxy_auth=TrustedProxyAuthConfig(
            identity_header=identity_header,
            scopes_by_user=scopes_by_user,
            allow_unlisted=allow_unlisted,
            default_scopes=list(default_scopes),
        ),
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
            trusted_proxy_auth=TrustedProxyAuthConfig(
                scopes_by_user={"alice@example.com": ["admin"]}
            ),
        )
        with pytest.raises(GatewayStartupError, match="trusted_proxies"):
            assert_external_bind_safe(config)

    def test_trusted_proxy_with_weak_optional_token_still_blocks_start(self):
        config = GatewayConfig(
            bind_host="0.0.0.0",
            auth_token="changeme",
            trusted_proxies=["10.0.0.0/8"],
            trusted_proxy_auth=TrustedProxyAuthConfig(
                scopes_by_user={"alice@example.com": ["admin"]}
            ),
        )
        with pytest.raises(GatewayStartupError):
            assert_external_bind_safe(config)

    def test_assert_external_bind_safe_stays_compatible_with_core_1_12_resolve_auth_mode(
        self, monkeypatch
    ):
        # Released core 1.12.0 resolve_auth_mode only takes (bind_host, configured=None).
        calls = []

        def legacy_resolve_auth_mode(bind_host, configured=None):
            calls.append((bind_host, configured))
            return "local" if bind_host == "127.0.0.1" else "token"

        monkeypatch.setattr(
            "praisonai_bot.gateway.auth.resolve_auth_mode",
            legacy_resolve_auth_mode,
        )
        assert_external_bind_safe(GatewayConfig(bind_host="127.0.0.1"))
        assert_external_bind_safe(
            GatewayConfig(bind_host="0.0.0.0", auth_token="x" * 32)
        )
        assert calls == [("127.0.0.1", None), ("0.0.0.0", None)]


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
            r = await client.get("/info", headers={"X-Operator-Id": "alice@example.com"})
            assert r.status_code == 200
            body = r.json()
            assert body["scopes"] == ["admin"]
            assert sorted(body["agents"]) == ["agent-a", "agent-b"]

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

            r_carol = await client.get(
                "/info", headers={"X-Operator-Id": "carol@example.com"}
            )
            assert r_carol.status_code == 200
            assert r_carol.json()["scopes"] == ["read"]
            assert r_carol.json()["agents"] == ["agent-a"]

    @pytest.mark.asyncio
    async def test_fail_closed_for_unlisted_missing_repeated_and_untrusted_peers(
        self, monkeypatch, tmp_path
    ):
        app, _ = await _build_trusted_proxy_app(monkeypatch, tmp_path)

        proxied = _PeerInjectMiddleware(app, "10.0.0.5")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=proxied), base_url="http://gw.test"
        ) as client:
            # 1. Unlisted identity -> 403
            r_unlisted = await client.get(
                "/info", headers={"X-Operator-Id": "mallory@example.com"}
            )
            assert r_unlisted.status_code == 403

            # 2. Missing header -> 401
            r_missing = await client.get("/info")
            assert r_missing.status_code == 401

            # 3. Repeated identity header -> refused (403)
            r_dup = await client.get(
                "/info",
                headers=[
                    ("X-Operator-Id", "alice@example.com"),
                    ("X-Operator-Id", "mallory@example.com"),
                ],
            )
            assert r_dup.status_code == 403

        # 4. Untrusted peer spoofing Alice -> 401
        untrusted = _PeerInjectMiddleware(app, "203.0.113.9")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=untrusted), base_url="http://gw.test"
        ) as client:
            r_spoof = await client.get(
                "/info", headers={"X-Operator-Id": "alice@example.com"}
            )
            assert r_spoof.status_code == 401

    @pytest.mark.asyncio
    async def test_loopback_bypass_disabled_while_trusted_proxy_auth_is_active(
        self, monkeypatch, tmp_path
    ):
        # Gateway listens on 127.0.0.1 behind a same-machine proxy with a shared
        # token AND without ALLOW_LOOPBACK_BYPASS=false. Refused / missing proxy
        # identities must NOT fall through to loopback bypass with full scopes.
        app, _ = await _build_trusted_proxy_app(
            monkeypatch,
            tmp_path,
            host="127.0.0.1",
            bind_host="127.0.0.1",
            trusted_proxies=("127.0.0.1",),
            auth_token="s" * 32,
            disable_loopback_env=False,
        )
        local_proxy = _PeerInjectMiddleware(app, "127.0.0.1")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=local_proxy), base_url="http://gw.test"
        ) as client:
            r_refused = await client.get(
                "/info", headers={"X-Operator-Id": "mallory@example.com"}
            )
            assert r_refused.status_code == 403

            r_no_creds = await client.get("/info")
            assert r_no_creds.status_code == 401

            # Listed operator still succeeds with exact scoped permissions.
            r_bob = await client.get(
                "/info", headers={"X-Operator-Id": "bob@example.com"}
            )
            assert r_bob.status_code == 200
            assert sorted(r_bob.json()["scopes"]) == ["approvals", "read"]

            # Explicit shared token still works when intentionally configured.
            r_tok = await client.get(
                "/info", headers={"Authorization": f"Bearer {'s' * 32}"}
            )
            assert r_tok.status_code == 200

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
            r_wrong = await client.get(
                "/info", headers={"X-Operator-Id": "alice@example.com"}
            )
            assert r_wrong.status_code == 401

            r_ok = await client.get(
                "/info", headers={"X-Auth-Request-Email": "alice@example.com"}
            )
            assert r_ok.status_code == 200
            assert r_ok.json()["scopes"] == ["admin"]


class TestTrustedProxyStartWithConfigAndYaml:
    @pytest.mark.asyncio
    async def test_start_with_config_drops_generated_token_and_disables_loopback_bypass(
        self, monkeypatch, tmp_path
    ):
        # Starts from YAML without ALLOW_LOOPBACK_BYPASS=false (the default).
        server = _stub_runtime(monkeypatch, tmp_path, disable_loopback_env=False)
        cfg_file = tmp_path / "gateway.yaml"
        cfg_file.write_text(
            yaml.safe_dump(
                {
                    "agents": {
                        "default": {"name": "default", "instructions": "Be helpful."}
                    },
                    "channels": {"local": {}},
                    "gateway": {
                        "host": "127.0.0.1",
                        "port": 8765,
                        "trusted_proxies": ["127.0.0.1"],
                        "auth": {
                            "trusted_proxy": {
                                "identity_header": "X-Operator-Id",
                                "scopes_by_user": {
                                    "alice@example.com": ["read"],
                                },
                            }
                        },
                    },
                }
            ),
            encoding="utf-8",
        )

        # Mirrors CLI --config: WebSocketGateway is built BEFORE YAML is loaded,
        # which generates a temporary loopback auth_token.
        gateway = WebSocketGateway(config=GatewayConfig(host="127.0.0.1", port=8765))
        monkeypatch.setattr(gateway, "_create_agents_from_config", lambda *a, **k: None)
        generated_tok = gateway.config.auth_token
        assert generated_tok  # generated during __init__

        await gateway.start_with_config(str(cfg_file))

        # The auto-generated token MUST be dropped in trusted-proxy mode.
        assert gateway.config.auth_token is None

        local_proxy = _PeerInjectMiddleware(server.app, "127.0.0.1")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=local_proxy), base_url="http://gw.test"
        ) as client:
            # Previously generated token is no longer accepted
            r_old_tok = await client.get(
                "/info", headers={"Authorization": f"Bearer {generated_tok}"}
            )
            assert r_old_tok.status_code == 401

            # Refused identity does not bypass on loopback
            r_mallory = await client.get(
                "/info", headers={"X-Operator-Id": "mallory@example.com"}
            )
            assert r_mallory.status_code == 403

            # Listed operator succeeds with its scoped ceiling
            r_alice = await client.get(
                "/info", headers={"X-Operator-Id": "alice@example.com"}
            )
            assert r_alice.status_code == 200
            assert r_alice.json()["scopes"] == ["read"]

    @pytest.mark.asyncio
    async def test_start_with_config_keeps_user_supplied_token(
        self, monkeypatch, tmp_path
    ):
        _stub_runtime(monkeypatch, tmp_path, disable_loopback_env=False)
        monkeypatch.setenv("GATEWAY_AUTH_TOKEN", "u" * 32)
        cfg_file = tmp_path / "gateway.yaml"
        cfg_file.write_text(
            yaml.safe_dump(
                {
                    "agents": {
                        "default": {"name": "default", "instructions": "Be helpful."}
                    },
                    "channels": {"local": {}},
                    "gateway": {
                        "host": "127.0.0.1",
                        "port": 8765,
                        "trusted_proxies": ["127.0.0.1"],
                        "auth": {
                            "trusted_proxy": {
                                "scopes_by_user": {"alice@example.com": ["read"]},
                            }
                        },
                    },
                }
            ),
            encoding="utf-8",
        )
        gateway = WebSocketGateway(config=GatewayConfig(host="127.0.0.1", port=8765))
        monkeypatch.setattr(gateway, "_create_agents_from_config", lambda *a, **k: None)
        await gateway.start_with_config(str(cfg_file))
        assert gateway.config.auth_token == "u" * 32

    def test_from_config_forwards_only_trusted_proxy_from_auth_preserving_env_tokens(
        self, monkeypatch, tmp_path
    ):
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
        monkeypatch.setenv("OP_TOKEN", "resolved-operator-secret-value-123456")
        cfg_file = tmp_path / "gateway.yaml"
        cfg_file.write_text(
            yaml.safe_dump(
                {
                    "agents": {
                        "default": {"name": "default", "instructions": "Be helpful."}
                    },
                    "channels": {"local": {}},
                    "gateway": {
                        "host": "127.0.0.1",
                        "port": 8765,
                        "trusted_proxies": ["10.0.0.1"],
                        "auth": {
                            "tokens": [
                                {"token": "${OP_TOKEN}", "scopes": ["read"]},
                            ],
                            "trusted_proxy": {
                                "scopes_by_user": {"alice@example.com": ["read"]},
                            },
                        },
                    },
                }
            ),
            encoding="utf-8",
        )
        gw = WebSocketGateway.from_config_file(str(cfg_file))
        assert gw.config.trusted_proxy_auth is not None
        assert gw.config.trusted_proxy_auth.authenticate("alice@example.com") is not None
        # Unresolved "${OP_TOKEN}" must NOT have been forwarded into auth_scopes.
        assert gw.config.auth_scopes is None or "${OP_TOKEN}" not in gw.config.auth_scopes


class TestTrustedProxyOperatorIsolation:
    @pytest.mark.asyncio
    async def test_v1_caller_key_and_owner_separate_operators_with_long_shared_prefix(
        self, monkeypatch, tmp_path
    ):
        prefix = "urn:oidc:corp-prod-eu-west-1:department-engineering:operator-" + "x" * 20
        alice_id = f"{prefix}-alice"
        bob_id = f"{prefix}-bob"
        assert alice_id[:64] == bob_id[:64]

        app, gateway = await _build_trusted_proxy_app(
            monkeypatch,
            tmp_path,
            scopes_by_user={
                alice_id: ["read", "write"],
                bob_id: ["read", "write"],
            },
        )
        proxied = _PeerInjectMiddleware(app, "10.0.0.5")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=proxied), base_url="http://gw.test"
        ) as client:
            r_alice = await client.post(
                "/v1/responses",
                headers={"X-Operator-Id": alice_id},
                json={"model": "agent-a", "input": "hello from alice", "store": True},
            )
            assert r_alice.status_code in (200, 202)
            alice_resp_id = r_alice.json()["id"]

            r_bob = await client.post(
                "/v1/responses",
                headers={"X-Operator-Id": bob_id},
                json={"model": "agent-a", "input": "hello from bob", "store": True},
            )
            assert r_bob.status_code in (200, 202)

            # Alice can read her own stored response; Bob cannot (404).
            r_alice_get = await client.get(
                f"/v1/responses/{alice_resp_id}",
                headers={"X-Operator-Id": alice_id},
            )
            assert r_alice_get.status_code == 200

            r_bob_get = await client.get(
                f"/v1/responses/{alice_resp_id}",
                headers={"X-Operator-Id": bob_id},
            )
            assert r_bob_get.status_code == 404

        # API sessions were created under distinct full operator owner keys.
        owners = {
            s._owner for s in gateway._sessions.values() if getattr(s, "_owner", None)
        }
        assert f"operator:{alice_id}" in owners
        assert f"operator:{bob_id}" in owners


class TestTrustedProxyWebSocketAndReload:
    @pytest.mark.asyncio
    async def test_websocket_trusted_proxy_accepts_listed_and_rejects_untrusted_or_unlisted(
        self, monkeypatch, tmp_path
    ):
        from starlette.testclient import TestClient
        from starlette.websockets import WebSocketDisconnect

        long_prefix = "urn:oidc:corp-prod-eu-west-1:department-engineering:operator-" + "y" * 20
        carol_id = f"{long_prefix}-carol"
        app, gateway = await _build_trusted_proxy_app(
            monkeypatch,
            tmp_path,
            scopes_by_user={
                "alice@example.com": ["admin"],
                carol_id: {"scopes": ["read"], "agents": ["agent-a"]},
            },
        )
        origin_hdr = {"Origin": "https://gw.example.com"}

        untrusted_client = TestClient(_PeerInjectMiddleware(app, "203.0.113.9"))
        with untrusted_client.websocket_connect(
            "/ws", headers={**origin_hdr, "X-Operator-Id": "alice@example.com"}
        ) as ws:
            err_frame = ws.receive_json()
            assert err_frame["code"] == "auth_required"
            with pytest.raises(WebSocketDisconnect) as exc_spoof:
                ws.receive_json()
            assert exc_spoof.value.code == 4003

        trusted_client = TestClient(_PeerInjectMiddleware(app, "10.0.0.5"))
        with trusted_client.websocket_connect(
            "/ws", headers={**origin_hdr, "X-Operator-Id": "mallory@example.com"}
        ) as ws:
            err_frame = ws.receive_json()
            assert err_frame["code"] == "auth_required"
            with pytest.raises(WebSocketDisconnect) as exc_unlisted:
                ws.receive_json()
            assert exc_unlisted.value.code == 4003

        with trusted_client.websocket_connect(
            "/ws", headers={**origin_hdr, "X-Operator-Id": carol_id}
        ):
            assert len(gateway._clients) == 1
            client_id = next(iter(gateway._clients))
            assert gateway._client_scopes[client_id] == ["read"]
            assert gateway._client_agents[client_id] == ["agent-a"]
            # Full untruncated identity is used as the WS owner key
            assert gateway._client_principals[client_id] == f"operator:{carol_id}"

    @pytest.mark.asyncio
    async def test_reload_validates_policy_honours_removal_and_closes_removed_operator_ws(
        self, monkeypatch, tmp_path
    ):
        _stub_runtime(monkeypatch, tmp_path, disable_loopback_env=False)
        cfg_file = tmp_path / "gateway.yaml"
        base_sections = {
            "agents": {"default": {"name": "default", "instructions": "Be helpful."}},
            "channels": {"local": {}},
        }
        initial = {
            **base_sections,
            "gateway": {
                "host": "127.0.0.1",
                "port": 8765,
                "trusted_proxies": ["127.0.0.1"],
                "auth": {
                    "trusted_proxy": {
                        "scopes_by_user": {
                            "alice@example.com": ["admin"],
                            "bob@example.com": ["read"],
                        }
                    }
                },
            },
        }
        cfg_file.write_text(yaml.safe_dump(initial), encoding="utf-8")
        gateway = WebSocketGateway(config=GatewayConfig(host="127.0.0.1", port=8765))
        monkeypatch.setattr(gateway, "_create_agents_from_config", lambda *a, **k: None)
        monkeypatch.setattr(gateway, "start_channels", AsyncMock())
        monkeypatch.setattr(gateway, "stop_channels", AsyncMock())
        gateway._channel_bots["local"] = object()
        await gateway.start_with_config(str(cfg_file))

        class _WS:
            code = None

            async def send_json(self, data):
                pass

            async def close(self, code=None, reason=None):
                self.code = code

        ws_alice, ws_bob = _WS(), _WS()
        gateway._clients["ws-alice"] = ws_alice
        gateway._clients["ws-bob"] = ws_bob
        gateway._client_scopes["ws-alice"] = ["admin"]
        gateway._client_scopes["ws-bob"] = ["read"]
        gateway._client_principals["ws-alice"] = "operator:alice@example.com"
        gateway._client_principals["ws-bob"] = "operator:bob@example.com"
        gateway._client_proxy_identities["ws-alice"] = "alice@example.com"
        gateway._client_proxy_identities["ws-bob"] = "bob@example.com"

        # 1. Invalid reload (quoted "false" allow_unlisted) is rejected; live policy stays intact.
        bad = {
            **base_sections,
            "gateway": {
                "host": "127.0.0.1",
                "port": 8765,
                "trusted_proxies": ["127.0.0.1"],
                "auth": {
                    "trusted_proxy": {
                        "allow_unlisted": "false",
                        "scopes_by_user": {"alice@example.com": ["admin"]},
                    }
                },
            },
        }
        cfg_file.write_text(yaml.safe_dump(bad), encoding="utf-8")
        await gateway.reload_config(str(cfg_file))
        assert gateway.config.trusted_proxy_auth is not None
        assert gateway.config.trusted_proxy_auth.authenticate("bob@example.com") is not None
        assert ws_alice.code is None and ws_bob.code is None

        # 2. Removing bob from scopes_by_user closes ONLY bob's WebSocket.
        revoked_bob = {
            **base_sections,
            "gateway": {
                "host": "127.0.0.1",
                "port": 8765,
                "trusted_proxies": ["127.0.0.1"],
                "auth": {
                    "trusted_proxy": {
                        "scopes_by_user": {"alice@example.com": ["admin"]},
                    }
                },
            },
        }
        cfg_file.write_text(yaml.safe_dump(revoked_bob), encoding="utf-8")
        await gateway.reload_config(str(cfg_file))
        assert ws_bob.code is not None
        assert ws_alice.code is None
        assert gateway.config.trusted_proxy_auth.authenticate("bob@example.com") is None
        assert gateway.config.trusted_proxy_auth.authenticate("alice@example.com") is not None

        # 3. Removing gateway.auth.trusted_proxy disables proxy mode and closes alice's WS.
        removed = {**base_sections, "gateway": {"host": "127.0.0.1", "port": 8765}}
        cfg_file.write_text(yaml.safe_dump(removed), encoding="utf-8")
        await gateway.reload_config(str(cfg_file))
        assert gateway.config.trusted_proxy_auth is None
        assert ws_alice.code is not None


class TestTrustedProxySchemaAndDoctor:
    def test_schema_accepts_gateway_auth_trusted_proxy_and_rejects_flat_keys(self):
        ok = GatewayConfigSchema(
            agents={"default": {"name": "default", "instructions": "Be helpful."}},
            channels={"local": {}},
            gateway={
                "host": "0.0.0.0",
                "trusted_proxies": ["10.0.0.1"],
                "auth": {
                    "trusted_proxy": {
                        "identity_header": "X-Auth-Request-Email",
                        "scopes_by_user": {
                            "alice@example.com": ["admin"],
                            "carol@example.com": {
                                "scopes": ["read"],
                                "agents": ["agent-a"],
                            },
                        },
                        "allow_unlisted": False,
                        "default_scopes": [],
                    }
                },
            },
        )
        assert ok.gateway is not None

        with pytest.raises(Exception):
            GatewayConfigSchema(
                agents={"default": {"name": "default", "instructions": "Be helpful."}},
                channels={"local": {}},
                gateway={"trusted_proxy_auth": {"scopes_by_user": {}}},
            )

        with pytest.raises(Exception):
            GatewayConfigSchema(
                agents={"default": {"name": "default", "instructions": "Be helpful."}},
                channels={"local": {}},
                gateway={"auth_mode": "trusted-proxy"},
            )

        with pytest.raises(Exception):
            GatewayConfigSchema(
                agents={"default": {"name": "default", "instructions": "Be helpful."}},
                channels={"local": {}},
                gateway={
                    "auth": {
                        "trusted_proxy": {
                            "allow_unlisted": "false",
                        }
                    }
                },
            )

    def test_gateway_doctor_accepts_trusted_proxy_without_token(
        self, monkeypatch, tmp_path
    ):
        monkeypatch.delenv("GATEWAY_AUTH_TOKEN", raising=False)
        cfg_file = tmp_path / "gateway.yaml"
        cfg_file.write_text(
            yaml.safe_dump(
                {
                    "gateway": {
                        "host": "0.0.0.0",
                        "trusted_proxies": ["10.0.0.1"],
                        "auth": {
                            "trusted_proxy": {
                                "scopes_by_user": {"alice@example.com": ["admin"]},
                            }
                        },
                    }
                }
            ),
            encoding="utf-8",
        )
        assert _check_gateway_secret_strength(str(cfg_file)) is None

        # Without trusted_proxies, doctor reports a startup error.
        bad_file = tmp_path / "bad_gateway.yaml"
        bad_file.write_text(
            yaml.safe_dump(
                {
                    "gateway": {
                        "host": "0.0.0.0",
                        "auth": {
                            "trusted_proxy": {
                                "scopes_by_user": {"alice@example.com": ["admin"]},
                            }
                        },
                    }
                }
            ),
            encoding="utf-8",
        )
        err = _check_gateway_secret_strength(str(bad_file))
        assert err is not None and "trusted_proxies" in err
