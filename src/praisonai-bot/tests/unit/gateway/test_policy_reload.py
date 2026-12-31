"""A config reload applies a changed ``gateway.auth.tokens`` / ``auth_scopes`` policy."""

import asyncio
from unittest.mock import AsyncMock

import pytest

pytest.importorskip("starlette")

from praisonaiagents.gateway.config import GatewayConfig

TOKEN = "shared-token-0123456789"
VIEWER, OPS = "viewer-token-0123456789", "ops-token-0123456789ab"
ADMIN = "admin-token-0123456789"


class _WS:
    code = None

    async def send_json(self, data):
        pass

    async def close(self, code=None, reason=None):
        self.code = code


def _reload(monkeypatch, tmp_path, before, after, connected):
    """Run a gateway on ``before``, reload ``after``; return it and the closed clients."""
    import yaml

    from praisonai_bot.gateway.server import WebSocketGateway, _token_principal

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("OPS_TOKEN", OPS)
    monkeypatch.delenv("UNSET_TOKEN", raising=False)
    path = tmp_path / "gateway.yaml"

    def write(auth):
        path.write_text(yaml.safe_dump({
            "gateway": auth, "agents": {"support": {"instructions": "x"}},
            "channels": {"telegram": {"token": "t", "routes": {"default": "support"}}},
        }))

    async def scenario():
        gateway = WebSocketGateway(config=GatewayConfig(auth_token=TOKEN))
        monkeypatch.setattr(gateway, "start_channels", AsyncMock())
        monkeypatch.setattr(gateway, "stop_channels", AsyncMock())
        gateway._channel_bots["telegram"] = object()
        write(before)
        await gateway.reload_config(str(path))
        gateway.config.auth_scopes = gateway._yaml_operator_policy(gateway._loaded_config["gateway"])
        clients = {}
        for token in connected:
            clients[token] = gateway._clients[token] = _WS()
            gateway._client_scopes[token] = gateway.config.resolve_scopes(token)
            gateway._client_principals[token] = _token_principal(token) if gateway.config.auth_scopes else None
        write(after)
        await gateway.reload_config(str(path))
        return gateway, {token for token, ws in clients.items() if ws.code is not None}

    return asyncio.run(scenario())


def test_reload_revokes_one_token_and_leaves_the_others(monkeypatch, tmp_path):
    gateway, closed = _reload(
        monkeypatch, tmp_path,
        {"auth_scopes": {VIEWER: ["read"], "${OPS_TOKEN}": ["read", "write"], ADMIN: ["admin"]}},
        {"auth_scopes": {"${OPS_TOKEN}": ["read"], ADMIN: ["admin"]}},
        [VIEWER, OPS, ADMIN],
    )
    assert closed == {VIEWER, OPS}  # removed, and its scopes changed
    assert gateway.config.resolve_scopes(VIEWER) == []
    assert gateway.config.resolve_scopes(OPS) == ["read"]


def test_reload_that_adds_a_policy_ends_unlimited_sessions(monkeypatch, tmp_path):
    gateway, closed = _reload(monkeypatch, tmp_path, {}, {"auth": {"tokens": [{"token": ADMIN, "scopes": ["admin"]}]}}, [TOKEN])
    assert closed == {TOKEN}
    assert gateway.config.resolve_scopes(TOKEN) == []


def test_reload_rejects_a_policy_with_only_unset_tokens(monkeypatch, tmp_path):
    gateway, closed = _reload(
        monkeypatch, tmp_path, {"auth_scopes": {ADMIN: ["admin"]}}, {"auth_scopes": {"${UNSET_TOKEN}": ["admin"]}}, [ADMIN],
    )
    assert closed == set()
    assert gateway.config.auth_scopes == {ADMIN: ["admin"]}


def test_reload_without_a_policy_change_closes_nothing(monkeypatch, tmp_path):
    policy = {"auth_scopes": {TOKEN: ["read", "write"]}}
    gateway, closed = _reload(monkeypatch, tmp_path, policy, {**policy, "drain_timeout": 5}, [TOKEN])
    assert closed == set()
    assert gateway.config.resolve_scopes(TOKEN) == ["read", "write"]
