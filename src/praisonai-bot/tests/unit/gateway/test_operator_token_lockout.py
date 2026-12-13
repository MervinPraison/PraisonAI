"""Failed operator-token attempts are rate limited per source (Issue #7574)."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

pytest.importorskip("starlette")
pytest.importorskip("uvicorn")

from praisonaiagents.gateway.config import GatewayConfig
from praisonai_bot.gateway.server import WebSocketGateway


TOKEN = "test-operator-lockout-token"
REMOTE = ("203.0.113.5", 40000)
OTHER = ("203.0.113.9", 40000)


async def build_app(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("ALLOW_LOOPBACK_BYPASS", "false")
    monkeypatch.setenv("GATEWAY_AUTH_TOKEN", TOKEN)
    monkeypatch.setattr("praisonai_bot.gateway.port_utils.check_port_available", lambda *a: (True, None))
    lock = SimpleNamespace(acquire_lock=Mock(return_value=True), release_lock=Mock())
    monkeypatch.setattr("praisonai_bot.gateway.port_utils.GatewayPIDLock", lambda **kw: lock)
    server = SimpleNamespace(serve=AsyncMock(), should_exit=False)

    def capture_server(config):
        server.app = config.app
        return server

    monkeypatch.setattr("uvicorn.Server", capture_server)
    gateway = WebSocketGateway(config=GatewayConfig(auth_token=TOKEN))
    await gateway.start()
    return server.app


def _client(app, peer):
    transport = httpx.ASGITransport(app=app, client=peer)
    return httpx.AsyncClient(transport=transport, base_url="http://gateway")


def test_repeated_bad_tokens_lock_out_the_source(monkeypatch, tmp_path):
    async def scenario():
        app = await build_app(monkeypatch, tmp_path)
        good = {"Authorization": f"Bearer {TOKEN}"}
        bad = {"Authorization": "Bearer wrong-token"}
        async with _client(app, REMOTE) as client:
            # Successful requests do not consume the failure budget.
            for _ in range(15):
                assert (await client.get("/info", headers=good)).status_code == 200
            for _ in range(10):
                assert (await client.get("/info", headers=bad)).status_code == 403
            locked = await client.get("/info", headers=bad)
            assert locked.status_code == 403  # 11th failure trips the lockout
            locked = await client.get("/info", headers=good)
            assert locked.status_code == 429
            assert int(locked.headers["Retry-After"]) > 0
            # The legacy ?token= path shares the same gate.
            assert (await client.get(f"/info?token={TOKEN}")).status_code == 429
        async with _client(app, OTHER) as other:
            assert (await other.get("/info", headers=good)).status_code == 200

    asyncio.run(scenario())


def test_direct_loopback_peer_is_never_locked_out(monkeypatch, tmp_path):
    async def scenario():
        app = await build_app(monkeypatch, tmp_path)
        async with _client(app, ("127.0.0.1", 40000)) as client:
            for _ in range(15):
                bad = await client.get("/info", headers={"Authorization": "Bearer wrong"})
                assert bad.status_code == 403
            good = await client.get("/info", headers={"Authorization": f"Bearer {TOKEN}"})
            assert good.status_code == 200

    asyncio.run(scenario())
