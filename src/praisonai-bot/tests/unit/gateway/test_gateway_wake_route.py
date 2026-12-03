"""Scale-to-zero wake path is served (Issue #6720).

``scale_to_zero.wake_url`` advertises ``/_wake``; the gateway must serve it
behind the admin-scoped guard and resume from dormancy. Channel inbound must
also end dormancy so the idle loop re-arms.
"""

import asyncio
import hmac
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

pytest.importorskip("starlette")
pytest.importorskip("uvicorn")

from praisonaiagents.gateway.config import GatewayConfig
from praisonai_bot.gateway.exec_approval import ExecApprovalManager
from praisonai_bot.gateway.server import WebSocketGateway

TOKEN = "wake-route-test-token-0123456789"


async def _build(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.delenv("GATEWAY_AUTH_TOKEN", raising=False)
    monkeypatch.setenv("ALLOW_LOOPBACK_BYPASS", "false")
    manager = ExecApprovalManager(durable=False)
    monkeypatch.setattr(
        "praisonai_bot.gateway.exec_approval.get_exec_approval_manager", lambda: manager
    )
    monkeypatch.setattr(
        "praisonai_bot.gateway.port_utils.check_port_available", lambda *a: (True, None)
    )
    lock = SimpleNamespace(acquire_lock=Mock(return_value=True), release_lock=Mock())
    monkeypatch.setattr("praisonai_bot.gateway.port_utils.GatewayPIDLock", lambda **kw: lock)
    server = SimpleNamespace(serve=AsyncMock(), should_exit=False)

    def capture(config):
        server.app = config.app
        return server

    monkeypatch.setattr("uvicorn.Server", capture)
    gateway = WebSocketGateway(config=GatewayConfig(auth_token=TOKEN))
    await gateway.start()
    return gateway, server.app


async def _post_wake(app, headers):
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 50000))
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as c:
        return await c.post("/_wake", headers=headers)


def test_wake_route_resumes_dormant_gateway(monkeypatch, tmp_path):
    async def scenario():
        gateway, app = await _build(monkeypatch, tmp_path)
        await gateway._quiesce("idle")
        assert gateway._is_dormant is True

        denied = await _post_wake(app, {})
        assert denied.status_code in (401, 403)
        assert gateway._is_dormant is True

        auth = {"Authorization": f"Bearer {TOKEN}"}
        first = await _post_wake(app, auth)
        assert first.status_code == 200
        assert first.json() == {"status": "awake", "was_dormant": True}
        assert gateway._is_dormant is False

        again = await _post_wake(app, auth)
        assert again.json() == {"status": "awake", "was_dormant": False}

    asyncio.run(scenario())


def test_verified_webhook_ends_dormancy(monkeypatch, tmp_path):
    from praisonai_bot.bots.webhook import WebhookBot

    async def scenario():
        gateway, app = await _build(monkeypatch, tmp_path)
        bot = WebhookBot(verify={"hmac": {"header": "X-Signature", "secret": "test-secret"}})
        bot._dispatch = AsyncMock()
        gateway._inject_routing_handler("demo", bot)
        gateway._maybe_mount_shared_webhook("demo", bot)
        await gateway._quiesce("idle")
        body = b'{"action": "test"}'
        signature = hmac.digest(b"test-secret", body, "sha256").hex()
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as client:
            denied = await client.post("/webhooks/demo", content=body)
            assert denied.status_code == 401
            assert gateway._is_dormant
            accepted = await client.post(
                "/webhooks/demo", content=body, headers={"X-Signature": f"sha256={signature}"}
            )
        assert accepted.status_code == 200
        assert not gateway._is_dormant
        bot._dispatch.assert_awaited_once()

    asyncio.run(scenario())
