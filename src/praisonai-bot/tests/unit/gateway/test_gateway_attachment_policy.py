"""Issue #7100: the gateway must not advertise attachment capacity it cannot honour.

The ``/ws`` server has no attachment store, no upload handlers and does not
forward ``message`` attachments to the agent, so ``hello_ok.policy`` must not
carry the ``AttachmentConfig`` ceilings, even though the config enables them by
default.
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List

import pytest

from praisonaiagents.gateway import GatewayConfig, SessionConfig
from praisonaiagents.gateway.config import AttachmentConfig
from praisonai_bot.gateway.server import WebSocketGateway

_ATTACHMENT_KEYS = {
    "max_attachment_bytes",
    "max_attachments",
    "chunk_bytes",
    "allowed_attachment_types",
}


@pytest.fixture(autouse=True)
def _isolate_gateway_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("GATEWAY_AUTH_TOKEN", "test-attachment-policy-token")


class _CaptureWS:
    def __init__(self) -> None:
        self.sent: List[Dict[str, Any]] = []
        self._queue: asyncio.Queue[Dict[str, Any]] = asyncio.Queue()

    async def send_json(self, data: Dict[str, Any]) -> None:
        copy = dict(data)
        self.sent.append(copy)
        self._queue.put_nowait(copy)

    async def next_frame(self, timeout: float = 2.0) -> Dict[str, Any]:
        return await asyncio.wait_for(self._queue.get(), timeout=timeout)

    async def close(self, code: int | None = None, reason: str | None = None) -> None:
        pass


class _EchoAgent:
    async def achat(self, content: str) -> str:
        return content


async def _hello_policy(config: GatewayConfig) -> Dict[str, Any]:
    gw = WebSocketGateway(config=config)
    gw._agents["a1"] = _EchoAgent()
    ws = _CaptureWS()
    gw._clients["c-1"] = ws
    await gw._handle_client_message("c-1", {"type": "hello", "agent_id": "a1"})
    frame = await ws.next_frame()
    assert frame["type"] == "hello_ok"
    return frame["policy"]


@pytest.mark.asyncio
async def test_default_config_does_not_advertise_attachments():
    config = GatewayConfig(session_config=SessionConfig(persist=False))
    assert config.attachments.enabled  # enabled by default in the config...
    policy = await _hello_policy(config)
    # ...but nothing ingests attachments, so nothing is advertised.
    assert _ATTACHMENT_KEYS.isdisjoint(policy)
    assert "max_payload" in policy and "heartbeat_ms" in policy


@pytest.mark.asyncio
async def test_explicit_attachment_config_is_not_advertised_without_a_store():
    config = GatewayConfig(
        session_config=SessionConfig(persist=False),
        attachments=AttachmentConfig(
            max_attachment_bytes=2048, max_attachments=3, allowed_types=["image/"]
        ),
    )
    policy = await _hello_policy(config)
    assert _ATTACHMENT_KEYS.isdisjoint(policy)


class _RecordingAgent:
    def __init__(self) -> None:
        self.seen: List[str] = []

    async def achat(self, content: str) -> str:
        self.seen.append(content)
        return "answer"


@pytest.mark.asyncio
async def test_message_with_attachments_is_refused_instead_of_losing_the_files():
    gw = WebSocketGateway(config=GatewayConfig(session_config=SessionConfig(persist=False)))
    agent = _RecordingAgent()
    gw._agents["a1"] = agent
    ws = _CaptureWS()
    gw._clients["c-1"] = ws
    await gw._handle_client_message("c-1", {"type": "hello", "agent_id": "a1"})
    assert (await ws.next_frame())["type"] == "hello_ok"

    await gw._handle_client_message("c-1", {
        "type": "message", "content": "summarise this", "request_id": "r1",
        "attachments": [{"filename": "a.pdf", "content": "x"}],
    })
    frame = await ws.next_frame()
    assert (frame["type"], frame.get("code")) == ("error", "attachments_unsupported")
    assert frame["request_id"] == "r1"
    assert agent.seen == []

    # The refused frame did not use up the request id, and an empty list is fine.
    await gw._handle_client_message("c-1", {
        "type": "message", "content": "plain text", "request_id": "r1", "attachments": [],
    })
    for _ in range(100):
        if agent.seen:
            break
        await asyncio.sleep(0.02)
    assert agent.seen == ["plain text"]


def test_refused_attachments_do_not_close_the_connection(monkeypatch):
    """Over the real /ws loop: more refused messages than the flood guard allows."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    from starlette.testclient import TestClient

    lock = SimpleNamespace(acquire_lock=Mock(return_value=True), release_lock=Mock())
    monkeypatch.setattr("praisonai_bot.gateway.port_utils.GatewayPIDLock", lambda **kw: lock)
    monkeypatch.setattr("praisonai_bot.gateway.port_utils.check_port_available", lambda *a: (True, None))
    server = SimpleNamespace(serve=AsyncMock(), should_exit=False)

    def capture(config):
        server.app = config.app
        return server

    monkeypatch.setattr("uvicorn.Server", capture)
    token = "test-attachment-policy-token"
    config = GatewayConfig(
        auth_token=token, max_unauthorized_frames=3, session_config=SessionConfig(persist=False))
    gw = WebSocketGateway(config=config)
    agent = _RecordingAgent()
    gw._agents["a1"] = agent
    asyncio.run(gw.start())

    with TestClient(server.app, base_url="http://127.0.0.1:8765") as client:
        with client.websocket_connect("/ws", headers={"Authorization": f"Bearer {token}"}) as ws:
            ws.send_json({"type": "hello", "agent_id": "a1"})
            assert ws.receive_json()["type"] == "hello_ok"
            for _ in range(5):
                ws.send_json({"type": "message", "content": "x", "attachments": [{"filename": "a"}]})
                assert ws.receive_json()["code"] == "attachments_unsupported"
            ws.send_json({"type": "message", "content": "plain text"})
            while ws.receive_json().get("content") != "answer":
                pass
    assert agent.seen == ["plain text"]
