"""Planned-restart notice to connected clients (Issue #8066)."""

import json

import pytest

from praisonaiagents.gateway import DrainNotice, EventType, GatewayCloseCode, GatewayConfig
from praisonai_bot.gateway.client import GatewayClient
from praisonai_bot.gateway.server import WebSocketGateway


class _RecordingWS:
    def __init__(self, log):
        self.log = log
        self.sent = []
        self.close_code = None
        self.close_reason = None

    async def send_json(self, data):
        self.sent.append(data)
        self.log.append(("send", data.get("type")))

    async def close(self, code=None, reason=None):
        self.close_code = code
        self.close_reason = reason
        self.log.append(("close", reason))


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


def _gateway_with_client(log):
    gateway = WebSocketGateway(config=GatewayConfig(auth_token="tmp"))
    ws = _RecordingWS(log)
    gateway.add_client("c1", ws)
    gateway._is_running = True
    return gateway, ws


@pytest.mark.asyncio
async def test_stop_announces_drain_before_closing(isolated):
    log = []
    gateway, ws = _gateway_with_client(log)

    await gateway.stop(drain_timeout=0.1)

    assert log[0] == ("send", EventType.GATEWAY_DRAINING.value)
    assert log[-1] == ("close", GatewayCloseCode.RESTARTING.value)
    assert ws.close_code == 1012
    notice = DrainNotice.from_dict(ws.sent[0]["data"])
    assert notice.phase == "draining"
    assert notice.reason == "shutdown"
    assert notice.deadline_ms is not None


@pytest.mark.asyncio
async def test_stop_forwards_caller_notice(isolated):
    log = []
    gateway, ws = _gateway_with_client(log)

    await gateway.stop(
        drain_timeout=0.1,
        notice=DrainNotice(reason="deploy", resume_after_ms=15_000),
    )

    assert ws.sent[0]["data"]["reason"] == "deploy"
    assert ws.sent[0]["data"]["resume_after_ms"] == 15_000


class _FrameWS:
    def __init__(self, frame):
        self._frame = frame
        self.closed = False

    async def recv(self):
        self.closed = True
        return json.dumps(self._frame)

    async def send(self, data):
        pass

    async def close(self):
        self.closed = True


@pytest.mark.asyncio
async def test_client_holds_reconnect_for_resume_hint():
    client = GatewayClient(url="ws://test", agent_id="a1")
    seen = []
    client.on_going_away = seen.append
    client._ws = _FrameWS({
        "type": EventType.GATEWAY_DRAINING.value,
        "data": {"phase": "draining", "reason": "deploy", "resume_after_ms": 15_000},
    })

    await client._receive_loop()

    assert seen and seen[0].reason == "deploy"
    assert client.drain_notice.resume_after_ms == 15_000
    assert client._calculate_backoff() >= 15.0
    # The hint is consumed once; later attempts use normal backoff.
    assert client._calculate_backoff() < 15.0
    event = client._event_queue.get_nowait()
    assert event.type == EventType.GATEWAY_DRAINING.value


@pytest.mark.asyncio
async def test_client_ignores_malformed_hint():
    client = GatewayClient(url="ws://test", agent_id="a1")
    client._ws = _FrameWS({"type": EventType.GATEWAY_DRAINING.value, "data": "junk"})

    await client._receive_loop()

    assert client.drain_notice.phase == "draining"
    assert client.drain_notice.resume_after_ms is None
    assert client._retry_after is None
