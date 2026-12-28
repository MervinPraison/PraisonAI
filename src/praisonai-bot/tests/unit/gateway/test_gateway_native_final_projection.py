"""Native final-response projection coverage (Issue #8677).

The gateway stores the agent's response as a transcript row and separately
delivers ``{"type": "response", "status": "final", ...}``. This test pins the
end-to-end contract: the final frame carries the stored row's ``message_id``
and ``request_id``, and ``GatewayClient.project()`` renders one final answer
from live delivery, replay and a subsequent snapshot.
"""

import asyncio
import json
import sys
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO_ROOT / "src" / "praisonai"))
sys.path.insert(0, str(REPO_ROOT / "src" / "praisonai-agents"))
sys.path.insert(0, str(REPO_ROOT / "src" / "praisonai-bot"))

from praisonai_bot.gateway.server import WebSocketGateway


def _load_client_module(monkeypatch, request):
    """Import GatewayClient, stubbing only the optional websockets transport."""
    prior_client = sys.modules.get("praisonai_bot.gateway.client")
    try:
        import websockets  # noqa: F401
        stubbed = False
    except ImportError:
        stubbed = True
        stub = types.ModuleType("websockets")

        class ConnectionClosed(Exception):
            pass

        stub.ConnectionClosed = ConnectionClosed
        stub.connect = None
        stub.__version__ = "15.0"
        stub.__path__ = []
        client_stub = types.ModuleType("websockets.client")
        client_stub.WebSocketClientProtocol = object
        stub.client = client_stub
        monkeypatch.setitem(sys.modules, "websockets", stub)
        monkeypatch.setitem(sys.modules, "websockets.client", client_stub)
    monkeypatch.delitem(sys.modules, "praisonai_bot.gateway.client", raising=False)
    if stubbed:
        # Do not leak the stub-backed client into other tests in the same run.
        def _restore_client():
            if prior_client is None:
                sys.modules.pop("praisonai_bot.gateway.client", None)
            else:
                sys.modules["praisonai_bot.gateway.client"] = prior_client

        request.addfinalizer(_restore_client)
    import praisonai_bot.gateway.client as client_mod

    return client_mod


@pytest.fixture(autouse=True)
def _isolated_gateway_home(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.delenv("GATEWAY_AUTH_TOKEN", raising=False)


class _FrameWS:
    """Minimal WebSocket stand-in that replays a fixed frame sequence."""

    def __init__(self, frames):
        self._frames = list(frames)
        self.closed = False

    async def send(self, raw):
        return None

    async def recv(self):
        if self._frames:
            return json.dumps(self._frames.pop(0))
        await asyncio.sleep(3600)

    async def close(self):
        self.closed = True


async def _make_server_turn(request_id="q-8677", answer="answer"):
    """Run one deterministic turn and return (gateway, session, sent frames)."""
    gw = WebSocketGateway()
    sent = []
    final_ready = asyncio.Event()

    def _capture_offer(client_id, payload):
        sent.append(payload)
        if payload.get("type") == "response" and payload.get("status") == "final":
            final_ready.set()
        return True

    async def _fake_drive(session, agent, content, controller, timeout, **kwargs):
        return answer

    gw._offer_or_coro = _capture_offer
    gw._drive_turn = _fake_drive
    session = gw.create_session("agent-8677", client_id="client-8677")
    gw._client_sessions["client-8677"] = session.session_id
    gw._agents[session.agent_id] = object()

    await gw._handle_client_message(
        "client-8677",
        {"type": "message", "content": "hi", "request_id": request_id},
    )
    await asyncio.wait_for(final_ready.wait(), timeout=2.0)
    return gw, session, sent


@pytest.mark.asyncio
async def test_final_frame_carries_stored_message_id_and_request_id():
    _gw, session, sent = await _make_server_turn()
    finals = [p for p in sent if p.get("type") == "response" and p.get("status") == "final"]
    assert len(finals) == 1
    final = finals[0]
    rows = session.get_messages()
    response_row = next(r for r in rows if r.sender_id == session.agent_id)
    assert final["message_id"] == response_row.message_id
    assert final["content"] == response_row.content == "answer"
    assert final["request_id"] == response_row.metadata.get("request_id") == "q-8677"
    assert final["sender_id"] == response_row.sender_id


@pytest.mark.asyncio
async def test_gateway_client_project_renders_final_then_snapshot_once(monkeypatch, request):
    client_mod = _load_client_module(monkeypatch, request)
    GatewayClient = client_mod.GatewayClient
    _gw, session, sent = await _make_server_turn()
    final = next(p for p in sent if p.get("status") == "final")
    snapshot = session.get_snapshot()
    # Deliver an intermediate acknowledgement, then the final frame, then a
    # resync snapshot carrying the same stored transcript row.
    ack = {
        "type": "response",
        "status": "accepted",
        "cursor": final["cursor"] - 1,
        "seq": final["seq"] - 1,
        "session_id": session.session_id,
    }
    ws = _FrameWS([ack, final, {"type": "snapshot", "state": snapshot}])

    client = GatewayClient(url="ws://localhost:8765", agent_id="agent-8677")
    client._session_id = session.session_id
    client._cursor = ack["cursor"] - 1
    client._running = True
    client._ws = ws

    receive_task = asyncio.create_task(client._receive_loop())
    states = []
    try:
        async for state in client.project():
            states.append(state)
            if len(states) == 3:
                break
    finally:
        client._running = False
        receive_task.cancel()
        try:
            await receive_task
        except asyncio.CancelledError:
            pass

    assert len(states) == 3
    assert states[0].entries == ()  # intermediate acknowledgement stays out
    for state in states[1:]:
        assert not state.has_transport_gap
        assert [m.content for m in state.entries].count("answer") == 1
        assert [m.message_id for m in state.entries].count(final["message_id"]) == 1
    # The subsequent snapshot seeds the user prompt too, with the final row
    # still de-duplicated by its stored message_id.
    assert [m.content for m in states[2].entries] == ["hi", "answer"]
