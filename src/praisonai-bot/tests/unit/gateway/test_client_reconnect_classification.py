"""Tests for terminal-vs-transient connect-error handling in GatewayClient.

Covers Issue #2984: the reconnect loop must stop on non-recoverable
auth/pairing/protocol/config failures (surfacing the server's structured
``code``/``next_step``) instead of retrying forever, and must honour a
server-supplied ``retry_after`` as a backoff floor for transient failures.
"""

from __future__ import annotations

import asyncio
import json
from contextlib import suppress

import pytest

from praisonaiagents.gateway import (
    ConnectErrorCode,
    GatewayConfig,
    GatewayEvent,
    GatewayMessage,
    SessionConfig,
    is_recoverable,
)
from praisonai_bot.gateway.client import (
    BackoffConfig,
    GatewayClient,
    GatewayConnectError,
)
from praisonai_bot.gateway.server import WebSocketGateway


# ---------------------------------------------------------------------------
# Core classifier
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "code",
    [
        ConnectErrorCode.AUTH_REQUIRED,
        ConnectErrorCode.AUTH_UNAUTHORIZED,
        ConnectErrorCode.PROTOCOL_UNSUPPORTED,
        ConnectErrorCode.PAIRING_REQUIRED,
        ConnectErrorCode.AGENT_NOT_FOUND,
        ConnectErrorCode.ORIGIN_NOT_ALLOWED,
        ConnectErrorCode.CONFIGURATION_ERROR,
    ],
)
def test_terminal_codes_are_not_recoverable(code):
    assert is_recoverable(code) is False


@pytest.mark.parametrize(
    "code",
    [ConnectErrorCode.RATE_LIMITED],
)
def test_transient_codes_are_recoverable(code):
    assert is_recoverable(code) is True


def test_is_recoverable_accepts_string_values():
    assert is_recoverable("auth_unauthorized") is False
    assert is_recoverable("rate_limited") is True


def test_is_recoverable_unknown_code_fails_open():
    # Unknown/future code: retry rather than wrongly stranding the client.
    assert is_recoverable("some_future_code") is True


# ---------------------------------------------------------------------------
# Client handshake behaviour
# ---------------------------------------------------------------------------

class _FakeWebSocket:
    """Minimal fake WebSocket that replies to the join with a preset frame."""

    def __init__(self, response: dict):
        self._response = response
        self.closed = False
        self.sent: list = []

    async def send(self, data):
        self.sent.append(data)

    async def recv(self):
        return json.dumps(self._response)

    async def close(self):
        self.closed = True


def _client_with_response(monkeypatch, response: dict) -> GatewayClient:
    client = GatewayClient(url="ws://test", agent_id="a1")

    async def _fake_connect(url, *args, **kwargs):
        return _FakeWebSocket(response)

    import praisonai_bot.gateway.client as client_mod

    monkeypatch.setattr(client_mod.websockets, "connect", _fake_connect)
    return client


@pytest.mark.asyncio
@pytest.mark.parametrize("reply_type,server_cursor,requested_cursor,resync_required", [
    ("hello_ok", 9, 4, False),
    ("joined", 9, 4, False),
    ("joined", 2, 4, False),
    ("hello_ok", 2, 4, True),
    ("hello_ok", 9, 0, False),
])
async def test_reconnect_retries_from_last_consumed_cursor(
    monkeypatch, reply_type, server_cursor, requested_cursor, resync_required,
):
    ack = {"type": reply_type, "session_id": "session", "cursor": server_cursor, "sequence": 21}
    if resync_required:
        ack["resync_required"] = True
    client = _client_with_response(monkeypatch, ack)
    client._session_id = "session"
    client._cursor = requested_cursor

    await client._connect_once()
    # This socket drops after the handshake, before replay or snapshot arrives.
    await client._ws.close()
    await client._connect_once()
    expected_resume = requested_cursor if resync_required else min(requested_cursor, server_cursor)
    assert json.loads(client._ws.sent[0])["since"] == expected_resume

    if resync_required:
        frame = {"type": "snapshot", "state": {"event_cursor": server_cursor, "sequence": 21}}
        consumed_cursor = server_cursor
    else:
        consumed_cursor = expected_resume + 1
        event = GatewayEvent(type="status", sequence=22, data={"cursor": consumed_cursor})
        frame = {"type": "replay", "event": event.to_dict()}

    async def receive_last_frame():
        await client._ws.close()
        return json.dumps(frame)

    monkeypatch.setattr(client._ws, "recv", receive_last_frame)
    await client._receive_loop()
    await client._connect_once()
    assert json.loads(client._ws.sent[0])["since"] == consumed_cursor


@pytest.mark.asyncio
async def test_live_gateway_frames_advance_their_own_session_cursor(monkeypatch):
    gateway = WebSocketGateway(config=GatewayConfig(session_config=SessionConfig(persist=False)))
    session = gateway.create_session("a1")
    client = _client_with_response(
        monkeypatch, {"type": "hello_ok", "session_id": session.session_id, "cursor": 0, "sequence": 21}
    )
    await client._connect_once()
    socket = client._ws
    frames = asyncio.Queue()

    async def receive_frame():
        frame = await frames.get()
        if frames.empty():
            await socket.close()
        return json.dumps(frame)

    monkeypatch.setattr(socket, "recv", receive_frame)
    socket.send_json = frames.put
    gateway._clients["client"] = socket
    gateway._client_sessions["client"] = session.session_id
    await gateway._send_to_client("client", {
        "type": "token_stream", "data": {"session_id": session.session_id, "text": "part"},
    })
    await gateway._send_to_client("client", {
        "type": "response", "session_id": session.session_id, "content": "complete",
    })
    await gateway._send_to_client("client", {"type": "status", "cursor": 99})
    await gateway._send_to_client("client", {
        "type": "response", "data": {"session_id": "observed-session"}, "cursor": 100, "seq": 100,
    })
    await client._receive_loop()
    delivered = [client._event_queue.get_nowait() for _ in range(4)]
    assert delivered[0].data["data"]["text"] == "part"
    assert delivered[1].data["content"] == "complete"
    assert delivered[3].data["data"]["session_id"] == "observed-session"
    assert client._expected_sequence == 22
    await client._connect_once()
    assert json.loads(client._ws.sent[0])["since"] == session._event_cursor == 2


@pytest.mark.asyncio
async def test_initial_join_omits_replay_cursor_and_resync_requests_zero(monkeypatch):
    client = _client_with_response(
        monkeypatch, {"type": "hello_ok", "session_id": "session", "cursor": 9, "sequence": 21}
    )
    await client._connect_once()
    initial_hello = json.loads(client._ws.sent[0])
    assert "since" not in initial_hello
    assert "session_id" not in initial_hello
    assert client._cursor == 9

    await client.resync()
    assert client._ws.closed
    await client._connect_once()
    resume_hello = json.loads(client._ws.sent[0])
    assert resume_hello["session_id"] == "session"
    assert resume_hello["since"] == client._cursor == 0


@pytest.mark.asyncio
async def test_terminal_auth_error_raises_gateway_connect_error(monkeypatch):
    client = _client_with_response(
        monkeypatch,
        {
            "type": "hello_error",
            "code": "auth_unauthorized",
            "message": "Session does not belong to the requested agent",
            "next_step": "reauthenticate",
        },
    )

    with pytest.raises(GatewayConnectError) as exc_info:
        await client._connect_once()

    assert exc_info.value.code == ConnectErrorCode.AUTH_UNAUTHORIZED
    assert exc_info.value.next_step == "reauthenticate"


@pytest.mark.asyncio
async def test_agent_not_found_raises_gateway_connect_error(monkeypatch):
    # Server emits AGENT_NOT_FOUND with a do-not-retry step, so it is terminal.
    client = _client_with_response(
        monkeypatch,
        {
            "type": "hello_error",
            "code": "agent_not_found",
            "message": "Agent not found: a1",
            "next_step": "do_not_retry",
        },
    )

    with pytest.raises(GatewayConnectError) as exc_info:
        await client._connect_once()

    assert exc_info.value.code == ConnectErrorCode.AGENT_NOT_FOUND


@pytest.mark.asyncio
async def test_transient_rate_limit_raises_connection_error(monkeypatch):
    client = _client_with_response(
        monkeypatch,
        {
            "type": "hello_error",
            "code": "rate_limited",
            "message": "Too many attempts",
            "next_step": "wait_then_retry",
            "retry_after_seconds": 5,
        },
    )

    with pytest.raises(ConnectionError):
        await client._connect_once()

    # retry_after recorded as a backoff floor for the next attempt.
    assert client._retry_after == 5.0


@pytest.mark.asyncio
async def test_legacy_error_frame_still_transient(monkeypatch):
    client = _client_with_response(
        monkeypatch,
        {"type": "error", "message": "Not joined to any session"},
    )
    with pytest.raises(ConnectionError):
        await client._connect_once()


@pytest.mark.asyncio
async def test_connection_loop_pauses_on_terminal_error(monkeypatch):
    client = _client_with_response(
        monkeypatch,
        {
            "type": "hello_error",
            "code": "pairing_required",
            "message": "Device not paired",
            "next_step": "repair",
        },
    )

    paused: list = []
    client.on_reconnect_paused = lambda code, step: paused.append((code, step))

    client._running = True
    await client._connection_loop()

    assert client._running is False
    assert paused == [(ConnectErrorCode.PAIRING_REQUIRED, "repair")]


# ---------------------------------------------------------------------------
# retry_after backoff floor
# ---------------------------------------------------------------------------

def test_retry_after_acts_as_backoff_floor():
    client = GatewayClient(
        url="ws://test",
        agent_id="a1",
        backoff=BackoffConfig(initial=1.0, max=30.0, jitter=0.0),
    )
    client._reconnect_attempts = 0
    client._retry_after = 10.0

    delay = client._calculate_backoff()

    # Floor honoured (base would be ~1s without it).
    assert delay >= 10.0
    # Consumed exactly once.
    assert client._retry_after is None


def test_retry_after_does_not_shortcut_larger_backoff():
    client = GatewayClient(
        url="ws://test",
        agent_id="a1",
        backoff=BackoffConfig(initial=1.0, max=100.0, jitter=0.0),
    )
    client._reconnect_attempts = 6  # base = 64s
    client._retry_after = 2.0

    delay = client._calculate_backoff()

    # Exponential sequence preserved; small floor does not reduce it.
    assert delay == 64.0


@pytest.mark.asyncio
async def test_connect_clears_stale_retry_after(monkeypatch):
    # A retry_after left over from a previous loop must not pin a fresh
    # connect() on the same client instance.
    client = GatewayClient(url="ws://test", agent_id="a1")
    client._retry_after = 99.0

    async def _never_ending_loop():
        return None

    monkeypatch.setattr(client, "_connection_loop", _never_ending_loop)

    await client.connect()

    assert client._retry_after is None
    await client.disconnect()


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy_snapshot", [False, True])
async def test_legacy_reconnect_projects_snapshot_after_history_is_trimmed(legacy_snapshot):
    gateway = WebSocketGateway(
        config=GatewayConfig(session_config=SessionConfig(persist=False, max_messages=2))
    )
    gateway._agents["a1"] = object()
    session = gateway.create_session("a1")
    session.add_message(
        GatewayMessage(content="previous reply", sender_id="a1", session_id=session.session_id)
    )
    # Event sequence can outlive the replay cursor in a restored session.
    session._sequence = 10
    for _ in range(8):
        session.add_event(GatewayEvent(type="status", data={}))

    frames = asyncio.Queue()

    class LegacySocket:
        closed = False

        async def send(self, data):
            await gateway._handle_client_message("client", json.loads(data))

        async def send_json(self, data):
            if legacy_snapshot and data["type"] == "snapshot":
                data["state"].pop("sequence")
            frames.put_nowait(json.dumps(data))

        async def recv(self):
            return await frames.get()

    socket = LegacySocket()
    gateway._clients["client"] = socket
    gaps = []
    client = GatewayClient(url="ws://test", agent_id="a1")
    client.on_gap = lambda expected, actual: gaps.append((expected, actual))
    client._ws = socket
    assert session.get_oldest_cursor() == 7
    await client._legacy_join({"session_id": session.session_id, "since": 1})
    client._running = True
    receiver = asyncio.create_task(client._receive_loop())
    projection = client.project()
    try:
        state = await asyncio.wait_for(anext(projection), timeout=2)
        assert [message.content for message in state.entries] == ["previous reply"]
        assert client._cursor == session._event_cursor
        assert client._expected_sequence == (None if legacy_snapshot else session._sequence + 1)
        reply = GatewayMessage(content="next reply", sender_id="a1", session_id=session.session_id)
        next_event = GatewayEvent(type="message", data=reply.to_dict())
        session.add_event(next_event)
        frames.put_nowait(json.dumps({"type": "replay", "event": next_event.to_dict()}))
        state = await asyncio.wait_for(anext(projection), timeout=2)
        assert [message.content for message in state.entries] == ["previous reply", "next reply"]
        assert not state.has_transport_gap
        assert client._expected_sequence == session._sequence + 1
        assert client._cursor == session._event_cursor
        assert gaps == []
    finally:
        await projection.aclose()
        receiver.cancel()
        with suppress(asyncio.CancelledError):
            await receiver


@pytest.mark.asyncio
@pytest.mark.parametrize("since,expected_gap", [(6, None), (8, None), (1, (1, 17)), (25, None)])
async def test_hello_anchors_sequence_with_complete_history(monkeypatch, since, expected_gap):
    gateway = WebSocketGateway(config=GatewayConfig(
        auth_token="synthetic-test-token",
        session_config=SessionConfig(persist=False, max_messages=2),
    ))
    gateway._agents["a1"] = object()
    session = gateway.create_session("a1")
    for _ in range(2):
        session.add_message(GatewayMessage(content="x" * 600_000, sender_id="a1", session_id=session.session_id))
    # Restored sessions can have a replay cursor independent from sequence.
    session._sequence = 10
    for _ in range(8):
        session.add_event(GatewayEvent(type="status"))
    assert session.get_oldest_cursor() == 7

    class Socket:
        closed = False

        def __init__(self):
            self.frames = asyncio.Queue()
            self.ack = None

        async def send(self, data):
            await gateway._handle_client_message("client", json.loads(data))

        async def send_json(self, data):
            if data["type"] == "hello_ok":
                self.ack = data
            await self.frames.put(json.dumps(data))

        async def recv(self):
            return await self.frames.get()

        async def close(self, code=None, reason=None):
            self.closed = True

    socket = Socket()
    gateway.add_client("client", socket)
    connection = gateway._client_conns["client"]

    async def connect(*args, **kwargs):
        return socket

    monkeypatch.setattr("praisonai_bot.gateway.client.websockets.connect", connect)
    client = GatewayClient(url="ws://test", agent_id="a1")
    client._session_id = session.session_id
    client._cursor = since
    gaps = []
    client.on_gap = lambda expected, actual: gaps.append((expected, actual))
    receiver = None
    try:
        await client._connect_once()
        await asyncio.wait_for(connection._queue.join(), timeout=2)
        assert not socket.closed
        assert "resync_required" not in socket.ack
        if since >= session._event_cursor:
            assert socket.frames.empty()
        if since == session._event_cursor:
            live_event = GatewayEvent(type="event")
            session.add_event(live_event)
            await gateway.broadcast(live_event)
            event_cursors = (9,)
        elif since < session._event_cursor:
            event_cursors = (7, 8)
        else:
            event_cursors = ()
        if event_cursors:
            receiver = asyncio.create_task(client._receive_loop())
            for cursor in event_cursors:
                event = await asyncio.wait_for(client._event_queue.get(), timeout=2)
                assert event.data["cursor"] == cursor
            assert client._cursor == session._event_cursor
            assert gaps == ([expected_gap] if expected_gap else [])
        assert socket.ack.get("sequence") == {6: 16, 8: 18}.get(since)
    finally:
        if receiver is not None:
            receiver.cancel()
            with suppress(asyncio.CancelledError):
                await receiver
        await gateway._teardown_client_conn("client")
