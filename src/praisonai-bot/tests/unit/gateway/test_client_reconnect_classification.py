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
@pytest.mark.parametrize("handshake,since,legacy_snapshot", [
    ("join", 1, False),
    ("join", 1, True),
    ("hello", 1, False),  # Trimmed cursor
    ("hello", 25, False),  # Cursor ahead of the gateway
    ("hello", 6, False),  # Cursor immediately before retained events
])
async def test_reconnect_projects_snapshot_or_replays_contiguous_events(monkeypatch, handshake, since, legacy_snapshot):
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

    assert session.get_oldest_cursor() == 7
    retained = session.get_oldest_cursor() - 1 <= since <= session._event_cursor
    class InProcessSocket:
        closed = False

        def __init__(self, client_id):
            self.client_id = client_id
            self.frames = asyncio.Queue()
            self.sent_types = []
            self.ack = None

        async def send(self, data):
            await gateway._handle_client_message(self.client_id, json.loads(data))

        async def send_json(self, data):
            if legacy_snapshot and data["type"] == "snapshot":
                data["state"].pop("sequence")
            frame_type = data["type"]
            self.sent_types.append(frame_type)
            self.frames.put_nowait(json.dumps(data))
            if frame_type in {"hello_ok", "joined"}:
                self.ack = data
                await gateway._send_to_client(self.client_id, {"type": "status", "phase": "live"})

        async def recv(self):
            return await self.frames.get()

    if handshake == "hello" and since > session._event_cursor:
        interrupted = InProcessSocket("interrupted")
        gateway._clients["interrupted"] = interrupted
        gateway._register_client_conn("interrupted", interrupted)
        try:
            await interrupted.send(json.dumps({
                "type": "hello", "agent_id": "a1", "session_id": session.session_id, "since": since,
            }))
            ack = json.loads(await asyncio.wait_for(interrupted.recv(), timeout=2))
            assert ack["type"] == "hello_ok"
            assert ack["resync_required"] is True
            # Drop after the acknowledgement without consuming the snapshot.
        finally:
            await gateway._teardown_client_conn("interrupted")
            gateway._clients.pop("interrupted")

    socket = InProcessSocket("client")
    gateway._clients["client"] = socket
    gaps = []
    client = GatewayClient(url="ws://test", agent_id="a1")
    client.on_gap = lambda expected, actual: gaps.append((expected, actual))
    receiver = None
    projection = client.project()
    gateway._register_client_conn("client", socket)
    try:
        if handshake == "join":
            client._ws = socket
            await client._legacy_join({"session_id": session.session_id, "since": since})
        else:
            async def connect(*args, **kwargs):
                return socket

            monkeypatch.setattr("praisonai_bot.gateway.client.websockets.connect", connect)
            client._session_id = session.session_id
            client._cursor = since
            await client._connect_once()
            if retained:
                assert "resync_required" not in socket.ack
            else:
                assert socket.ack["resync_required"] is True
        client._running = True
        receiver = asyncio.create_task(client._receive_loop())
        expected_messages = [] if retained else ["previous reply"]
        n_frames = len(session.get_events_since(since)) if retained else 1
        for _ in range(n_frames):
            state = await asyncio.wait_for(anext(projection), timeout=2)
            assert [message.content for message in state.entries] == expected_messages
            assert not state.has_transport_gap
        assert client._cursor == session._event_cursor
        assert client._expected_sequence == (None if legacy_snapshot else session._sequence + 1)
        await asyncio.wait_for(anext(projection), timeout=2)
        recovery_type = "replay" if retained else "snapshot"
        assert socket.sent_types[1:] == [recovery_type] * n_frames + ["status"]
        reply = GatewayMessage(content="next reply", sender_id="a1", session_id=session.session_id)
        next_event = GatewayEvent(type="message", data=reply.to_dict())
        session.add_event(next_event)
        await gateway._send_to_client("client", {"type": "replay", "event": next_event.to_dict()})
        state = await asyncio.wait_for(anext(projection), timeout=2)
        assert [message.content for message in state.entries] == [*expected_messages, "next reply"]
        assert not state.has_transport_gap
        assert client._expected_sequence == session._sequence + 1
        assert client._cursor == session._event_cursor
        assert gaps == []
    finally:
        await projection.aclose()
        if receiver is not None:
            receiver.cancel()
            with suppress(asyncio.CancelledError):
                await receiver
        await gateway._teardown_client_conn("client")
