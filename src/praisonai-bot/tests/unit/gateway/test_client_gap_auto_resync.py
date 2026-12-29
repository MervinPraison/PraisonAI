"""Tests for automatic gap recovery (auto-resync) in GatewayClient.

Covers Issue #6937: when a transport sequence gap is detected, GatewayClient
automatically triggers ``resync()`` by default so projected session state
converges without requiring embedders to wire ``on_gap`` manually.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Callable, Dict, List, Optional

import pytest

from praisonaiagents.gateway import (
    EventType,
    GatewayConfig,
    GatewayEvent,
    GatewayMessage,
    SessionConfig,
)
from praisonai_bot.gateway.client import BackoffConfig, GatewayClient
from praisonai_bot.gateway.server import WebSocketGateway


class _FakeWebSocket:
    """Minimal scripted WebSocket for unit tests."""

    def __init__(self, frames: List[Dict[str, Any]] | None = None):
        self._frames: List[Dict[str, Any]] = list(frames or [])
        self.closed = False
        self._closed_event = asyncio.Event()
        self.sent: List[Dict[str, Any]] = []

    async def send(self, data: str) -> None:
        self.sent.append(json.loads(data))

    async def recv(self) -> str:
        import websockets

        if self.closed:
            raise websockets.ConnectionClosed(None, None)
        if not self._frames:
            await self._closed_event.wait()
            raise websockets.ConnectionClosed(None, None)
        return json.dumps(self._frames.pop(0))

    async def close(self) -> None:
        self.closed = True
        self._closed_event.set()


class _GatewayBridgeWebSocket:
    """In-memory WebSocket backed by a real ``WebSocketGateway`` instance.

    Exercises the real server handshake (including ``hello_ok`` without
    ``sequence`` and live-only behavior when ``since`` is omitted).
    """

    def __init__(
        self,
        gateway: WebSocketGateway,
        client_id: str,
        *,
        on_handshake_done: Optional[Callable[["_GatewayBridgeWebSocket"], None]] = None,
        release_session: bool = False,
    ):
        self._gateway = gateway
        self.client_id = client_id
        self._on_handshake_done = on_handshake_done
        self._release_session = release_session
        self._inbox: asyncio.Queue[Dict[str, Any]] = asyncio.Queue()
        self.sent: List[Dict[str, Any]] = []
        self.closed = False
        self._closed_event = asyncio.Event()

    def push_server_frame(self, payload: Dict[str, Any]) -> None:
        self._inbox.put_nowait(payload)

    async def send(self, data: str) -> None:
        frame = json.loads(data)
        self.sent.append(frame)
        await self._gateway._handle_client_message(self.client_id, frame)
        if frame.get("type") in ("hello", "join") and self._on_handshake_done:
            self._on_handshake_done(self)

    async def recv(self) -> str:
        import websockets

        if self.closed and self._inbox.empty():
            raise websockets.ConnectionClosed(None, None)
        if not self._inbox.empty():
            return json.dumps(self._inbox.get_nowait())

        get_task = asyncio.create_task(self._inbox.get())
        close_task = asyncio.create_task(self._closed_event.wait())
        try:
            done, _ = await asyncio.wait(
                {get_task, close_task}, return_when=asyncio.FIRST_COMPLETED
            )
            if get_task in done:
                return json.dumps(get_task.result())
            raise websockets.ConnectionClosed(None, None)
        finally:
            for task in (get_task, close_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(get_task, close_task, return_exceptions=True)

    async def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self._closed_event.set()
        self._gateway._clients.pop(self.client_id, None)
        if self._release_session:
            self._gateway._release_client_session(self.client_id)


def _make_real_gateway(
    agent_id: str = "a1",
    *,
    config: Optional[GatewayConfig] = None,
) -> tuple[WebSocketGateway, Dict[str, _GatewayBridgeWebSocket]]:
    gw = WebSocketGateway(
        config=config
        or GatewayConfig(session_config=SessionConfig(persist=False))
    )
    gw._agents[agent_id] = object()
    bridges: Dict[str, _GatewayBridgeWebSocket] = {}

    async def _send_to_client(client_id: str, payload: Dict[str, Any]) -> None:
        bridge = bridges.get(client_id)
        if bridge is not None:
            bridge.push_server_frame(payload)

    gw._send_to_client = _send_to_client  # type: ignore[assignment]
    return gw, bridges


def _make_message_event(msg_id: str, text: str) -> GatewayEvent:
    return GatewayEvent(
        type=EventType.MESSAGE,
        data={
            "message_id": msg_id,
            "sender_id": "agent-1",
            "content": text,
        },
    )


@pytest.mark.asyncio
async def test_gap_triggers_auto_resync_by_default():
    client = GatewayClient(url="ws://localhost:8765", agent_id="a1")
    assert client.auto_resync is True
    assert client.resync_gap_threshold == 1

    ws = _FakeWebSocket()
    client._ws = ws
    client._cursor = 1
    client._sequence = 1
    client._expected_sequence = 2

    gapped = GatewayEvent(
        type=EventType.MESSAGE,
        sequence=4,
        data={"cursor": 4, "content": "after-gap"},
    )
    await client._handle_event(gapped)

    assert ws.closed is True
    # Preserves the pre-gap cursor so reconnect sends since=1 rather than omitting it.
    assert client._cursor == 1
    assert client._sequence == 1
    assert client._expected_sequence == 2
    assert client._event_queue.empty()


@pytest.mark.asyncio
async def test_gap_below_threshold_does_not_resync():
    client = GatewayClient(
        url="ws://localhost:8765",
        agent_id="a1",
        auto_resync=True,
        resync_gap_threshold=5,
    )
    ws = _FakeWebSocket()
    client._ws = ws
    client._cursor = 1
    client._expected_sequence = 2

    observed: List[tuple[int, int]] = []
    client.on_gap = lambda expected, received: observed.append((expected, received))

    event = GatewayEvent(
        type=EventType.MESSAGE,
        sequence=4,
        data={"cursor": 4, "content": "small-gap"},
    )
    await client._handle_event(event)

    assert observed == [(2, 4)]
    assert ws.closed is False
    assert client._expected_sequence == 5
    assert client._cursor == 4
    queued = client._event_queue.get_nowait()
    assert queued is event


@pytest.mark.asyncio
async def test_gap_at_threshold_triggers_resync():
    client = GatewayClient(
        url="ws://localhost:8765",
        agent_id="a1",
        auto_resync=True,
        resync_gap_threshold=3,
    )
    ws = _FakeWebSocket()
    client._ws = ws
    client._cursor = 1
    client._expected_sequence = 2

    event = GatewayEvent(
        type=EventType.MESSAGE,
        sequence=5,
        data={"cursor": 5, "content": "at-threshold"},
    )
    await client._handle_event(event)

    assert ws.closed is True
    assert client._cursor == 1
    assert client._expected_sequence == 2
    assert client._event_queue.empty()


@pytest.mark.asyncio
async def test_auto_resync_opt_out():
    client = GatewayClient(
        url="ws://localhost:8765",
        agent_id="a1",
        auto_resync=False,
    )
    ws = _FakeWebSocket()
    client._ws = ws
    client._cursor = 1
    client._expected_sequence = 2

    observed: List[tuple[int, int]] = []
    client.on_gap = lambda expected, received: observed.append((expected, received))

    event = GatewayEvent(
        type=EventType.MESSAGE,
        sequence=10,
        data={"cursor": 10, "content": "ignored-gap"},
    )
    await client._handle_event(event)

    assert observed == [(2, 10)]
    assert ws.closed is False
    assert client._expected_sequence == 11
    assert client._cursor == 10
    queued = client._event_queue.get_nowait()
    assert queued is event


@pytest.mark.asyncio
async def test_on_gap_callback_observes_and_can_override_resync():
    # Returning None (observability only) keeps default auto-resync active.
    client_obs = GatewayClient(url="ws://localhost:8765", agent_id="a1")
    ws_obs = _FakeWebSocket()
    client_obs._ws = ws_obs
    client_obs._expected_sequence = 2
    seen: List[tuple[int, int]] = []
    client_obs.on_gap = lambda exp, rec: seen.append((exp, rec))

    await client_obs._handle_event(
        GatewayEvent(type=EventType.MESSAGE, sequence=5, data={"cursor": 5})
    )
    assert seen == [(2, 5)]
    assert ws_obs.closed is True

    # Returning False suppresses auto-resync for that gap.
    client_override = GatewayClient(url="ws://localhost:8765", agent_id="a1")
    ws_override = _FakeWebSocket()
    client_override._ws = ws_override
    client_override._expected_sequence = 2
    seen_override: List[tuple[int, int]] = []

    def suppress(exp: int, rec: int) -> bool:
        seen_override.append((exp, rec))
        return False

    client_override.on_gap = suppress
    event = GatewayEvent(type=EventType.MESSAGE, sequence=5, data={"cursor": 5})
    await client_override._handle_event(event)

    assert seen_override == [(2, 5)]
    assert ws_override.closed is False
    assert client_override._expected_sequence == 6
    assert client_override._event_queue.get_nowait() is event


@pytest.mark.asyncio
async def test_backward_or_duplicate_sequence_does_not_resync():
    client = GatewayClient(url="ws://localhost:8765", agent_id="a1")
    ws = _FakeWebSocket()
    client._ws = ws
    client._cursor = 4
    client._expected_sequence = 5

    dup = GatewayEvent(
        type=EventType.MESSAGE,
        sequence=3,
        data={"cursor": 3, "content": "duplicate"},
    )
    await client._handle_event(dup)

    assert ws.closed is False
    # Stale frame must keep both expected sequence and replay cursor monotonic.
    assert client._expected_sequence == 5
    assert client._cursor == 4
    assert client._event_queue.get_nowait() is dup

    # Next valid frame (seq 5) must be delivered cleanly without triggering resync.
    next_valid = GatewayEvent(
        type=EventType.MESSAGE,
        sequence=5,
        data={"cursor": 5, "content": "next-valid"},
    )
    await client._handle_event(next_valid)

    assert ws.closed is False
    assert client._expected_sequence == 6
    assert client._cursor == 5
    assert client._event_queue.get_nowait() is next_valid


@pytest.mark.asyncio
async def test_stale_frame_on_socket_does_not_cause_reconnect_on_next_valid_event(
    monkeypatch,
):
    """Over a fake socket, an already-seen frame must not lower expected_sequence
    or cursor; the following valid frame must be delivered on the same connection
    without reconnecting."""
    ws = _FakeWebSocket(
        [
            {
                "type": "hello_ok",
                "protocol": 1,
                "session_id": "sess-monotonic",
                "resumed": False,
                "cursor": 0,
            },
            {
                "type": "event",
                "sequence": 1,
                "data": {"cursor": 1, "message_id": "m1", "content": "one"},
            },
            {
                "type": "event",
                "sequence": 2,
                "data": {"cursor": 2, "message_id": "m2", "content": "two"},
            },
            # Already-seen stale event frame (seq 1, cursor 1).
            {
                "type": "event",
                "sequence": 1,
                "data": {"cursor": 1, "message_id": "m1", "content": "one"},
            },
            # Next valid event frame (seq 3, cursor 3) must NOT trigger a reconnect.
            {
                "type": "event",
                "sequence": 3,
                "data": {"cursor": 3, "message_id": "m3", "content": "three"},
            },
        ]
    )
    connect_calls = 0

    async def _fake_connect(url, *args, **kwargs):
        nonlocal connect_calls
        connect_calls += 1
        return ws

    import praisonai_bot.gateway.client as client_mod

    monkeypatch.setattr(client_mod.websockets, "connect", _fake_connect)

    observed_gaps: List[tuple[int, int]] = []
    client = GatewayClient(
        url="ws://localhost:8765",
        agent_id="a1",
        reconnect=True,
        backoff=BackoffConfig(initial=0.001, max=0.005, jitter=0.0),
    )
    client.on_gap = lambda exp, rec: observed_gaps.append((exp, rec))

    await client.connect()
    received: List[tuple[int, str]] = []
    try:
        async def _consume():
            async for ev in client.events():
                received.append((ev.sequence, ev.data["message_id"]))
                if len(received) == 4:
                    break

        await asyncio.wait_for(_consume(), timeout=2.0)
    finally:
        await client.disconnect()

    assert connect_calls == 1
    assert observed_gaps == [(3, 1)]
    assert client._expected_sequence == 4
    assert client._cursor == 3
    assert received == [(1, "m1"), (2, "m2"), (1, "m1"), (3, "m3")]


@pytest.mark.parametrize("bad_threshold", [0, -1, -10])
def test_invalid_resync_gap_threshold_raises(bad_threshold: int):
    with pytest.raises(ValueError, match="resync_gap_threshold"):
        GatewayClient(
            url="ws://localhost:8765",
            agent_id="a1",
            resync_gap_threshold=bad_threshold,
        )


@pytest.mark.asyncio
async def test_reconnect_false_skips_auto_resync_and_preserves_stream(monkeypatch):
    """When reconnect=False, a forward gap must not close the socket or hang events()."""
    ws = _FakeWebSocket(
        [
            {
                "type": "hello_ok",
                "protocol": 1,
                "session_id": "sess-no-reconnect",
                "resumed": False,
                "cursor": 0,
            },
            {
                "type": "replay",
                "event": {
                    "type": "message",
                    "sequence": 1,
                    "data": {"cursor": 1, "message_id": "m1", "content": "one"},
                },
            },
            {
                "type": "replay",
                "event": {
                    "type": "message",
                    "sequence": 3,
                    "data": {"cursor": 3, "message_id": "m3", "content": "three"},
                },
            },
            {
                "type": "replay",
                "event": {
                    "type": "message",
                    "sequence": 4,
                    "data": {"cursor": 4, "message_id": "m4", "content": "four"},
                },
            },
        ]
    )

    async def _fake_connect(url, *args, **kwargs):
        return ws

    import praisonai_bot.gateway.client as client_mod

    monkeypatch.setattr(client_mod.websockets, "connect", _fake_connect)

    observed_gaps: List[tuple[int, int]] = []
    client = GatewayClient(
        url="ws://localhost:8765",
        agent_id="a1",
        reconnect=False,
    )
    client.on_gap = lambda exp, rec: observed_gaps.append((exp, rec))

    await client.connect()
    received_ids: List[str] = []
    try:
        async def _consume():
            async for ev in client.events():
                received_ids.append(ev.data["message_id"])
                if len(received_ids) == 3:
                    break

        await asyncio.wait_for(_consume(), timeout=2.0)
    finally:
        await client.disconnect()

    assert observed_gaps == [(2, 3)]
    assert received_ids == ["m1", "m3", "m4"]


@pytest.mark.asyncio
async def test_explicit_resync_sends_since_zero_on_reconnect(monkeypatch):
    """Calling resync() directly sends since=0 instead of omitting since."""
    gw, bridges = _make_real_gateway("a1")
    session = gw.create_session("a1", client_id="seed")
    for idx in (1, 2):
        session.add_event(_make_message_event(f"m{idx}", f"msg-{idx}"))

    bridge = _GatewayBridgeWebSocket(gw, "c-resync")
    bridges["c-resync"] = bridge

    async def _fake_connect(url, *args, **kwargs):
        return bridge

    import praisonai_bot.gateway.client as client_mod

    monkeypatch.setattr(client_mod.websockets, "connect", _fake_connect)

    client = GatewayClient(url="ws://localhost:8765", agent_id="a1")
    client._session_id = session.session_id
    client._cursor = 2
    client._sequence = 2
    client._expected_sequence = 3

    await client.resync()
    assert client._cursor == 0

    await client._connect_once()

    assert bridge.sent and bridge.sent[0].get("since") == 0
    assert bridge.sent[0].get("session_id") == session.session_id
    # Replay frames have not arrived yet; cursor stays at 0 until replay arrives.
    assert client._cursor == 0
    assert client._expected_sequence == 1

    # Once a replayed event advances _cursor past 0, cursor moves forward.
    await client._handle_event(
        GatewayEvent(type=EventType.MESSAGE, sequence=1, data={"cursor": 1})
    )
    assert client._cursor == 1


@pytest.mark.asyncio
async def test_valid_replay_after_reconnect_does_not_close_connection(monkeypatch):
    """Resuming from cursor 10 against real hello_ok (no sequence) accepts replay 11..12."""
    gw, bridges = _make_real_gateway("a1")
    session = gw.create_session("a1", client_id="seed")
    for idx in range(1, 13):
        session.add_event(_make_message_event(f"m{idx}", f"msg-{idx}"))

    created_bridges: List[_GatewayBridgeWebSocket] = []

    async def _fake_connect(url, *args, **kwargs):
        cid = f"c-{len(created_bridges) + 1}"

        def _after_hello(br: _GatewayBridgeWebSocket) -> None:
            # Push one live event (seq 13) right after replay frames.
            ev13 = _make_message_event("m13", "msg-13")
            session.add_event(ev13)
            br.push_server_frame({"type": "replay", "event": ev13.to_dict()})

        bridge = _GatewayBridgeWebSocket(gw, cid, on_handshake_done=_after_hello)
        bridges[cid] = bridge
        created_bridges.append(bridge)
        return bridge

    import praisonai_bot.gateway.client as client_mod

    monkeypatch.setattr(client_mod.websockets, "connect", _fake_connect)

    gaps: List[tuple[int, int]] = []
    client = GatewayClient(
        url="ws://localhost:8765",
        agent_id="a1",
        reconnect=True,
        backoff=BackoffConfig(initial=0.001, max=0.005, jitter=0.0),
    )
    client.on_gap = lambda exp, rec: gaps.append((exp, rec))
    # Simulate a client that already processed events 1..10 before reconnecting.
    client._session_id = session.session_id
    client._cursor = 10
    client._sequence = 10
    client._expected_sequence = 11

    await client.connect()
    received_seqs: List[int] = []
    try:
        async def _consume():
            async for ev in client.events():
                received_seqs.append(ev.sequence)
                if len(received_seqs) == 3:
                    break

        await asyncio.wait_for(_consume(), timeout=2.0)
    finally:
        await client.disconnect()

    assert len(created_bridges) == 1
    assert created_bridges[0].sent[0]["since"] == 10
    assert gaps == []
    assert received_seqs == [11, 12, 13]


@pytest.mark.asyncio
async def test_end_to_end_gap_auto_resync_converges_projection(monkeypatch):
    """Against the real WebSocketGateway (live-only when since is omitted, no
    sequence in hello_ok), a transport gap triggers auto-resync with since=1
    and SessionProjection converges with zero missing or duplicate messages."""
    gw, bridges = _make_real_gateway("a1")
    created_bridges: List[_GatewayBridgeWebSocket] = []

    async def _fake_connect(url, *args, **kwargs):
        conn_num = len(created_bridges) + 1
        cid = f"c-{conn_num}"

        def _after_hello(br: _GatewayBridgeWebSocket) -> None:
            if conn_num == 1:
                sid = gw._client_sessions[cid]
                session = gw.get_session(sid)
                assert session is not None
                ev1 = _make_message_event("m1", "first")
                ev2 = _make_message_event("m2", "second")
                ev3 = _make_message_event("m3", "third")
                session.add_event(ev1)
                session.add_event(ev2)
                session.add_event(ev3)
                # Simulate transport dropping seq 2 and delivering seq 1 then seq 3.
                br.push_server_frame({"type": "replay", "event": ev1.to_dict()})
                br.push_server_frame({"type": "replay", "event": ev3.to_dict()})
            # Connection 2 relies exclusively on real WebSocketGateway replay via `since`!

        bridge = _GatewayBridgeWebSocket(gw, cid, on_handshake_done=_after_hello)
        bridges[cid] = bridge
        created_bridges.append(bridge)
        return bridge

    import praisonai_bot.gateway.client as client_mod

    monkeypatch.setattr(client_mod.websockets, "connect", _fake_connect)

    client = GatewayClient(
        url="ws://localhost:8765",
        agent_id="a1",
        reconnect=True,
        backoff=BackoffConfig(initial=0.001, max=0.005, jitter=0.0),
    )

    await client.connect()
    final_state = None
    try:
        async def _consume():
            nonlocal final_state
            async for state in client.project():
                final_state = state
                if len(state.entries) == 3:
                    break

        await asyncio.wait_for(_consume(), timeout=2.0)
    finally:
        await client.disconnect()

    assert len(created_bridges) == 2
    assert created_bridges[0].closed is True
    # Second handshake must send since=1 so the real gateway replays missed frames.
    assert created_bridges[1].sent[0].get("since") == 1
    assert final_state is not None
    assert final_state.has_transport_gap is False
    assert [m.message_id for m in final_state.entries] == ["m1", "m2", "m3"]
    assert [m.content for m in final_state.entries] == ["first", "second", "third"]


@pytest.mark.asyncio
async def test_gap_on_first_event_sends_since_zero_and_recovers(monkeypatch):
    """If event 1 is dropped while _cursor is still 0, auto-resync sends since=0
    (not omitted) so the real gateway replays event 1 and event 2."""
    gw, bridges = _make_real_gateway("a1")
    created_bridges: List[_GatewayBridgeWebSocket] = []

    async def _fake_connect(url, *args, **kwargs):
        conn_num = len(created_bridges) + 1
        cid = f"c-{conn_num}"

        def _after_hello(br: _GatewayBridgeWebSocket) -> None:
            if conn_num == 1:
                sid = gw._client_sessions[cid]
                session = gw.get_session(sid)
                assert session is not None
                ev1 = _make_message_event("m1", "first")
                ev2 = _make_message_event("m2", "second")
                session.add_event(ev1)
                session.add_event(ev2)
                # Drop event 1 and deliver only event 2.
                br.push_server_frame({"type": "replay", "event": ev2.to_dict()})

        bridge = _GatewayBridgeWebSocket(gw, cid, on_handshake_done=_after_hello)
        bridges[cid] = bridge
        created_bridges.append(bridge)
        return bridge

    import praisonai_bot.gateway.client as client_mod

    monkeypatch.setattr(client_mod.websockets, "connect", _fake_connect)

    client = GatewayClient(
        url="ws://localhost:8765",
        agent_id="a1",
        reconnect=True,
        backoff=BackoffConfig(initial=0.001, max=0.005, jitter=0.0),
    )

    await client.connect()
    final_state = None
    try:
        async def _consume():
            nonlocal final_state
            async for state in client.project():
                final_state = state
                if len(state.entries) == 2:
                    break

        await asyncio.wait_for(_consume(), timeout=2.0)
    finally:
        await client.disconnect()

    assert len(created_bridges) == 2
    assert created_bridges[1].sent[0].get("since") == 0
    assert final_state is not None
    assert final_state.has_transport_gap is False
    assert [m.message_id for m in final_state.entries] == ["m1", "m2"]


@pytest.mark.asyncio
async def test_unrecoverable_trimmed_buffer_does_not_loop_forever(monkeypatch):
    """If the server trimmed events 2..4 so replay after since=1 starts at seq 5,
    the client attempts resync once and then delivers seq 5..6 instead of looping."""
    gw, bridges = _make_real_gateway("a1")
    created_bridges: List[_GatewayBridgeWebSocket] = []

    async def _fake_connect(url, *args, **kwargs):
        conn_num = len(created_bridges) + 1
        cid = f"c-{conn_num}"

        def _after_hello(br: _GatewayBridgeWebSocket) -> None:
            if conn_num == 1:
                sid = gw._client_sessions[cid]
                session = gw.get_session(sid)
                assert session is not None
                events = [
                    _make_message_event(f"m{i}", f"msg-{i}") for i in range(1, 7)
                ]
                for ev in events:
                    session.add_event(ev)
                # Simulate server buffer trim: only events 5 and 6 remain retained.
                session._events = session._events[-2:]
                # Deliver event 1 then event 5 (gap).
                br.push_server_frame({"type": "replay", "event": events[0].to_dict()})
                br.push_server_frame({"type": "replay", "event": events[4].to_dict()})

        bridge = _GatewayBridgeWebSocket(gw, cid, on_handshake_done=_after_hello)
        bridges[cid] = bridge
        created_bridges.append(bridge)
        return bridge

    import praisonai_bot.gateway.client as client_mod

    monkeypatch.setattr(client_mod.websockets, "connect", _fake_connect)

    client = GatewayClient(
        url="ws://localhost:8765",
        agent_id="a1",
        reconnect=True,
        backoff=BackoffConfig(initial=0.001, max=0.005, jitter=0.0),
    )

    await client.connect()
    final_state = None
    try:
        async def _consume():
            nonlocal final_state
            async for state in client.project():
                final_state = state
                if len(state.entries) == 3:
                    break

        await asyncio.wait_for(_consume(), timeout=2.0)
    finally:
        await client.disconnect()

    # Only 2 connections total (initial + 1 recovery attempt), no infinite loop.
    assert len(created_bridges) == 2
    assert created_bridges[1].sent[0].get("since") == 1
    assert final_state is not None
    assert final_state.has_transport_gap is True
    assert [m.message_id for m in final_state.entries] == ["m1", "m5", "m6"]


@pytest.mark.asyncio
@pytest.mark.parametrize("live_first", [False, True])
async def test_unrecoverable_partial_replay_without_snapshot_does_not_loop_forever(
    monkeypatch, live_first,
):
    """Against an older server that sends only partial replay (no snapshot) when
    its buffer is trimmed, the client attempts resync once and advances instead
    of entering an infinite reconnect loop."""
    ws1 = _FakeWebSocket(
        [
            {
                "type": "hello_ok",
                "protocol": 1,
                "session_id": "sess-old",
                "resumed": False,
                "cursor": 0,
            },
            {
                "type": "message", "session_id": "sess-old",
                "seq": 1, "cursor": 1, "message_id": "m1",
                "sender_id": "agent-1", "content": "msg-1",
            } if live_first else {
                "type": "replay",
                "event": {
                    "type": "message",
                    "sequence": 1,
                    "data": {
                        "cursor": 1,
                        "message_id": "m1",
                        "sender_id": "agent-1",
                        "content": "msg-1",
                    },
                },
            },
            {
                "type": "replay",
                "event": {
                    "type": "message",
                    "sequence": 5,
                    "data": {
                        "cursor": 5,
                        "message_id": "m5",
                        "sender_id": "agent-1",
                        "content": "msg-5",
                    },
                },
            },
        ]
    )
    ws2 = _FakeWebSocket(
        [
            {
                "type": "hello_ok",
                "protocol": 1,
                "session_id": "sess-old",
                "resumed": False,
                "cursor": 6,
            },
            {
                "type": "replay",
                "event": {
                    "type": "message",
                    "sequence": 5,
                    "data": {
                        "cursor": 5,
                        "message_id": "m5",
                        "sender_id": "agent-1",
                        "content": "msg-5",
                    },
                },
            },
            {
                "type": "replay",
                "event": {
                    "type": "message",
                    "sequence": 6,
                    "data": {
                        "cursor": 6,
                        "message_id": "m6",
                        "sender_id": "agent-1",
                        "content": "msg-6",
                    },
                },
            },
        ]
    )
    connections = [ws1, ws2]
    connect_count = 0

    async def _fake_connect(url, *args, **kwargs):
        nonlocal connect_count
        connect_count += 1
        return connections.pop(0)

    import praisonai_bot.gateway.client as client_mod

    monkeypatch.setattr(client_mod.websockets, "connect", _fake_connect)

    client = GatewayClient(
        url="ws://localhost:8765",
        agent_id="a1",
        reconnect=True,
        backoff=BackoffConfig(initial=0.001, max=0.005, jitter=0.0),
    )

    await client.connect()
    final_state = None
    try:
        async def _consume():
            nonlocal final_state
            async for state in client.project():
                final_state = state
                if len(state.entries) == 3:
                    break

        await asyncio.wait_for(_consume(), timeout=2.0)
    finally:
        await client.disconnect()

    assert connect_count == 2
    assert ws2.sent[0].get("since") == 1
    assert final_state is not None
    assert final_state.has_transport_gap is True
    assert [m.message_id for m in final_state.entries] == ["m1", "m5", "m6"]


@pytest.mark.asyncio
async def test_legacy_join_snapshot_converges_projection(monkeypatch):
    """When a legacy gateway replies with resync_required=True and a snapshot
    frame, client.project() reconciles via apply_snapshot and aligns sequence."""
    ws = _FakeWebSocket(
        [
            {"type": "error", "message": "Unknown message type: hello"},
            {
                "type": "joined",
                "session_id": "sess-legacy",
                "resumed": True,
                "cursor": 5,
                "resync_required": True,
                "sequence": 5,
            },
            {
                "type": "snapshot",
                "state": {
                    "session_id": "sess-legacy",
                    "event_cursor": 5,
                    "messages": [
                        {
                            "message_id": "m1",
                            "sender_id": "agent-1",
                            "session_id": "sess-legacy",
                            "content": "one",
                        },
                        {
                            "message_id": "m5",
                            "sender_id": "agent-1",
                            "session_id": "sess-legacy",
                            "content": "five",
                        },
                    ],
                },
            },
            {
                "type": "replay",
                "event": {
                    "type": "message",
                    "sequence": 6,
                    "data": {
                        "cursor": 6,
                        "message_id": "m6",
                        "sender_id": "agent-1",
                        "content": "six",
                    },
                },
            },
        ]
    )

    async def _fake_connect(url, *args, **kwargs):
        return ws

    import praisonai_bot.gateway.client as client_mod

    monkeypatch.setattr(client_mod.websockets, "connect", _fake_connect)

    gaps: List[tuple[int, int]] = []
    client = GatewayClient(
        url="ws://localhost:8765",
        agent_id="a1",
        reconnect=True,
        backoff=BackoffConfig(initial=0.001, max=0.005, jitter=0.0),
    )
    client.on_gap = lambda exp, rec: gaps.append((exp, rec))
    client._session_id = "sess-legacy"
    client._cursor = 0

    await client.connect()
    final_state = None
    try:
        async def _consume():
            nonlocal final_state
            async for state in client.project():
                final_state = state
                if len(state.entries) == 3:
                    break

        await asyncio.wait_for(_consume(), timeout=2.0)
    finally:
        await client.disconnect()

    assert ws.sent[1]["type"] == "join"
    assert ws.sent[1]["since"] == 0
    assert gaps == []
    assert client._cursor == 6
    assert final_state is not None
    assert final_state.has_transport_gap is False
    assert [m.message_id for m in final_state.entries] == ["m1", "m5", "m6"]


@pytest.mark.asyncio
async def test_interrupted_zero_cursor_recovery_retries_with_since_zero(monkeypatch):
    """If zero-cursor recovery receives hello_ok and drops before the first
    replay frame arrives, the next reconnect must still send since=0 and
    recover missed history."""
    gw, bridges = _make_real_gateway("a1")
    created_bridges: List[_GatewayBridgeWebSocket] = []

    async def _fake_connect(url, *args, **kwargs):
        conn_num = len(created_bridges) + 1
        cid = f"c-{conn_num}"

        def _after_hello(br: _GatewayBridgeWebSocket) -> None:
            if conn_num == 1:
                sid = gw._client_sessions[cid]
                session = gw.get_session(sid)
                assert session is not None
                ev1 = _make_message_event("m1", "first")
                ev2 = _make_message_event("m2", "second")
                session.add_event(ev1)
                session.add_event(ev2)
                # Drop event 1 and deliver only event 2 to trigger cursor-0 resync.
                br.push_server_frame({"type": "replay", "event": ev2.to_dict()})
            elif conn_num == 2:
                # Keep only hello_ok, drop all queued replay frames, and close
                # to simulate a disconnect right after hello_ok.
                hello_ok = br._inbox.get_nowait()
                while not br._inbox.empty():
                    br._inbox.get_nowait()
                br._inbox.put_nowait(hello_ok)
                br.closed = True
                br._closed_event.set()
            # Connection 3 delivers the full replay from real WebSocketGateway.

        bridge = _GatewayBridgeWebSocket(gw, cid, on_handshake_done=_after_hello)
        bridges[cid] = bridge
        created_bridges.append(bridge)
        return bridge

    import praisonai_bot.gateway.client as client_mod

    monkeypatch.setattr(client_mod.websockets, "connect", _fake_connect)

    client = GatewayClient(
        url="ws://localhost:8765",
        agent_id="a1",
        reconnect=True,
        backoff=BackoffConfig(initial=0.001, max=0.005, jitter=0.0),
    )

    adopted_cursors: List[tuple[Optional[int], int]] = []
    orig_adopt = client._adopt_hello

    def _spy_adopt(data, resume_fields):
        orig_adopt(data, resume_fields)
        adopted_cursors.append((resume_fields.get("since"), client._cursor))

    client._adopt_hello = _spy_adopt  # type: ignore[assignment]

    await client.connect()
    final_state = None
    try:
        async def _consume():
            nonlocal final_state
            async for state in client.project():
                final_state = state
                if len(state.entries) == 2:
                    break

        await asyncio.wait_for(_consume(), timeout=2.0)
    finally:
        await client.disconnect()

    assert len(created_bridges) == 3
    assert created_bridges[1].sent[0].get("since") == 0
    assert created_bridges[2].sent[0].get("since") == 0
    assert (0, 0) in adopted_cursors
    assert client._cursor == 2
    assert final_state is not None
    assert final_state.has_transport_gap is False
    assert [m.message_id for m in final_state.entries] == ["m1", "m2"]


@pytest.mark.asyncio
async def test_interrupted_legacy_join_zero_cursor_recovery_retries_with_since_zero(
    monkeypatch,
):
    """If a legacy join resync receives joined(resync_required=True) and drops
    before the snapshot frame arrives, the next reconnect still sends since=0."""
    ws1 = _FakeWebSocket(
        [
            {"type": "error", "message": "Unknown message type: hello"},
            {
                "type": "joined",
                "session_id": "sess-legacy",
                "resumed": True,
                "cursor": 5,
                "resync_required": True,
                "sequence": 5,
            },
        ]
    )
    # Close immediately after joined is consumed (no snapshot frame arrives).
    orig_recv = ws1.recv

    async def _drop_after_joined() -> str:
        frame = await orig_recv()
        if not ws1._frames:
            ws1.closed = True
            ws1._closed_event.set()
        return frame

    ws1.recv = _drop_after_joined  # type: ignore[assignment]

    ws2 = _FakeWebSocket(
        [
            {"type": "error", "message": "Unknown message type: hello"},
            {
                "type": "joined",
                "session_id": "sess-legacy",
                "resumed": True,
                "cursor": 5,
                "resync_required": True,
                "sequence": 5,
            },
            {
                "type": "snapshot",
                "state": {
                    "session_id": "sess-legacy",
                    "event_cursor": 5,
                    "messages": [
                        {
                            "message_id": "m1",
                            "sender_id": "agent-1",
                            "session_id": "sess-legacy",
                            "content": "one",
                        }
                    ],
                },
            },
        ]
    )
    connections = [ws1, ws2]

    async def _fake_connect(url, *args, **kwargs):
        return connections.pop(0)

    import praisonai_bot.gateway.client as client_mod

    monkeypatch.setattr(client_mod.websockets, "connect", _fake_connect)

    client = GatewayClient(
        url="ws://localhost:8765",
        agent_id="a1",
        reconnect=True,
        backoff=BackoffConfig(initial=0.001, max=0.005, jitter=0.0),
    )
    client._session_id = "sess-legacy"
    client._cursor = 0

    await client.connect()
    final_state = None
    try:
        async def _consume():
            nonlocal final_state
            async for state in client.project():
                final_state = state
                if len(state.entries) == 1:
                    break

        await asyncio.wait_for(_consume(), timeout=2.0)
    finally:
        await client.disconnect()

    assert ws1.sent[1]["since"] == 0
    assert ws2.sent[1]["since"] == 0
    assert client._cursor == 5
    assert final_state is not None
    assert final_state.has_transport_gap is False
    assert [m.message_id for m in final_state.entries] == ["m1"]


@pytest.mark.asyncio
async def test_native_live_token_stream_gap_triggers_auto_resync(monkeypatch):
    """Native live token_stream frames carrying top-level seq/cursor are routed
    through _handle_event so a gap triggers auto-resync and projection converges."""
    gw, bridges = _make_real_gateway("a1")
    created_bridges: List[_GatewayBridgeWebSocket] = []

    async def _fake_connect(url, *args, **kwargs):
        conn_num = len(created_bridges) + 1
        cid = f"c-{conn_num}"

        def _after_hello(br: _GatewayBridgeWebSocket) -> None:
            if conn_num == 1:
                sid = gw._client_sessions[cid]
                session = gw.get_session(sid)
                assert session is not None
                chunks = [
                    {"type": "token_stream", "run_id": "r1", "delta": "hel"},
                    {"type": "token_stream", "run_id": "r1", "delta": "lo"},
                    {"type": "token_stream", "run_id": "r1", "delta": "!"},
                ]
                wire_frames: List[Dict[str, Any]] = []
                for payload in chunks:
                    frame = dict(payload)
                    ev = GatewayEvent(
                        type=frame["type"],
                        data=frame,
                        source="gateway",
                        target=cid,
                    )
                    cursor = session.add_event(ev)
                    frame["cursor"] = cursor
                    frame["seq"] = cursor
                    wire_frames.append(frame)
                # Send an unsequenced control frame, then live frame 1, drop
                # live frame 2, and send live frame 3 (all native wire shapes).
                br.push_server_frame({"type": "status", "message": "streaming"})
                br.push_server_frame(wire_frames[0])
                br.push_server_frame(wire_frames[2])

        bridge = _GatewayBridgeWebSocket(gw, cid, on_handshake_done=_after_hello)
        bridges[cid] = bridge
        created_bridges.append(bridge)
        return bridge

    import praisonai_bot.gateway.client as client_mod

    monkeypatch.setattr(client_mod.websockets, "connect", _fake_connect)

    observed_gaps: List[tuple[int, int]] = []
    client = GatewayClient(
        url="ws://localhost:8765",
        agent_id="a1",
        reconnect=True,
        backoff=BackoffConfig(initial=0.001, max=0.005, jitter=0.0),
    )
    client.on_gap = lambda exp, rec: observed_gaps.append((exp, rec))

    await client.connect()
    final_state = None
    try:
        async def _consume():
            nonlocal final_state
            async for state in client.project():
                final_state = state
                run = state.runs.get("r1")
                if run is not None and run.text == "hello!":
                    break

        await asyncio.wait_for(_consume(), timeout=2.0)
    finally:
        await client.disconnect()

    assert len(created_bridges) == 2
    assert observed_gaps == [(2, 3)]
    assert created_bridges[1].sent[0].get("since") == 1
    assert final_state is not None
    assert final_state.has_transport_gap is False
    assert final_state.runs["r1"].text == "hello!"


@pytest.mark.asyncio
async def test_native_live_message_gap_triggers_auto_resync_and_unsequenced_control_passes(
    monkeypatch,
):
    """Native live message frames with top-level seq/cursor trigger auto-resync
    on a gap, while unsequenced control frames remain unaffected."""
    gw, bridges = _make_real_gateway("a1")
    created_bridges: List[_GatewayBridgeWebSocket] = []

    async def _fake_connect(url, *args, **kwargs):
        conn_num = len(created_bridges) + 1
        cid = f"c-{conn_num}"

        def _after_hello(br: _GatewayBridgeWebSocket) -> None:
            if conn_num == 1:
                sid = gw._client_sessions[cid]
                session = gw.get_session(sid)
                assert session is not None
                wire_frames: List[Dict[str, Any]] = []
                for idx, text in ((1, "first"), (2, "second"), (3, "third")):
                    frame: Dict[str, Any] = {
                        "type": "message",
                        "message_id": f"m{idx}",
                        "sender_id": "agent-1",
                        "content": text,
                    }
                    ev = GatewayEvent(
                        type="message",
                        data=frame,
                        source="gateway",
                        target=cid,
                    )
                    cursor = session.add_event(ev)
                    frame["cursor"] = cursor
                    frame["seq"] = cursor
                    wire_frames.append(frame)
                br.push_server_frame(wire_frames[0])
                br.push_server_frame({"type": "status", "message": "working"})
                # Drop live message 2 and deliver live message 3.
                br.push_server_frame(wire_frames[2])

        bridge = _GatewayBridgeWebSocket(gw, cid, on_handshake_done=_after_hello)
        bridges[cid] = bridge
        created_bridges.append(bridge)
        return bridge

    import praisonai_bot.gateway.client as client_mod

    monkeypatch.setattr(client_mod.websockets, "connect", _fake_connect)

    client = GatewayClient(
        url="ws://localhost:8765",
        agent_id="a1",
        reconnect=True,
        backoff=BackoffConfig(initial=0.001, max=0.005, jitter=0.0),
    )

    await client.connect()
    final_state = None
    try:
        async def _consume():
            nonlocal final_state
            async for state in client.project():
                final_state = state
                if len(state.entries) == 3:
                    break

        await asyncio.wait_for(_consume(), timeout=2.0)
    finally:
        await client.disconnect()

    assert len(created_bridges) == 2
    assert created_bridges[1].sent[0].get("since") == 1
    assert final_state is not None
    assert final_state.has_transport_gap is False
    assert [m.message_id for m in final_state.entries] == ["m1", "m2", "m3"]


@pytest.mark.asyncio
async def test_persistent_store_disconnect_preserves_session_across_resync(
    monkeypatch, tmp_path
):
    """With persistent SQLite storage enabled and real _release_client_session()
    on close, gap auto-resync rehydrates from the store and converges."""
    gw, bridges = _make_real_gateway(
        "a1",
        config=GatewayConfig(
            session_config=SessionConfig(persist=True, persist_path=str(tmp_path))
        ),
    )
    assert gw._session_store is not None

    created_bridges: List[_GatewayBridgeWebSocket] = []

    async def _fake_connect(url, *args, **kwargs):
        conn_num = len(created_bridges) + 1
        cid = f"c-{conn_num}"

        def _after_hello(br: _GatewayBridgeWebSocket) -> None:
            if conn_num == 1:
                sid = gw._client_sessions[cid]
                session = gw.get_session(sid)
                assert session is not None
                ev1 = _make_message_event("m1", "first")
                ev2 = _make_message_event("m2", "second")
                ev3 = _make_message_event("m3", "third")
                session.add_event(ev1)
                session.add_event(ev2)
                session.add_event(ev3)
                br.push_server_frame({"type": "replay", "event": ev1.to_dict()})
                br.push_server_frame({"type": "replay", "event": ev3.to_dict()})

        bridge = _GatewayBridgeWebSocket(gw, cid, on_handshake_done=_after_hello, release_session=True)
        bridges[cid] = bridge
        created_bridges.append(bridge)
        return bridge

    import praisonai_bot.gateway.client as client_mod

    monkeypatch.setattr(client_mod.websockets, "connect", _fake_connect)

    client = GatewayClient(
        url="ws://localhost:8765",
        agent_id="a1",
        reconnect=True,
        backoff=BackoffConfig(initial=0.001, max=0.005, jitter=0.0),
    )

    await client.connect()
    final_state = None
    try:
        async def _consume():
            nonlocal final_state
            async for state in client.project():
                final_state = state
                if len(state.entries) == 3:
                    break

        await asyncio.wait_for(_consume(), timeout=2.0)
    finally:
        await client.disconnect()

    assert len(created_bridges) == 2
    assert created_bridges[1].sent[0].get("since") == 1
    assert final_state is not None
    assert final_state.has_transport_gap is False
    assert [m.message_id for m in final_state.entries] == ["m1", "m2", "m3"]


@pytest.mark.asyncio
async def test_live_turn_auto_resync_recovers_final_and_next_queued_turn_with_persist_false(
    monkeypatch,
):
    """End-to-end against the real WebSocketGateway (persist=False, real
    _run_session_queue, _make_stream_relay, and _release_client_session):
    a mid-turn wire gap triggers default auto-resync, retains the active
    GatewaySession, replays missed stream chunks, delivers the final response,
    and executes a subsequent queued message cleanly."""
    from praisonaiagents.streaming.events import (
        StreamEvent,
        StreamEventEmitter,
        StreamEventType,
    )

    class _PausingStreamingAgent:
        def __init__(self) -> None:
            self.stream_emitter = StreamEventEmitter()
            self.first_turn_paused = asyncio.Event()
            self.release_first_turn = asyncio.Event()
            self.calls: List[str] = []

        async def achat(self, content: str) -> str:
            self.calls.append(content)
            if len(self.calls) == 1:
                for chunk in ("tok-1", "tok-2", "tok-3"):
                    self.stream_emitter.emit(
                        StreamEvent(type=StreamEventType.DELTA_TEXT, content=chunk)
                    )
                    await asyncio.sleep(0)
                self.first_turn_paused.set()
                await self.release_first_turn.wait()
                self.stream_emitter.emit(
                    StreamEvent(type=StreamEventType.DELTA_TEXT, content="tok-4")
                )
                await asyncio.sleep(0)
            return f"answer:{content}"

    agent = _PausingStreamingAgent()
    gw = WebSocketGateway(
        config=GatewayConfig(
            session_config=SessionConfig(persist=False, resume_window=60)
        )
    )
    gw._agents["a1"] = agent

    def _extract_token(payload: Dict[str, Any]) -> Optional[str]:
        if payload.get("type") == "token_stream":
            inner = payload.get("data")
            if isinstance(inner, dict) and isinstance(inner.get("content"), str):
                return inner["content"]
            if isinstance(payload.get("content"), str):
                return payload["content"]
        return None

    def _extract_final(payload: Dict[str, Any]) -> Optional[str]:
        if (
            payload.get("type") == "response"
            and payload.get("status") == "final"
            and isinstance(payload.get("content"), str)
        ):
            return payload["content"]
        return None

    class _LiveBridgeWS:
        def __init__(self, cid: str, *, drop_token: Optional[str] = None) -> None:
            self._cid = cid
            self._drop_token = drop_token
            self._inbox: asyncio.Queue[str] = asyncio.Queue()
            self.sent: List[Dict[str, Any]] = []
            self.closed = False
            self._closed_event = asyncio.Event()
            self._tasks: List[asyncio.Task] = []

        async def send_json(self, data: Dict[str, Any]) -> None:
            if self.closed:
                return
            if self._drop_token is not None and _extract_token(data) == self._drop_token:
                # Simulate a single live stream frame dropped on the wire.
                self._drop_token = None
                return
            await self._inbox.put(json.dumps(data))

        async def send(self, raw: str) -> None:
            payload = json.loads(raw)
            self.sent.append(payload)
            task = asyncio.create_task(
                gw._handle_client_message(self._cid, payload)
            )
            self._tasks.append(task)

        async def recv(self) -> str:
            if self.closed and self._inbox.empty():
                raise websockets.ConnectionClosed(None, None)
            get_task = asyncio.create_task(self._inbox.get())
            closed_task = asyncio.create_task(self._closed_event.wait())
            done, pending = await asyncio.wait(
                {get_task, closed_task}, return_when=asyncio.FIRST_COMPLETED
            )
            for p in pending:
                p.cancel()
            if get_task in done:
                return get_task.result()
            raise websockets.ConnectionClosed(None, None)

        async def close(self) -> None:
            if not self.closed:
                self.closed = True
                self._closed_event.set()
                gw._clients.pop(self._cid, None)
                gw._release_client_session(self._cid)

    created_bridges: List[_LiveBridgeWS] = []

    async def _fake_connect(url, *args, **kwargs):
        conn_num = len(created_bridges) + 1
        cid = f"c-{conn_num}"
        bridge = _LiveBridgeWS(cid, drop_token="tok-2" if conn_num == 1 else None)
        gw._clients[cid] = bridge
        created_bridges.append(bridge)
        return bridge

    import praisonai_bot.gateway.client as client_mod

    monkeypatch.setattr(client_mod.websockets, "connect", _fake_connect)

    observed_gaps: List[tuple[int, int]] = []
    client = GatewayClient(
        url="ws://localhost:8765",
        agent_id="a1",
        reconnect=True,
        backoff=BackoffConfig(initial=0.001, max=0.005, jitter=0.0),
    )
    client.on_gap = lambda exp, rec: observed_gaps.append((exp, rec))

    await client.connect()
    try:
        # Wait for initial connection.
        deadline = asyncio.get_running_loop().time() + 2.0
        while not client.is_connected:
            assert asyncio.get_running_loop().time() < deadline
            await asyncio.sleep(0.01)

        sid = client._session_id
        assert sid is not None
        initial_session = gw.get_session(sid)
        assert initial_session is not None

        # Start active streaming turn; tok-2 is dropped on the wire, triggering
        # default auto-resync while the turn is still executing with persist=False.
        await client.send("first turn")
        await asyncio.wait_for(agent.first_turn_paused.wait(), timeout=2.0)

        seen_tokens: List[str] = []
        seen_finals: List[str] = []

        async def _drive_turns() -> None:
            released = False
            sent_second = False
            async for ev in client.events():
                tok = _extract_token(ev.data)
                if tok is not None:
                    seen_tokens.append(tok)
                    if not released and {"tok-1", "tok-2", "tok-3"}.issubset(seen_tokens):
                        # Reconnect replayed tok-2 & tok-3; let turn 1 finish.
                        released = True
                        agent.release_first_turn.set()
                fin = _extract_final(ev.data)
                if fin is not None:
                    seen_finals.append(fin)
                    if fin == "answer:first turn" and not sent_second:
                        sent_second = True
                        await client.send("second turn")
                    elif fin == "answer:second turn":
                        break

        await asyncio.wait_for(_drive_turns(), timeout=4.0)

        assert len(created_bridges) == 2
        assert len(observed_gaps) == 1
        expected_gap_cursor, got_gap_cursor = observed_gaps[0]
        assert got_gap_cursor == expected_gap_cursor + 1
        assert created_bridges[1].sent[0]["type"] == "hello"
        assert created_bridges[1].sent[0]["session_id"] == sid
        assert created_bridges[1].sent[0]["since"] == expected_gap_cursor - 1
        assert gw.get_session(sid) is initial_session
        assert seen_tokens == ["tok-1", "tok-2", "tok-3", "tok-4"]
        assert seen_finals == ["answer:first turn", "answer:second turn"]
        assert agent.calls == ["first turn", "second turn"]
    finally:
        await client.disconnect()
        for br in created_bridges:
            if br._tasks:
                await asyncio.gather(*br._tasks, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(("live_cursor", "replay_cursor", "has_gap"), [(7, 8, True), (2, 5, False)])
async def test_project_anchors_live_transport_at_the_server_snapshot(monkeypatch, live_cursor, replay_cursor, has_gap):
    from praisonai_bot.gateway.server import GatewaySession

    session = GatewaySession("session", "agent", _sequence=106)
    for _ in range(4):
        session.add_event(GatewayEvent(type=EventType.MESSAGE))

    async def events():
        yield GatewayEvent(type="snapshot", data={"state": session.get_snapshot()})
        yield GatewayEvent(type=EventType.MESSAGE, data={"seq": live_cursor, "cursor": live_cursor})
        yield GatewayEvent(
            type=EventType.MESSAGE, sequence=106 + replay_cursor, data={"cursor": replay_cursor}
        )

    client = GatewayClient("ws://127.0.0.1", agent_id="agent")
    monkeypatch.setattr(client, "events", events)
    projected = [state.has_transport_gap async for state in client.project()]
    assert projected == [False, has_gap, has_gap]
