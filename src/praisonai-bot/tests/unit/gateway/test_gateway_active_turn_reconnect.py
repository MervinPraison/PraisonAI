"""Tests for WebSocketGateway session retention and active-turn reconnects.

Verifies:
- Explicit ``close_session()`` keeps its synchronous close contract even when
  ``session._is_executing`` is ``True``.
- Transport disconnects (``_release_client_session()``) defer eviction while a
  turn is actively executing so reconnecting clients rebind the same live
  ``GatewaySession`` instance, receive replayed stream chunks and the final
  response, and can queue/run subsequent turns.
- Turns that complete while no client is attached record their final frame,
  close cleanly into the resume cache once idle, and replay on reconnect.
- Idle disconnects without a persistent store keep a bounded, TTL-checked
  in-memory resume snapshot pruned by periodic cleanup and isolated by agent.
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List

import pytest

from praisonaiagents.gateway import (
    EventType,
    GatewayConfig,
    GatewayEvent,
    GatewayMessage,
    SessionConfig,
)
from praisonai_bot.gateway.server import WebSocketGateway


class _CaptureWS:
    """Minimal WebSocket stub matching ``WebSocketGateway._send_to_client``."""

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


class _PausingStreamingAgent:
    """Streaming agent whose first turn emits chunks, pauses on an event, then finishes."""

    def __init__(self) -> None:
        from praisonaiagents.streaming.events import StreamEventEmitter

        self.stream_emitter = StreamEventEmitter()
        self.first_turn_paused = asyncio.Event()
        self.release_first_turn = asyncio.Event()
        self.calls: List[str] = []

    async def achat(self, content: str) -> str:
        from praisonaiagents.streaming.events import StreamEvent, StreamEventType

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
        else:
            self.stream_emitter.emit(
                StreamEvent(
                    type=StreamEventType.DELTA_TEXT,
                    content=f"tok-{len(self.calls)}",
                )
            )
            await asyncio.sleep(0)
        return f"answer:{content}"


def _make_message_event(msg_id: str, text: str) -> GatewayEvent:
    return GatewayEvent(
        type=EventType.MESSAGE,
        data={
            "message_id": msg_id,
            "sender_id": "agent-1",
            "content": text,
        },
    )


def _extract_token(frame: Dict[str, Any]) -> str | None:
    if frame.get("type") == "replay":
        ev = frame.get("event", {})
        if ev.get("type") == "token_stream":
            outer = ev.get("data", {})
            inner = outer.get("data") if isinstance(outer.get("data"), dict) else outer
            return inner.get("content")
        return None
    if frame.get("type") == "token_stream":
        inner = frame.get("data") if isinstance(frame.get("data"), dict) else frame
        return inner.get("content")
    return None


def _extract_final(frame: Dict[str, Any]) -> str | None:
    if frame.get("type") == "replay":
        ev = frame.get("event", {})
        if ev.get("type") == "response":
            data = ev.get("data", {})
            if data.get("status") == "final":
                return data.get("content")
        return None
    if frame.get("type") == "response" and frame.get("status") == "final":
        return frame.get("content")
    return None


@pytest.mark.parametrize("persist", [False, True])
def test_explicit_close_session_closes_executing_session_and_returns_true(
    persist: bool, tmp_path
):
    """Explicit ``close_session()`` on an executing session preserves its
    synchronous close contract: returns ``True``, marks inactive, and removes
    the session from ``_sessions``."""
    cfg = (
        GatewayConfig(
            session_config=SessionConfig(persist=True, persist_path=str(tmp_path))
        )
        if persist
        else GatewayConfig(session_config=SessionConfig(persist=False))
    )
    gw = WebSocketGateway(config=cfg)
    gw._agents["a1"] = object()

    session = gw.create_session("a1", client_id="c-1")
    sid = session.session_id
    gw._client_sessions["c-1"] = sid
    session.mark_executing(True)

    assert gw.close_session(sid) is True
    assert gw.get_session(sid) is None
    assert session.is_active is False


@pytest.mark.asyncio
async def test_transport_disconnect_during_active_turn_keeps_live_session_and_delivers_final_and_next_queued_message():
    """A transport disconnect (``_release_client_session``) while
    ``_run_session_queue`` is executing keeps the same live ``GatewaySession``,
    replays missed stream frames on ``hello`` reconnect, delivers the final
    response, and runs the next queued message and a subsequent idle turn."""
    agent = _PausingStreamingAgent()
    gw = WebSocketGateway(
        config=GatewayConfig(session_config=SessionConfig(persist=False))
    )
    gw._agents["a1"] = agent

    ws1 = _CaptureWS()
    gw._clients["c-1"] = ws1
    await gw._handle_client_message("c-1", {"type": "hello", "agent_id": "a1"})
    hello1 = await ws1.next_frame()
    assert hello1["type"] == "hello_ok"
    sid = hello1["session_id"]
    original_session = gw.get_session(sid)
    assert original_session is not None

    await gw._handle_client_message("c-1", {"type": "message", "content": "first turn"})
    await asyncio.wait_for(agent.first_turn_paused.wait(), timeout=2.0)
    # Wait until the 3 initial streamed tokens have been recorded/sent.
    deadline = asyncio.get_running_loop().time() + 2.0
    while sum(1 for f in ws1.sent if _extract_token(f) is not None) < 3:
        assert asyncio.get_running_loop().time() < deadline
        await asyncio.sleep(0.01)

    # Simulate client having only seen up through tok-1 (cursor 2) when ws1 drops.
    tok1_cursor = next(
        f["cursor"] for f in ws1.sent if _extract_token(f) == "tok-1"
    )
    gw._clients.pop("c-1", None)
    gw._release_client_session("c-1")

    # Transport disconnect deferred eviction while the turn is active.
    assert gw.get_session(sid) is original_session
    assert original_session._client_id is None
    assert original_session._close_when_idle is True

    # Reconnect on c-2 requesting replay since tok-1.
    ws2 = _CaptureWS()
    gw._clients["c-2"] = ws2
    await gw._handle_client_message(
        "c-2",
        {"type": "hello", "agent_id": "a1", "session_id": sid, "since": tok1_cursor},
    )
    assert gw.get_session(sid) is original_session
    assert original_session._client_id == "c-2"
    assert original_session._close_when_idle is False

    # Queue turn 2 while turn 1 is still paused, then release turn 1.
    await gw._handle_client_message("c-2", {"type": "message", "content": "second turn"})
    agent.release_first_turn.set()

    tokens: List[str] = []
    finals: List[str] = []
    deadline = asyncio.get_running_loop().time() + 3.0
    while len(finals) < 2:
        remaining = deadline - asyncio.get_running_loop().time()
        assert remaining > 0
        frame = await ws2.next_frame(timeout=remaining)
        tok = _extract_token(frame)
        if tok is not None:
            tokens.append(tok)
        fin = _extract_final(frame)
        if fin is not None:
            finals.append(fin)

    # Wait for queue runner finally block to mark session idle.
    deadline = asyncio.get_running_loop().time() + 2.0
    while original_session._is_executing:
        assert asyncio.get_running_loop().time() < deadline
        await asyncio.sleep(0.01)

    # Verify a third turn runs cleanly after going idle.
    await gw._handle_client_message("c-2", {"type": "message", "content": "third turn"})
    deadline = asyncio.get_running_loop().time() + 2.0
    while len(finals) < 3:
        remaining = deadline - asyncio.get_running_loop().time()
        assert remaining > 0
        frame = await ws2.next_frame(timeout=remaining)
        tok = _extract_token(frame)
        if tok is not None:
            tokens.append(tok)
        fin = _extract_final(frame)
        if fin is not None:
            finals.append(fin)

    assert tokens == ["tok-2", "tok-3", "tok-4", "tok-2", "tok-3"]
    assert finals == ["answer:first turn", "answer:second turn", "answer:third turn"]
    assert agent.calls == ["first turn", "second turn", "third turn"]
    assert original_session._is_executing is False


@pytest.mark.asyncio
async def test_active_turn_finishing_while_disconnected_closes_into_cache_replays_final_and_runs_next_message():
    """If an active turn completes while the client is momentarily disconnected
    (``_client_id is None``), ``_run_session_queue`` records trailing stream and
    final frames, marks the session idle, and closes it into ``_closed_sessions``
    so reconnect replays the final response and accepts the next turn."""
    agent = _PausingStreamingAgent()
    gw = WebSocketGateway(
        config=GatewayConfig(session_config=SessionConfig(persist=False))
    )
    gw._agents["a1"] = agent

    ws1 = _CaptureWS()
    gw._clients["c-1"] = ws1
    await gw._handle_client_message("c-1", {"type": "hello", "agent_id": "a1"})
    hello1 = await ws1.next_frame()
    sid = hello1["session_id"]
    original_session = gw.get_session(sid)
    assert original_session is not None

    await gw._handle_client_message("c-1", {"type": "message", "content": "first turn"})
    await asyncio.wait_for(agent.first_turn_paused.wait(), timeout=2.0)
    deadline = asyncio.get_running_loop().time() + 2.0
    while sum(1 for f in ws1.sent if _extract_token(f) is not None) < 3:
        assert asyncio.get_running_loop().time() < deadline
        await asyncio.sleep(0.01)

    tok3_cursor = next(
        f["cursor"] for f in ws1.sent if _extract_token(f) == "tok-3"
    )

    # Disconnect c-1 mid-turn.
    gw._clients.pop("c-1", None)
    gw._release_client_session("c-1")
    assert gw.get_session(sid) is original_session
    assert original_session._client_id is None
    assert original_session._close_when_idle is True

    # Let turn 1 finish while no client is attached.
    agent.release_first_turn.set()
    deadline = asyncio.get_running_loop().time() + 2.0
    while gw.get_session(sid) is not None:
        assert asyncio.get_running_loop().time() < deadline
        await asyncio.sleep(0.01)

    assert original_session._is_executing is False
    assert sid in gw._closed_sessions
    assert gw._closed_sessions[sid]["is_executing"] is False

    # Reconnect on c-2 and verify tok-4 + final response replay, then run turn 2.
    ws2 = _CaptureWS()
    gw._clients["c-2"] = ws2
    await gw._handle_client_message(
        "c-2",
        {"type": "hello", "agent_id": "a1", "session_id": sid, "since": tok3_cursor},
    )
    resumed = gw.get_session(sid)
    assert resumed is not None
    assert resumed._is_executing is False

    replayed_tokens = [
        tok for f in ws2.sent if (tok := _extract_token(f)) is not None
    ]
    replayed_finals = [
        fin for f in ws2.sent if (fin := _extract_final(f)) is not None
    ]
    assert replayed_tokens == ["tok-4"]
    assert replayed_finals == ["answer:first turn"]

    await gw._handle_client_message("c-2", {"type": "message", "content": "second turn"})
    deadline = asyncio.get_running_loop().time() + 2.0
    while True:
        remaining = deadline - asyncio.get_running_loop().time()
        assert remaining > 0
        frame = await ws2.next_frame(timeout=remaining)
        fin = _extract_final(frame)
        if fin == "answer:second turn":
            break

    assert agent.calls == ["first turn", "second turn"]


@pytest.mark.asyncio
async def test_join_reconnect_during_active_turn_does_not_spawn_duplicate_queue_runner():
    """Reconnecting via legacy ``join`` to a live executing session (even when
    ``_was_resumed`` is ``True``) keeps one queue runner instead of starting a
    duplicate ``_run_session_queue`` task."""
    agent = _PausingStreamingAgent()
    gw = WebSocketGateway(
        config=GatewayConfig(session_config=SessionConfig(persist=False))
    )
    gw._agents["a1"] = agent

    ws1 = _CaptureWS()
    gw._clients["c-1"] = ws1
    await gw._handle_client_message("c-1", {"type": "join", "agent_id": "a1"})
    joined1 = await ws1.next_frame()
    sid = joined1["session_id"]
    session = gw.get_session(sid)
    assert session is not None
    session._was_resumed = True

    await gw._handle_client_message("c-1", {"type": "message", "content": "first turn"})
    await asyncio.wait_for(agent.first_turn_paused.wait(), timeout=2.0)

    gw._clients.pop("c-1", None)
    gw._release_client_session("c-1")
    assert gw.get_session(sid) is session

    ws2 = _CaptureWS()
    gw._clients["c-2"] = ws2
    await gw._handle_client_message(
        "c-2",
        {"type": "join", "agent_id": "a1", "session_id": sid, "since": 1},
    )
    assert gw.get_session(sid) is session
    assert session._client_id == "c-2"

    await gw._handle_client_message("c-2", {"type": "message", "content": "second turn"})
    agent.release_first_turn.set()

    finals: List[str] = []
    deadline = asyncio.get_running_loop().time() + 3.0
    while len(finals) < 2:
        remaining = deadline - asyncio.get_running_loop().time()
        assert remaining > 0
        frame = await ws2.next_frame(timeout=remaining)
        fin = _extract_final(frame)
        if fin is not None:
            finals.append(fin)

    assert finals == ["answer:first turn", "answer:second turn"]
    assert agent.calls == ["first turn", "second turn"]
    assert session._is_executing is False
    assert session._queue_running is False


@pytest.mark.asyncio
async def test_late_disconnect_of_previous_client_does_not_close_rebound_session():
    """A delayed disconnect of ``c-1`` after ``c-2`` has rebound the session
    must neither close nor detach ``c-2``'s session."""
    gw = WebSocketGateway(
        config=GatewayConfig(session_config=SessionConfig(persist=False))
    )
    gw._agents["a1"] = object()

    ws1 = _CaptureWS()
    gw._clients["c-1"] = ws1
    await gw._handle_client_message("c-1", {"type": "hello", "agent_id": "a1"})
    sid = (await ws1.next_frame())["session_id"]

    ws2 = _CaptureWS()
    gw._clients["c-2"] = ws2
    await gw._handle_client_message(
        "c-2", {"type": "hello", "agent_id": "a1", "session_id": sid}
    )
    session = gw.get_session(sid)
    assert session is not None and session._client_id == "c-2"

    # Delayed cleanup of c-1 arrives after c-2 already owns the session.
    gw._clients.pop("c-1", None)
    gw._release_client_session("c-1")

    assert gw.get_session(sid) is session
    assert session._client_id == "c-2"
    assert session.is_active is True


@pytest.mark.asyncio
async def test_in_memory_closed_session_cache_preserves_state_expiry_isolation_and_periodic_cleanup():
    """When ``persist=False`` and ``resume_window > 0``, closing an idle session
    retains a bounded, TTL-checked snapshot in ``_closed_sessions`` that:
    - preserves state, messages, and replay events across reconnect,
    - rejects cross-agent resume without evicting the owner's snapshot, and
    - is purged by ``_prune_expired_sessions()`` once expired."""
    gw = WebSocketGateway(
        config=GatewayConfig(
            session_config=SessionConfig(persist=False, resume_window=60)
        )
    )
    gw._agents["finance"] = object()
    gw._agents["support"] = object()
    assert gw._session_store is None

    session = gw.create_session("finance", client_id="c-owner")
    sid = session.session_id
    gw._client_sessions["c-owner"] = sid
    session.set_state("topic", "billing")
    session.add_message(
        GatewayMessage(
            content="secret",
            sender_id="agent-1",
            session_id=sid,
            message_id="m1",
        )
    )
    session.add_event(_make_message_event("m1", "secret"))
    session.add_event(_make_message_event("m2", "secret-2"))

    # Owner disconnects through the production handler.
    gw._release_client_session("c-owner")
    assert gw.get_session(sid) is None
    assert sid in gw._closed_sessions

    # Another agent cannot resume or evict the cached session.
    intruder = _CaptureWS()
    gw._clients["c-intruder"] = intruder
    await gw._handle_client_message(
        "c-intruder",
        {"type": "hello", "agent_id": "support", "session_id": sid, "since": 0},
    )
    reply = await intruder.next_frame()
    assert reply["type"] == "hello_error"
    assert sid in gw._closed_sessions

    # Legitimate agent still resumes with state, messages, and missed events.
    owner2 = _CaptureWS()
    gw._clients["c-owner-2"] = owner2
    await gw._handle_client_message(
        "c-owner-2",
        {"type": "hello", "agent_id": "finance", "session_id": sid, "since": 1},
    )
    hello_ok = await owner2.next_frame()
    replayed = await owner2.next_frame()
    assert hello_ok["type"] == "hello_ok"
    assert hello_ok["resumed"] is True
    assert replayed["type"] == "replay"
    assert replayed["event"]["data"]["message_id"] == "m2"

    resumed = gw.get_session(sid)
    assert resumed is not None
    assert resumed.get_state()["topic"] == "billing"
    assert [m.message_id for m in resumed.get_messages()] == ["m1"]

    # Closing again and expiring the TTL lets periodic cleanup purge it cleanly.
    gw._release_client_session("c-owner-2")
    assert sid in gw._closed_sessions
    gw._session_ttls[sid] = 0.0
    assert gw._prune_expired_sessions() == 1
    assert sid not in gw._closed_sessions
    assert sid not in gw._session_ttls

    fresh, replay_events = gw.resume_or_create_session(
        session_id=sid, agent_id="finance", client_id="c-owner-3", since_cursor=0
    )
    assert replay_events == []
    assert fresh._event_cursor == 0


@pytest.mark.asyncio
async def test_slow_owner_eviction_does_not_reorder_observer_stream_chunks():
    """When the owner's bounded outbound queue fills and triggers slow-consumer
    eviction, healthy observers still receive stream chunks in strict order
    without waiting for the owner's eviction to finish."""
    gw = WebSocketGateway(
        config=GatewayConfig(
            session_config=SessionConfig(persist=False),
            max_queued_frames=1,
        )
    )
    gw._agents["a1"] = object()

    eviction_close_started = asyncio.Event()
    release_eviction_close = asyncio.Event()

    class _SlowOwnerWS:
        def __init__(self) -> None:
            self.send_gate = asyncio.Event()

        async def send_json(self, data: Dict[str, Any]) -> None:
            await self.send_gate.wait()

        async def close(self, code: int | None = None, reason: str | None = None) -> None:
            eviction_close_started.set()
            await release_eviction_close.wait()

    owner_ws = _SlowOwnerWS()
    observer_ws = _CaptureWS()
    gw._clients["owner"] = owner_ws
    gw._clients["viewer"] = observer_ws
    gw._client_scopes["viewer"] = ["read"]
    gw._register_client_conn("owner", owner_ws)
    gw._register_client_conn("viewer", observer_ws)

    try:
        session = gw.create_session("a1", client_id="owner", visibility="shared")
        gw._client_sessions["owner"] = session.session_id
        session.mark_executing(True)
        gw.attach(session.session_id, "viewer", role="viewer")

        # Fill owner's 1-frame outbound queue (1 in flight in send_json + 1 queued).
        owner_conn = gw._client_conns["owner"]
        assert owner_conn.offer({"type": "status", "message": "in-flight"}) is True
        await asyncio.sleep(0)  # writer task pulls in-flight frame and blocks on send_gate
        assert owner_conn.offer({"type": "status", "message": "queued-full"}) is True

        ev1 = GatewayEvent(
            type=EventType.TOKEN_STREAM,
            data={"content": "tok-1", "session_id": session.session_id},
            source="a1",
            target="owner",
        )
        ev2 = GatewayEvent(
            type=EventType.TOKEN_STREAM,
            data={"content": "tok-2", "session_id": session.session_id},
            source="a1",
            target="owner",
        )

        # First chunk overflows owner's queue and blocks inside owner_ws.close().
        t1 = asyncio.create_task(gw._deliver_stream_event(session, "owner", ev1))
        await asyncio.wait_for(eviction_close_started.wait(), timeout=2.0)

        # Second chunk arrives while owner eviction is still pending.
        t2 = asyncio.create_task(gw._deliver_stream_event(session, "owner", ev2))
        await asyncio.wait_for(t2, timeout=2.0)

        # Viewer must receive tok-1 strictly before tok-2, even while owner eviction is blocked.
        f1 = await observer_ws.next_frame()
        f2 = await observer_ws.next_frame()
        assert [_extract_token(f1), _extract_token(f2)] == ["tok-1", "tok-2"]
        assert f1["seq"] < f2["seq"]

        release_eviction_close.set()
        owner_ws.send_gate.set()
        await asyncio.wait_for(t1, timeout=2.0)
    finally:
        release_eviction_close.set()
        owner_ws.send_gate.set()
        for cid in ("owner", "viewer"):
            await gw._teardown_client_conn(cid)
