"""Tests for WebSocketGateway active-turn session retention and queue rebinding.

Verifies:
- Explicit ``close_session()`` keeps its synchronous close contract even when
  ``session._is_executing`` is ``True``.
- Transport disconnects (``_release_client_session()``) honor ``resume_window``:
  - ``resume_window=0`` removes an executing session immediately (matching ``main``).
  - ``resume_window > 0`` defers eviction while a turn is actively executing so
    a reconnect within the window rebinds the same live ``GatewaySession``,
    receives replayed stream chunks and the final response, and processes the
    next queued message.
  - Expiring ``resume_window`` while a turn is still active evicts the stale
    session on reconnect (and skips persisting if the turn finishes after expiry)
    without letting trailing frames leak into a replacement session.
- Turns that complete while disconnected within ``resume_window`` (with a
  persistent store) record their final frame, close cleanly as idle, replay on
  reconnect, and accept the next turn.
- Slow-owner eviction does not stall or reorder stream chunks for healthy
  observers.
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List

import pytest

from praisonaiagents.gateway import (
    EventType,
    GatewayConfig,
    GatewayEvent,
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
async def test_disabled_resume_window_closes_executing_session_on_disconnect():
    """With ``SessionConfig(persist=False, resume_window=0)``, disconnecting an
    executing session removes it immediately instead of keeping it resumable."""
    agent = _PausingStreamingAgent()
    gw = WebSocketGateway(
        config=GatewayConfig(
            session_config=SessionConfig(persist=False, resume_window=0)
        )
    )
    gw._agents["a1"] = agent

    ws1 = _CaptureWS()
    gw._clients["c-1"] = ws1
    await gw._handle_client_message("c-1", {"type": "hello", "agent_id": "a1"})
    sid = (await ws1.next_frame())["session_id"]
    original = gw.get_session(sid)
    assert original is not None

    await gw._handle_client_message("c-1", {"type": "message", "content": "first turn"})
    await asyncio.wait_for(agent.first_turn_paused.wait(), timeout=2.0)

    gw._clients.pop("c-1", None)
    gw._release_client_session("c-1")

    assert gw.get_session(sid) is None
    assert original.is_active is False

    # Reconnecting with the old session ID starts a fresh session rather than rebinding.
    ws2 = _CaptureWS()
    gw._clients["c-2"] = ws2
    await gw._handle_client_message(
        "c-2", {"type": "hello", "agent_id": "a1", "session_id": sid, "since": 0}
    )
    hello2 = await ws2.next_frame()
    assert hello2["type"] == "hello_ok"
    assert hello2["resumed"] is False
    replacement = gw.get_session(sid)
    assert replacement is not None and replacement is not original
    assert replacement._event_cursor == 0

    # Release the old turn and verify it does not leak frames into or close the replacement.
    agent.release_first_turn.set()
    deadline = asyncio.get_running_loop().time() + 2.0
    while original._is_executing:
        assert asyncio.get_running_loop().time() < deadline
        await asyncio.sleep(0.01)

    assert gw.get_session(sid) is replacement
    assert replacement.is_active is True
    assert replacement._event_cursor == 0


@pytest.mark.asyncio
async def test_transport_disconnect_during_active_turn_keeps_live_session_and_delivers_final_and_next_queued_message():
    """A transport disconnect (``_release_client_session``) within
    ``resume_window`` while ``_run_session_queue`` is executing keeps the same
    live ``GatewaySession``, replays missed stream frames on ``hello``
    reconnect, delivers the final response, and runs the next queued message
    and a subsequent idle turn."""
    agent = _PausingStreamingAgent()
    gw = WebSocketGateway(
        config=GatewayConfig(
            session_config=SessionConfig(persist=False, resume_window=60)
        )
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
    deadline = asyncio.get_running_loop().time() + 2.0
    while sum(1 for f in ws1.sent if _extract_token(f) is not None) < 3:
        assert asyncio.get_running_loop().time() < deadline
        await asyncio.sleep(0.01)

    tok1_cursor = next(
        f["cursor"] for f in ws1.sent if _extract_token(f) == "tok-1"
    )
    gw._clients.pop("c-1", None)
    gw._release_client_session("c-1")

    # Transport disconnect deferred eviction within resume_window.
    assert gw.get_session(sid) is original_session
    assert original_session._client_id is None
    assert original_session._close_when_idle is True
    assert original_session._resume_deadline is not None

    # Reconnect on c-2 within the window requesting replay since tok-1.
    ws2 = _CaptureWS()
    gw._clients["c-2"] = ws2
    await gw._handle_client_message(
        "c-2",
        {"type": "hello", "agent_id": "a1", "session_id": sid, "since": tok1_cursor},
    )
    assert gw.get_session(sid) is original_session
    assert original_session._client_id == "c-2"
    assert original_session._close_when_idle is False
    assert original_session._resume_deadline is None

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
async def test_resume_window_expiry_while_turn_still_active_evicts_session_and_starts_fresh():
    """If ``resume_window`` expires while a detached turn is still executing,
    a reconnecting client must not rebind the expired session: the server
    evicts it and creates a fresh session, and the finishing old turn must not
    leak frames into or close the replacement session."""
    agent = _PausingStreamingAgent()
    gw = WebSocketGateway(
        config=GatewayConfig(
            session_config=SessionConfig(persist=False, resume_window=60)
        )
    )
    gw._agents["a1"] = agent

    ws1 = _CaptureWS()
    gw._clients["c-1"] = ws1
    await gw._handle_client_message("c-1", {"type": "hello", "agent_id": "a1"})
    sid = (await ws1.next_frame())["session_id"]
    original = gw.get_session(sid)
    assert original is not None

    await gw._handle_client_message("c-1", {"type": "message", "content": "first turn"})
    await asyncio.wait_for(agent.first_turn_paused.wait(), timeout=2.0)

    gw._clients.pop("c-1", None)
    gw._release_client_session("c-1")
    assert gw.get_session(sid) is original
    assert original._resume_deadline is not None

    # Expire the resume window while turn 1 is still active.
    original._resume_deadline = 0.0

    ws2 = _CaptureWS()
    gw._clients["c-2"] = ws2
    await gw._handle_client_message(
        "c-2", {"type": "hello", "agent_id": "a1", "session_id": sid, "since": 0}
    )
    hello2 = await ws2.next_frame()
    assert hello2["type"] == "hello_ok"
    assert hello2["resumed"] is False
    assert hello2["cursor"] == 0

    replacement = gw.get_session(sid)
    assert replacement is not None and replacement is not original
    assert original.is_active is False
    assert replacement._event_cursor == 0

    # Let the expired turn finish; it must not affect the replacement session.
    agent.release_first_turn.set()
    deadline = asyncio.get_running_loop().time() + 2.0
    while original._is_executing:
        assert asyncio.get_running_loop().time() < deadline
        await asyncio.sleep(0.01)

    assert gw.get_session(sid) is replacement
    assert replacement.is_active is True
    assert replacement._event_cursor == 0
    assert [_extract_final(f) for f in ws2.sent if _extract_final(f) is not None] == []


@pytest.mark.asyncio
async def test_active_turn_finishing_while_disconnected_persists_final_and_runs_next_message(
    tmp_path,
):
    """With a persistent store and ``resume_window > 0``, if an active turn
    completes while the client is disconnected within the window,
    ``_run_session_queue`` records trailing stream and final frames, marks the
    session idle, and persists it so reconnect replays the final response and
    runs the next turn."""
    agent = _PausingStreamingAgent()
    gw = WebSocketGateway(
        config=GatewayConfig(
            session_config=SessionConfig(
                persist=True, persist_path=str(tmp_path), resume_window=60
            )
        )
    )
    gw._agents["a1"] = agent

    ws1 = _CaptureWS()
    gw._clients["c-1"] = ws1
    await gw._handle_client_message("c-1", {"type": "hello", "agent_id": "a1"})
    sid = (await ws1.next_frame())["session_id"]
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

    # Let turn 1 finish while disconnected within the resume window.
    agent.release_first_turn.set()
    deadline = asyncio.get_running_loop().time() + 2.0
    while gw.get_session(sid) is not None:
        assert asyncio.get_running_loop().time() < deadline
        await asyncio.sleep(0.01)

    assert original_session._is_executing is False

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
async def test_active_turn_finishing_after_resume_window_expiry_closes_without_persisting(
    tmp_path,
):
    """If a detached turn finishes after ``resume_window`` has already expired,
    ``_run_session_queue`` closes the session with ``persist=False`` instead of
    writing a fresh resume TTL."""
    agent = _PausingStreamingAgent()
    gw = WebSocketGateway(
        config=GatewayConfig(
            session_config=SessionConfig(
                persist=True, persist_path=str(tmp_path), resume_window=60
            )
        )
    )
    gw._agents["a1"] = agent

    ws1 = _CaptureWS()
    gw._clients["c-1"] = ws1
    await gw._handle_client_message("c-1", {"type": "hello", "agent_id": "a1"})
    sid = (await ws1.next_frame())["session_id"]
    original = gw.get_session(sid)
    assert original is not None

    await gw._handle_client_message("c-1", {"type": "message", "content": "first turn"})
    await asyncio.wait_for(agent.first_turn_paused.wait(), timeout=2.0)

    gw._clients.pop("c-1", None)
    gw._release_client_session("c-1")
    original._resume_deadline = 0.0

    agent.release_first_turn.set()
    deadline = asyncio.get_running_loop().time() + 2.0
    while gw.get_session(sid) is not None:
        assert asyncio.get_running_loop().time() < deadline
        await asyncio.sleep(0.01)

    assert original._is_executing is False
    assert sid not in gw._session_ttls
    assert gw._session_store is not None
    assert gw._session_store.session_exists(sid) is False

    # A later reconnect must start fresh rather than restoring the stale initial snapshot.
    ws2 = _CaptureWS()
    gw._clients["c-2"] = ws2
    await gw._handle_client_message(
        "c-2", {"type": "hello", "agent_id": "a1", "session_id": sid, "since": 0}
    )
    hello2 = await ws2.next_frame()
    assert hello2["type"] == "hello_ok"
    assert hello2["resumed"] is False
    assert hello2["cursor"] == 0


@pytest.mark.asyncio
async def test_expired_live_session_rejects_unauthorized_operator_and_wrong_agent_without_deleting(
    tmp_path,
):
    """An unauthorized operator or wrong agent attempting to resume an expired
    live session must be rejected without closing the live session or deleting
    its stored record."""
    agent = _PausingStreamingAgent()
    gw = WebSocketGateway(
        config=GatewayConfig(
            session_config=SessionConfig(
                persist=True, persist_path=str(tmp_path), resume_window=60
            )
        )
    )
    gw._agents["finance"] = agent
    gw._agents["support"] = object()

    ws_owner = _CaptureWS()
    gw._clients["c-owner"] = ws_owner
    gw._client_principals["c-owner"] = "op-a"
    await gw._handle_client_message("c-owner", {"type": "hello", "agent_id": "finance"})
    sid = (await ws_owner.next_frame())["session_id"]
    original = gw.get_session(sid)
    assert original is not None and original._owner == "op-a"
    assert gw._session_store is not None and gw._session_store.session_exists(sid)

    await gw._handle_client_message("c-owner", {"type": "message", "content": "first turn"})
    await asyncio.wait_for(agent.first_turn_paused.wait(), timeout=2.0)

    gw._clients.pop("c-owner", None)
    gw._release_client_session("c-owner")
    original._resume_deadline = 0.0

    # Different operator cannot evict or hijack the expired session.
    ws_other_op = _CaptureWS()
    gw._clients["c-other-op"] = ws_other_op
    gw._client_principals["c-other-op"] = "op-b"
    await gw._handle_client_message(
        "c-other-op",
        {"type": "hello", "agent_id": "finance", "session_id": sid, "since": 0},
    )
    err1 = await ws_other_op.next_frame()
    assert err1["type"] == "hello_error"
    assert gw.get_session(sid) is original
    assert gw._session_store.session_exists(sid) is True

    # Same operator with wrong agent cannot evict the expired session either.
    ws_wrong_agent = _CaptureWS()
    gw._clients["c-wrong-agent"] = ws_wrong_agent
    gw._client_principals["c-wrong-agent"] = "op-a"
    await gw._handle_client_message(
        "c-wrong-agent",
        {"type": "hello", "agent_id": "support", "session_id": sid, "since": 0},
    )
    err2 = await ws_wrong_agent.next_frame()
    assert err2["type"] == "hello_error"
    assert gw.get_session(sid) is original
    assert gw._session_store.session_exists(sid) is True

    # Legitimate owner + agent gets a clean eviction and fresh session.
    ws_owner2 = _CaptureWS()
    gw._clients["c-owner-2"] = ws_owner2
    gw._client_principals["c-owner-2"] = "op-a"
    await gw._handle_client_message(
        "c-owner-2",
        {"type": "hello", "agent_id": "finance", "session_id": sid, "since": 0},
    )
    hello2 = await ws_owner2.next_frame()
    assert hello2["type"] == "hello_ok"
    assert hello2["resumed"] is False
    replacement = gw.get_session(sid)
    assert replacement is not None and replacement is not original

    agent.release_first_turn.set()
    deadline = asyncio.get_running_loop().time() + 2.0
    while original._is_executing:
        assert asyncio.get_running_loop().time() < deadline
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_explicit_leave_closes_executing_session_immediately():
    """An explicit ``leave`` frame closes an owned executing session
    immediately instead of deferring like a transport drop."""
    agent = _PausingStreamingAgent()
    gw = WebSocketGateway(
        config=GatewayConfig(
            session_config=SessionConfig(persist=False, resume_window=60)
        )
    )
    gw._agents["a1"] = agent

    ws1 = _CaptureWS()
    gw._clients["c-1"] = ws1
    await gw._handle_client_message("c-1", {"type": "hello", "agent_id": "a1"})
    sid = (await ws1.next_frame())["session_id"]
    original = gw.get_session(sid)
    assert original is not None

    await gw._handle_client_message("c-1", {"type": "message", "content": "first turn"})
    await asyncio.wait_for(agent.first_turn_paused.wait(), timeout=2.0)

    await gw._handle_client_message("c-1", {"type": "leave"})
    assert gw.get_session(sid) is None
    assert original.is_active is False
    assert any(f.get("type") == "left" and f.get("session_id") == sid for f in ws1.sent)

    agent.release_first_turn.set()
    deadline = asyncio.get_running_loop().time() + 2.0
    while original._is_executing:
        assert asyncio.get_running_loop().time() < deadline
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_detached_turn_does_not_leak_frames_to_client_bound_to_different_session():
    """If the original client detaches mid-turn and binds to a different
    session on the same client ID, the detached runner must record into the
    old session without leaking frames to that client."""
    agent = _PausingStreamingAgent()
    gw = WebSocketGateway(
        config=GatewayConfig(
            session_config=SessionConfig(persist=False, resume_window=60)
        )
    )
    gw._agents["a1"] = agent

    ws = _CaptureWS()
    gw._clients["c-1"] = ws
    await gw._handle_client_message("c-1", {"type": "hello", "agent_id": "a1"})
    sid1 = (await ws.next_frame())["session_id"]
    session1 = gw.get_session(sid1)
    assert session1 is not None

    await gw._handle_client_message("c-1", {"type": "message", "content": "first turn"})
    await asyncio.wait_for(agent.first_turn_paused.wait(), timeout=2.0)

    # Detach c-1 from session1, then bind the same client_id to a brand new session2.
    gw._release_client_session("c-1")
    assert session1._client_id is None
    await gw._handle_client_message("c-1", {"type": "hello", "agent_id": "a1"})
    sid2 = gw._client_sessions["c-1"]
    assert sid2 != sid1
    ws.sent.clear()

    # Finish turn 1 on session1; c-1 must receive nothing from session1.
    agent.release_first_turn.set()
    deadline = asyncio.get_running_loop().time() + 2.0
    while session1._is_executing:
        assert asyncio.get_running_loop().time() < deadline
        await asyncio.sleep(0.01)

    assert ws.sent == []
    assert any(
        ev.type == "response" and ev.data.get("status") == "final"
        for ev in session1._events
    )


@pytest.mark.asyncio
async def test_concurrent_join_on_restored_session_starts_single_queue_runner():
    """Two concurrent ``join`` frames for a restored session with pending work
    must reserve ``_queue_running`` synchronously so only one runner starts."""
    agent = _PausingStreamingAgent()
    gw = WebSocketGateway(
        config=GatewayConfig(
            session_config=SessionConfig(persist=False, resume_window=60)
        )
    )
    gw._agents["a1"] = agent

    session = gw.create_session("a1", client_id=None)
    sid = session.session_id
    session._was_resumed = True
    await session.queue_message("first turn")
    await session.queue_message("second turn")

    ws1 = _CaptureWS()
    ws2 = _CaptureWS()
    gw._clients["c-1"] = ws1
    gw._clients["c-2"] = ws2

    await asyncio.gather(
        gw._handle_client_message(
            "c-1", {"type": "join", "agent_id": "a1", "session_id": sid}
        ),
        gw._handle_client_message(
            "c-2", {"type": "join", "agent_id": "a1", "session_id": sid}
        ),
    )

    await asyncio.wait_for(agent.first_turn_paused.wait(), timeout=2.0)
    # Only turn 1 should have started while paused; turn 2 stays queued until turn 1 finishes.
    assert agent.calls == ["first turn"]

    agent.release_first_turn.set()
    deadline = asyncio.get_running_loop().time() + 3.0
    while session._is_executing:
        assert asyncio.get_running_loop().time() < deadline
        await asyncio.sleep(0.01)

    assert agent.calls == ["first turn", "second turn"]



@pytest.mark.asyncio
async def test_join_reconnect_during_active_turn_does_not_spawn_duplicate_queue_runner():
    """Reconnecting via legacy ``join`` to a live executing session (even when
    ``_was_resumed`` is ``True``) keeps one queue runner instead of starting a
    duplicate ``_run_session_queue`` task."""
    agent = _PausingStreamingAgent()
    gw = WebSocketGateway(
        config=GatewayConfig(
            session_config=SessionConfig(persist=False, resume_window=60)
        )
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
        config=GatewayConfig(
            session_config=SessionConfig(persist=False, resume_window=60)
        )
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

    gw._clients.pop("c-1", None)
    gw._release_client_session("c-1")

    assert gw.get_session(sid) is session
    assert session._client_id == "c-2"
    assert session.is_active is True


@pytest.mark.asyncio
async def test_slow_owner_eviction_does_not_reorder_observer_stream_chunks():
    """When the owner's bounded outbound queue fills and triggers slow-consumer
    eviction, healthy observers still receive stream chunks in strict order
    without waiting for the owner's eviction to finish."""
    gw = WebSocketGateway(
        config=GatewayConfig(
            session_config=SessionConfig(persist=False, resume_window=60),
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

        owner_conn = gw._client_conns["owner"]
        assert owner_conn.offer({"type": "status", "message": "in-flight"}) is True
        await asyncio.sleep(0)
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

        t1 = asyncio.create_task(gw._deliver_stream_event(session, "owner", ev1))
        await asyncio.wait_for(eviction_close_started.wait(), timeout=2.0)

        t2 = asyncio.create_task(gw._deliver_stream_event(session, "owner", ev2))
        await asyncio.wait_for(t2, timeout=2.0)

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


@pytest.mark.asyncio
async def test_join_snapshot_branch_replays_tail_events_recorded_during_paused_snapshot_send():
    """When legacy ``join`` enters the ``resync_required`` snapshot branch while
    a turn is active and the turn completes while the snapshot send is paused,
    the tail flush anchored at ``snapshot['event_cursor']`` replays the final
    answer before live delivery rebinds."""
    agent = _PausingStreamingAgent()
    gw = WebSocketGateway(
        config=GatewayConfig(
            session_config=SessionConfig(persist=False, resume_window=60)
        )
    )
    gw._agents["a1"] = agent

    ws1 = _CaptureWS()
    gw._clients["c-1"] = ws1
    await gw._handle_client_message("c-1", {"type": "join", "agent_id": "a1"})
    sid = (await ws1.next_frame())["session_id"]
    session = gw.get_session(sid)
    assert session is not None

    await gw._handle_client_message("c-1", {"type": "message", "content": "first turn"})
    await asyncio.wait_for(agent.first_turn_paused.wait(), timeout=2.0)
    deadline = asyncio.get_running_loop().time() + 2.0
    while sum(1 for f in ws1.sent if _extract_token(f) is not None) < 3:
        assert asyncio.get_running_loop().time() < deadline
        await asyncio.sleep(0.01)

    # Trim older events so ``since=0`` triggers ``resync_required=True`` on join.
    session._events = session._events[-1:]
    assert session.check_resync_required(0) is True

    gw._clients.pop("c-1", None)
    gw._release_client_session("c-1")
    assert gw.get_session(sid) is session

    snapshot_send_paused = asyncio.Event()
    release_snapshot_send = asyncio.Event()

    class _PausingSnapshotWS(_CaptureWS):
        async def send_json(self, data: Dict[str, Any]) -> None:
            if data.get("type") == "snapshot":
                snapshot_send_paused.set()
                await release_snapshot_send.wait()
            await super().send_json(data)

    ws2 = _PausingSnapshotWS()
    gw._clients["c-2"] = ws2
    join_task = asyncio.create_task(
        gw._handle_client_message(
            "c-2", {"type": "join", "agent_id": "a1", "session_id": sid, "since": 0}
        )
    )
    await asyncio.wait_for(snapshot_send_paused.wait(), timeout=2.0)

    # Let the already-running turn complete while the snapshot send is paused.
    agent.release_first_turn.set()
    deadline = asyncio.get_running_loop().time() + 2.0
    while session._is_executing:
        assert asyncio.get_running_loop().time() < deadline
        await asyncio.sleep(0.01)

    # Resume snapshot delivery; tail flush must replay tok-4 and the final answer.
    release_snapshot_send.set()
    await asyncio.wait_for(join_task, timeout=2.0)

    snapshots = [f for f in ws2.sent if f.get("type") == "snapshot"]
    assert len(snapshots) == 1
    assert all(
        m.get("content") != "answer:first turn"
        for m in snapshots[0]["state"]["messages"]
    )
    ordered_markers: List[str] = []
    for f in ws2.sent:
        if f.get("type") == "snapshot":
            ordered_markers.append("snapshot")
        elif f.get("type") == "replay":
            tok = _extract_token(f)
            if tok is not None:
                ordered_markers.append(tok)
            fin = _extract_final(f)
            if fin is not None:
                ordered_markers.append(fin)
    assert ordered_markers == ["snapshot", "tok-4", "answer:first turn"]
    assert session._client_id == "c-2"

    # Subsequent queued turn executes cleanly after rebinding.
    await gw._handle_client_message("c-2", {"type": "message", "content": "second turn"})
    deadline = asyncio.get_running_loop().time() + 2.0
    while True:
        remaining = deadline - asyncio.get_running_loop().time()
        assert remaining > 0
        frame = await ws2.next_frame(timeout=remaining)
        if _extract_final(frame) == "answer:second turn":
            break


@pytest.mark.asyncio
@pytest.mark.parametrize("handshake_type", ["hello", "join"])
async def test_reconnect_replay_paces_for_healthy_client_with_small_outbound_queue(
    handshake_type: str,
):
    """A healthy reconnecting client whose bounded outbound queue is smaller
    than the retained backlog receives every replayed event in order without
    tripping slow-consumer eviction."""
    gw = WebSocketGateway(
        config=GatewayConfig(
            session_config=SessionConfig(persist=False, resume_window=60),
            max_queued_frames=2,
        )
    )
    gw._agents["a1"] = object()

    session = gw.create_session("a1", client_id="c-1")
    sid = session.session_id
    gw._client_sessions["c-1"] = sid
    for idx in range(1, 12):
        session.add_event(
            GatewayEvent(
                type=EventType.TOKEN_STREAM,
                data={"content": f"chunk-{idx}", "session_id": sid},
                source="a1",
                target="c-1",
            )
        )

    ws2 = _CaptureWS()
    gw._clients["c-2"] = ws2
    gw._register_client_conn("c-2", ws2)
    try:
        await asyncio.wait_for(
            gw._handle_client_message(
                "c-2",
                {
                    "type": handshake_type,
                    "agent_id": "a1",
                    "session_id": sid,
                    "since": 1,
                },
            ),
            timeout=3.0,
        )

        # Wait for the bounded writer task to flush all 11 frames (ack + 10 replays).
        deadline = asyncio.get_running_loop().time() + 2.0
        while len(ws2.sent) < 11:
            assert asyncio.get_running_loop().time() < deadline
            await asyncio.sleep(0.01)

        assert "c-2" in gw._clients
        assert session._client_id == "c-2"
        expected_ack = "hello_ok" if handshake_type == "hello" else "joined"
        assert ws2.sent[0]["type"] == expected_ack
        replayed = [
            _extract_token(f) for f in ws2.sent[1:] if f.get("type") == "replay"
        ]
        assert replayed == [f"chunk-{idx}" for idx in range(2, 12)]
    finally:
        await gw._teardown_client_conn("c-2")


@pytest.mark.asyncio
async def test_reconnect_replay_still_evicts_stalled_slow_consumer():
    """Replay pacing stays bounded: a genuinely stalled client whose outbound
    queue never drains times out and is evicted instead of hanging the server."""
    gw = WebSocketGateway(
        config=GatewayConfig(
            session_config=SessionConfig(persist=False, resume_window=60),
            max_queued_frames=2,
        )
    )
    gw._replay_pace_timeout = 0.05
    gw._agents["a1"] = object()

    session = gw.create_session("a1", client_id="c-1")
    sid = session.session_id
    gw._client_sessions["c-1"] = sid
    for idx in range(1, 7):
        session.add_event(
            GatewayEvent(
                type=EventType.TOKEN_STREAM,
                data={"content": f"chunk-{idx}", "session_id": sid},
                source="a1",
                target="c-1",
            )
        )

    class _StalledWS:
        def __init__(self) -> None:
            self.gate = asyncio.Event()
            self.closed = False

        async def send_json(self, data: Dict[str, Any]) -> None:
            await self.gate.wait()

        async def close(self, code: int | None = None, reason: str | None = None) -> None:
            self.closed = True

    stalled_ws = _StalledWS()
    gw._clients["c-stalled"] = stalled_ws
    gw._register_client_conn("c-stalled", stalled_ws)
    try:
        await asyncio.wait_for(
            gw._handle_client_message(
                "c-stalled",
                {"type": "hello", "agent_id": "a1", "session_id": sid, "since": 0},
            ),
            timeout=2.0,
        )
        assert "c-stalled" not in gw._clients
        assert stalled_ws.closed is True
    finally:
        stalled_ws.gate.set()
        await gw._teardown_client_conn("c-stalled")


@pytest.mark.asyncio
async def test_heartbeat_ping_during_paced_replay_does_not_evict_healthy_client():
    """A liveness ``PING`` sent via ``_send_to_client`` while a healthy client's
    bounded queue is full during paced replay must not evict the client."""
    gw = WebSocketGateway(
        config=GatewayConfig(
            session_config=SessionConfig(persist=False, resume_window=60),
            max_queued_frames=2,
        )
    )
    gw._agents["a1"] = object()

    session = gw.create_session("a1", client_id="c-1")
    sid = session.session_id
    gw._client_sessions["c-1"] = sid
    for idx in range(1, 7):
        session.add_event(
            GatewayEvent(
                type=EventType.TOKEN_STREAM,
                data={"content": f"chunk-{idx}", "session_id": sid},
                source="a1",
                target="c-1",
            )
        )

    first_send_paused = asyncio.Event()
    release_first_send = asyncio.Event()

    class _PausingFirstSendWS(_CaptureWS):
        def __init__(self) -> None:
            super().__init__()
            self.closed = False
            self._paused_once = False

        async def send_json(self, data: Dict[str, Any]) -> None:
            if not self._paused_once:
                self._paused_once = True
                first_send_paused.set()
                await release_first_send.wait()
            await super().send_json(data)

        async def close(self, code: int | None = None, reason: str | None = None) -> None:
            self.closed = True

    ws2 = _PausingFirstSendWS()
    gw._clients["c-2"] = ws2
    gw._register_client_conn("c-2", ws2)
    try:
        replay_task = asyncio.create_task(
            gw._handle_client_message(
                "c-2",
                {"type": "hello", "agent_id": "a1", "session_id": sid, "since": 0},
            )
        )
        await asyncio.wait_for(first_send_paused.wait(), timeout=2.0)
        # Wait until offer_paced has filled the 2-frame queue and is pacing.
        conn = gw._client_conns["c-2"]
        deadline = asyncio.get_running_loop().time() + 2.0
        while not conn._replaying:
            assert asyncio.get_running_loop().time() < deadline
            await asyncio.sleep(0.01)

        # Simulate _liveness_loop sending PING while replay occupies the queue.
        await gw._send_to_client("c-2", {"type": EventType.PING.value})
        assert "c-2" in gw._clients
        assert ws2.closed is False

        release_first_send.set()
        await asyncio.wait_for(replay_task, timeout=2.0)

        deadline = asyncio.get_running_loop().time() + 2.0
        while len(ws2.sent) < 7:
            assert asyncio.get_running_loop().time() < deadline
            await asyncio.sleep(0.01)

        assert "c-2" in gw._clients
        assert ws2.closed is False
        replayed = [
            _extract_token(f) for f in ws2.sent if f.get("type") == "replay"
        ]
        assert replayed == [f"chunk-{idx}" for idx in range(1, 7)]
    finally:
        release_first_send.set()
        await gw._teardown_client_conn("c-2")


@pytest.mark.asyncio
@pytest.mark.parametrize("handshake_type", ["hello", "join"])
async def test_late_old_client_disconnect_during_paced_replay_does_not_close_resumed_session(
    handshake_type: str,
):
    """If the previous client's delayed disconnect arrives while the new
    client's active-turn handshake is suspended in replay, and the turn
    completes before replay finishes, the session stays live, replays the final
    answer to the new client, and executes subsequent messages."""
    agent = _PausingStreamingAgent()
    gw = WebSocketGateway(
        config=GatewayConfig(
            session_config=SessionConfig(persist=False, resume_window=60),
            max_queued_frames=2,
        )
    )
    gw._agents["a1"] = agent

    ws1 = _CaptureWS()
    gw._clients["c-1"] = ws1
    await gw._handle_client_message(
        "c-1", {"type": handshake_type, "agent_id": "a1"}
    )
    sid = (await ws1.next_frame())["session_id"]
    session = gw.get_session(sid)
    assert session is not None

    await gw._handle_client_message("c-1", {"type": "message", "content": "first turn"})
    await asyncio.wait_for(agent.first_turn_paused.wait(), timeout=2.0)
    deadline = asyncio.get_running_loop().time() + 2.0
    while sum(1 for f in ws1.sent if _extract_token(f) is not None) < 3:
        assert asyncio.get_running_loop().time() < deadline
        await asyncio.sleep(0.01)

    tok1_cursor = next(
        f["cursor"] for f in ws1.sent if _extract_token(f) == "tok-1"
    )

    replay_paused = asyncio.Event()
    release_replay = asyncio.Event()

    class _PausingReplayWS(_CaptureWS):
        async def send_json(self, data: Dict[str, Any]) -> None:
            if data.get("type") == "replay" and not replay_paused.is_set():
                replay_paused.set()
                await release_replay.wait()
            await super().send_json(data)

    # Note: c-1 has NOT run _release_client_session yet when c-2 starts reconnecting.
    ws2 = _PausingReplayWS()
    gw._clients["c-2"] = ws2
    handshake_task = asyncio.create_task(
        gw._handle_client_message(
            "c-2",
            {
                "type": handshake_type,
                "agent_id": "a1",
                "session_id": sid,
                "since": tok1_cursor,
            },
        )
    )
    await asyncio.wait_for(replay_paused.wait(), timeout=2.0)
    assert session._pending_client_id == "c-2"
    assert session._client_id is None

    # Delayed old-client cleanup arrives while c-2's handshake is suspended.
    gw._clients.pop("c-1", None)
    gw._release_client_session("c-1")
    assert session._close_when_idle is False
    assert session._pending_client_id == "c-2"

    # Turn 1 completes completely before c-2 resumes replay.
    agent.release_first_turn.set()
    deadline = asyncio.get_running_loop().time() + 2.0
    while session._is_executing:
        assert asyncio.get_running_loop().time() < deadline
        await asyncio.sleep(0.01)

    # Session must still be live in gw._sessions for c-2!
    assert gw.get_session(sid) is session

    release_replay.set()
    await asyncio.wait_for(handshake_task, timeout=2.0)

    assert gw.get_session(sid) is session
    assert session._client_id == "c-2"
    assert session._pending_client_id is None
    assert [
        fin for f in ws2.sent if (fin := _extract_final(f)) is not None
    ] == ["answer:first turn"]

    # Next message on c-2 runs cleanly on the live session.
    await gw._handle_client_message("c-2", {"type": "message", "content": "second turn"})
    deadline = asyncio.get_running_loop().time() + 2.0
    while True:
        remaining = deadline - asyncio.get_running_loop().time()
        assert remaining > 0
        frame = await ws2.next_frame(timeout=remaining)
        if _extract_final(frame) == "answer:second turn":
            break

    assert agent.calls == ["first turn", "second turn"]


@pytest.mark.asyncio
@pytest.mark.parametrize("handshake_type", ["hello", "join"])
async def test_tail_buffer_rollover_during_paused_replay_sends_snapshot_resync(
    handshake_type: str,
):
    """If the session's bounded event buffer rolls over while a reconnect's
    initial replay frame is paused, both ``hello`` and ``join`` detect the tail
    gap before sending the tail batch and send an authoritative ``snapshot``
    resync instead of silently jumping across missing cursors."""

    class _RolloverAgent:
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
                # Emit enough frames to roll over max_messages=3 several times.
                for idx in range(1, 7):
                    self.stream_emitter.emit(
                        StreamEvent(
                            type=StreamEventType.DELTA_TEXT,
                            content=f"extra-{idx}",
                        )
                    )
                    await asyncio.sleep(0)
            return f"answer:{content}"

    agent = _RolloverAgent()
    gw = WebSocketGateway(
        config=GatewayConfig(
            session_config=SessionConfig(
                persist=False, resume_window=60, max_messages=3
            )
        )
    )
    gw._agents["a1"] = agent

    ws1 = _CaptureWS()
    gw._clients["c-1"] = ws1
    await gw._handle_client_message(
        "c-1", {"type": handshake_type, "agent_id": "a1"}
    )
    sid = (await ws1.next_frame())["session_id"]
    session = gw.get_session(sid)
    assert session is not None

    await gw._handle_client_message("c-1", {"type": "message", "content": "first turn"})
    await asyncio.wait_for(agent.first_turn_paused.wait(), timeout=2.0)
    deadline = asyncio.get_running_loop().time() + 2.0
    while sum(1 for f in ws1.sent if _extract_token(f) is not None) < 3:
        assert asyncio.get_running_loop().time() < deadline
        await asyncio.sleep(0.01)

    tok1_cursor = next(
        f["cursor"] for f in ws1.sent if _extract_token(f) == "tok-1"
    )
    gw._clients.pop("c-1", None)
    gw._release_client_session("c-1")

    replay_paused = asyncio.Event()
    release_replay = asyncio.Event()

    class _PausingFirstReplayWS(_CaptureWS):
        async def send_json(self, data: Dict[str, Any]) -> None:
            if data.get("type") == "replay" and not replay_paused.is_set():
                replay_paused.set()
                await release_replay.wait()
            await super().send_json(data)

    ws2 = _PausingFirstReplayWS()
    gw._clients["c-2"] = ws2
    handshake_task = asyncio.create_task(
        gw._handle_client_message(
            "c-2",
            {
                "type": handshake_type,
                "agent_id": "a1",
                "session_id": sid,
                "since": tok1_cursor,
            },
        )
    )
    await asyncio.wait_for(replay_paused.wait(), timeout=2.0)

    # Let the active turn emit 6 more tokens + final and roll over the buffer.
    agent.release_first_turn.set()
    deadline = asyncio.get_running_loop().time() + 2.0
    while session._is_executing:
        assert asyncio.get_running_loop().time() < deadline
        await asyncio.sleep(0.01)

    release_replay.set()
    await asyncio.wait_for(handshake_task, timeout=2.0)

    # Verify replays before snapshot are strictly contiguous (no silent jump)
    # and that a snapshot resync frame delivered the completed turn state.
    seen_snapshot = False
    last_seq = tok1_cursor
    snapshot_frames: List[Dict[str, Any]] = []
    for frame in ws2.sent:
        ftype = frame.get("type")
        if ftype == "replay":
            ev = frame.get("event", {})
            seq = ev.get("sequence")
            if seq is None:
                seq = ev.get("data", {}).get("cursor")
            assert isinstance(seq, int)
            assert seq == last_seq + 1, f"Silent cursor jump from {last_seq} to {seq}"
            last_seq = seq
        elif ftype == "snapshot":
            seen_snapshot = True
            snapshot_frames.append(frame)
            last_seq = frame["state"]["event_cursor"]

    assert seen_snapshot is True
    assert len(snapshot_frames) == 1
    assert snapshot_frames[0]["state"]["event_cursor"] == session._event_cursor
    assert any(
        m.get("content") == "answer:first turn"
        for m in snapshot_frames[0]["state"]["messages"]
    )
    assert session._client_id == "c-2"

    # Subsequent turn works normally after snapshot resync.
    await gw._handle_client_message("c-2", {"type": "message", "content": "second turn"})
    deadline = asyncio.get_running_loop().time() + 2.0
    while True:
        remaining = deadline - asyncio.get_running_loop().time()
        assert remaining > 0
        frame = await ws2.next_frame(timeout=remaining)
        if _extract_final(frame) == "answer:second turn":
            break

    assert agent.calls == ["first turn", "second turn"]


@pytest.mark.asyncio
@pytest.mark.parametrize("handshake_type", ["hello", "join"])
async def test_same_socket_repeat_handshake_delivers_final_once_via_replay_not_live(
    handshake_type: str,
):
    """When the same socket repeats ``hello`` or ``join`` for its own executing
    session and pauses before admitting the first replay frame while the active
    turn finishes, no live ``response:final`` may arrive ahead of replay; the
    terminal output must be delivered exactly once via replay before live
    delivery resumes."""
    agent = _PausingStreamingAgent()
    gw = WebSocketGateway(
        config=GatewayConfig(
            session_config=SessionConfig(persist=False, resume_window=60)
        )
    )
    gw._agents["a1"] = agent

    replay_paused = asyncio.Event()
    release_replay = asyncio.Event()

    class _SameSocketPausingWS(_CaptureWS):
        def __init__(self) -> None:
            super().__init__()
            self.arm_replay_pause = False

        async def send_json(self, data: Dict[str, Any]) -> None:
            if (
                self.arm_replay_pause
                and data.get("type") == "replay"
                and not replay_paused.is_set()
            ):
                replay_paused.set()
                await release_replay.wait()
            await super().send_json(data)

    ws = _SameSocketPausingWS()
    gw._clients["c-1"] = ws
    await gw._handle_client_message(
        "c-1", {"type": handshake_type, "agent_id": "a1"}
    )
    sid = (await ws.next_frame())["session_id"]
    session = gw.get_session(sid)
    assert session is not None

    await gw._handle_client_message("c-1", {"type": "message", "content": "first turn"})
    await asyncio.wait_for(agent.first_turn_paused.wait(), timeout=2.0)
    deadline = asyncio.get_running_loop().time() + 2.0
    while sum(1 for f in ws.sent if _extract_token(f) is not None) < 3:
        assert asyncio.get_running_loop().time() < deadline
        await asyncio.sleep(0.01)

    tok1_cursor = next(
        f["cursor"] for f in ws.sent if _extract_token(f) == "tok-1"
    )
    ws.sent.clear()
    ws.arm_replay_pause = True

    # Repeat hello/join on the same socket c-1 while its own turn is active.
    repeat_task = asyncio.create_task(
        gw._handle_client_message(
            "c-1",
            {
                "type": handshake_type,
                "agent_id": "a1",
                "session_id": sid,
                "since": tok1_cursor,
            },
        )
    )
    await asyncio.wait_for(replay_paused.wait(), timeout=2.0)

    # Let the active turn finish while replay is still paused.
    agent.release_first_turn.set()
    deadline = asyncio.get_running_loop().time() + 2.0
    while session._is_executing:
        assert asyncio.get_running_loop().time() < deadline
        await asyncio.sleep(0.01)

    # No live response:final may have arrived while replay was paused!
    live_finals_while_paused = [
        f
        for f in ws.sent
        if f.get("type") == "response" and f.get("status") == "final"
    ]
    assert live_finals_while_paused == []

    # Release replay; terminal output must arrive exactly once via replay.
    release_replay.set()
    await asyncio.wait_for(repeat_task, timeout=2.0)

    live_finals = [
        f
        for f in ws.sent
        if f.get("type") == "response" and f.get("status") == "final"
    ]
    replayed_finals = [
        fin
        for f in ws.sent
        if f.get("type") == "replay" and (fin := _extract_final(f)) is not None
    ]
    assert live_finals == []
    assert replayed_finals == ["answer:first turn"]
    assert session._client_id == "c-1"
    assert session._pending_client_id is None

    # Live delivery resumes cleanly for the next turn.
    await gw._handle_client_message("c-1", {"type": "message", "content": "second turn"})
    deadline = asyncio.get_running_loop().time() + 2.0
    while True:
        remaining = deadline - asyncio.get_running_loop().time()
        assert remaining > 0
        frame = await ws.next_frame(timeout=remaining)
        if frame.get("type") == "response" and frame.get("status") == "final":
            assert frame.get("content") == "answer:second turn"
            break

    assert agent.calls == ["first turn", "second turn"]


@pytest.mark.asyncio
async def test_failed_replay_preserves_original_resume_deadline_without_extending():
    """If a reconnect stalls and times out during replay, the session keeps its
    original ``_resume_deadline`` instead of resetting a fresh window, and is
    evicted if that original deadline has already passed."""
    agent = _PausingStreamingAgent()
    gw = WebSocketGateway(
        config=GatewayConfig(
            session_config=SessionConfig(persist=False, resume_window=60),
            max_queued_frames=2,
        )
    )
    gw._replay_pace_timeout = 0.05
    gw._agents["a1"] = agent

    ws1 = _CaptureWS()
    gw._clients["c-1"] = ws1
    await gw._handle_client_message("c-1", {"type": "hello", "agent_id": "a1"})
    sid = (await ws1.next_frame())["session_id"]
    session = gw.get_session(sid)
    assert session is not None

    await gw._handle_client_message("c-1", {"type": "message", "content": "first turn"})
    await asyncio.wait_for(agent.first_turn_paused.wait(), timeout=2.0)
    deadline = asyncio.get_running_loop().time() + 2.0
    while sum(1 for f in ws1.sent if _extract_token(f) is not None) < 3:
        assert asyncio.get_running_loop().time() < deadline
        await asyncio.sleep(0.01)

    gw._clients.pop("c-1", None)
    gw._release_client_session("c-1")
    original_deadline = session._resume_deadline
    assert original_deadline is not None

    class _StalledWS:
        def __init__(self) -> None:
            self.gate = asyncio.Event()
            self.closed = False

        async def send_json(self, data: Dict[str, Any]) -> None:
            await self.gate.wait()

        async def close(self, code: int | None = None, reason: str | None = None) -> None:
            self.closed = True

    stalled_ws = _StalledWS()
    gw._clients["c-stalled"] = stalled_ws
    gw._register_client_conn("c-stalled", stalled_ws)
    try:
        await asyncio.wait_for(
            gw._handle_client_message(
                "c-stalled",
                {"type": "hello", "agent_id": "a1", "session_id": sid, "since": 0},
            ),
            timeout=2.0,
        )
        assert gw.get_session(sid) is session
        assert session._resume_deadline == original_deadline
        assert session._close_when_idle is True
        assert session._pending_client_id is None
    finally:
        stalled_ws.gate.set()
        await gw._teardown_client_conn("c-stalled")

    # If the original deadline passes before another stalled attempt fails, evict it.
    stalled_ws2 = _StalledWS()
    gw._clients["c-stalled-2"] = stalled_ws2
    gw._register_client_conn("c-stalled-2", stalled_ws2)
    try:
        # Start reconnect just before expiry, then expire the deadline mid-replay.
        task = asyncio.create_task(
            gw._handle_client_message(
                "c-stalled-2",
                {"type": "hello", "agent_id": "a1", "session_id": sid, "since": 0},
            )
        )
        await asyncio.sleep(0.01)
        session._resume_deadline = 0.0
        await asyncio.wait_for(task, timeout=2.0)
        assert gw.get_session(sid) is None
    finally:
        stalled_ws2.gate.set()
        await gw._teardown_client_conn("c-stalled-2")
        agent.release_first_turn.set()
        deadline = asyncio.get_running_loop().time() + 2.0
        while session._is_executing:
            assert asyncio.get_running_loop().time() < deadline
            await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_paced_replay_progress_refreshes_liveness_activity_timestamps():
    """Admitting paced replay frames refreshes both ``_client_last_seen`` and
    ``session.last_activity`` so ``_liveness_loop`` does not reap a healthy
    client that is steadily draining a large replay backlog."""
    gw = WebSocketGateway(
        config=GatewayConfig(
            session_config=SessionConfig(persist=False, resume_window=60),
            max_queued_frames=2,
        )
    )
    gw._agents["a1"] = object()

    session = gw.create_session("a1", client_id="c-1")
    sid = session.session_id
    gw._client_sessions["c-1"] = sid
    for idx in range(1, 7):
        session.add_event(
            GatewayEvent(
                type=EventType.TOKEN_STREAM,
                data={"content": f"chunk-{idx}", "session_id": sid},
                source="a1",
                target="c-1",
            )
        )

    ws2 = _CaptureWS()
    gw._clients["c-2"] = ws2
    gw._register_client_conn("c-2", ws2)
    gw._client_last_seen["c-2"] = 1.0
    session._last_activity = 1.0
    try:
        await asyncio.wait_for(
            gw._handle_client_message(
                "c-2",
                {"type": "hello", "agent_id": "a1", "session_id": sid, "since": 0},
            ),
            timeout=2.0,
        )
        assert gw._client_last_seen["c-2"] > 1.0
        assert session.last_activity > 1.0
    finally:
        await gw._teardown_client_conn("c-2")


@pytest.mark.asyncio
@pytest.mark.parametrize("handshake_type", ["hello", "join"])
async def test_overlapping_idle_reconnects_keep_newer_binding(handshake_type: str):
    """For an idle session, pausing an earlier resume while sending its first
    replay frame, completing a newer resume, and then letting the earlier
    resume finish must keep the newer client's ownership binding (matching
    ``main``) for both ``hello`` and ``join``."""
    gw = WebSocketGateway(
        config=GatewayConfig(
            session_config=SessionConfig(persist=False, resume_window=60)
        )
    )
    gw._agents["a1"] = object()

    session = gw.create_session("a1", client_id="c-orig")
    sid = session.session_id
    gw._client_sessions["c-orig"] = sid
    session._owner = "op-a"
    for idx in range(1, 4):
        session.add_event(
            GatewayEvent(
                type=EventType.TOKEN_STREAM,
                data={"content": f"chunk-{idx}", "session_id": sid},
                source="a1",
                target="c-orig",
            )
        )

    earlier_replay_paused = asyncio.Event()
    release_earlier_replay = asyncio.Event()

    class _PausingFirstReplayWS(_CaptureWS):
        async def send_json(self, data: Dict[str, Any]) -> None:
            if data.get("type") == "replay" and not earlier_replay_paused.is_set():
                earlier_replay_paused.set()
                await release_earlier_replay.wait()
            await super().send_json(data)

    ws_earlier = _PausingFirstReplayWS()
    gw._clients["c-earlier"] = ws_earlier
    gw._client_principals["c-earlier"] = "op-a"
    earlier_task = asyncio.create_task(
        gw._handle_client_message(
            "c-earlier",
            {
                "type": handshake_type,
                "agent_id": "a1",
                "session_id": sid,
                "since": 1,
            },
        )
    )
    await asyncio.wait_for(earlier_replay_paused.wait(), timeout=2.0)

    # Newer resume completes while the earlier resume is paused on replay.
    ws_newer = _CaptureWS()
    gw._clients["c-newer"] = ws_newer
    gw._client_principals["c-newer"] = "op-a"
    await gw._handle_client_message(
        "c-newer",
        {
            "type": handshake_type,
            "agent_id": "a1",
            "session_id": sid,
            "since": 1,
        },
    )
    assert session._client_id == "c-newer"

    # Let the earlier resume finish; it must NOT steal ownership back from c-newer.
    release_earlier_replay.set()
    await asyncio.wait_for(earlier_task, timeout=2.0)

    assert gw.get_session(sid) is session
    assert session._client_id == "c-newer"
    assert session._pending_client_id is None
    assert session._pending_handoff is None


@pytest.mark.asyncio
@pytest.mark.parametrize("handshake_type", ["hello", "join"])
async def test_turn_finishing_during_failed_replay_evicts_expired_persisted_session(
    tmp_path, handshake_type: str
):
    """If an executing turn finishes while a reconnect replay is stalled and the
    replay then fails after the original ``resume_window`` deadline, the expired
    session must be evicted (no fresh persisted snapshot or TTL)."""
    agent = _PausingStreamingAgent()
    gw = WebSocketGateway(
        config=GatewayConfig(
            session_config=SessionConfig(
                persist=True, persist_path=str(tmp_path), resume_window=60
            ),
            max_queued_frames=1,
        )
    )
    gw._replay_pace_timeout = 0.15
    gw._agents["a1"] = agent

    ws1 = _CaptureWS()
    gw._clients["c-1"] = ws1
    await gw._handle_client_message("c-1", {"type": "hello", "agent_id": "a1"})
    sid = (await ws1.next_frame())["session_id"]
    session = gw.get_session(sid)
    assert session is not None
    assert gw._session_store is not None and gw._session_store.session_exists(sid)

    await gw._handle_client_message("c-1", {"type": "message", "content": "first turn"})
    await asyncio.wait_for(agent.first_turn_paused.wait(), timeout=2.0)
    deadline = asyncio.get_running_loop().time() + 2.0
    while sum(1 for f in ws1.sent if _extract_token(f) is not None) < 3:
        assert asyncio.get_running_loop().time() < deadline
        await asyncio.sleep(0.01)

    gw._clients.pop("c-1", None)
    gw._release_client_session("c-1")
    assert session._resume_deadline is not None

    send_started = asyncio.Event()

    class _StalledWS:
        def __init__(self) -> None:
            self.gate = asyncio.Event()
            self.closed = False

        async def send_json(self, data: Dict[str, Any]) -> None:
            send_started.set()
            await self.gate.wait()

        async def close(self, code: int | None = None, reason: str | None = None) -> None:
            self.closed = True

    stalled_ws = _StalledWS()
    gw._clients["c-stalled"] = stalled_ws
    gw._register_client_conn("c-stalled", stalled_ws)
    try:
        task = asyncio.create_task(
            gw._handle_client_message(
                "c-stalled",
                {
                    "type": handshake_type,
                    "agent_id": "a1",
                    "session_id": sid,
                    "since": 1,
                },
            )
        )
        await asyncio.wait_for(send_started.wait(), timeout=2.0)

        # Turn finishes while replay is stalled, and original deadline expires
        # before replay times out and evicts the stalled client.
        agent.release_first_turn.set()
        deadline = asyncio.get_running_loop().time() + 2.0
        while session._is_executing:
            assert asyncio.get_running_loop().time() < deadline
            await asyncio.sleep(0.01)
        session._resume_deadline = 0.0

        await asyncio.wait_for(task, timeout=2.0)
    finally:
        stalled_ws.gate.set()
        await gw._teardown_client_conn("c-stalled")

    assert gw.get_session(sid) is None
    assert sid not in gw._session_ttls
    assert gw._session_store.session_exists(sid) is False

    # A later reconnect must start a fresh session rather than resurrecting the expired one.
    ws2 = _CaptureWS()
    gw._clients["c-2"] = ws2
    await gw._handle_client_message(
        "c-2",
        {"type": handshake_type, "agent_id": "a1", "session_id": sid, "since": 0},
    )
    ack = await ws2.next_frame()
    assert ack["resumed"] is False
    assert gw.get_session(sid) is not session
    assert ack["cursor"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("handshake_type", ["hello", "join"])
async def test_turn_starting_and_finishing_during_idle_replay_flushes_tail(
    handshake_type: str,
):
    """If a turn starts and finishes completely while an idle session's reconnect
    replay is paused (e.g., submitted from the previous socket), the reconnecting
    client must still receive the recorded tail/final response before handoff
    completes for both ``hello`` and ``join``."""

    class _FastAgent:
        async def arun(self, content: str, **_kwargs: Any) -> str:
            return f"answer:{content}"

    gw = WebSocketGateway(
        config=GatewayConfig(
            session_config=SessionConfig(persist=False, resume_window=60)
        )
    )
    gw._agents["a1"] = _FastAgent()

    ws_orig = _CaptureWS()
    gw._clients["c-orig"] = ws_orig
    gw._client_principals["c-orig"] = "op-a"
    await gw._handle_client_message("c-orig", {"type": "hello", "agent_id": "a1"})
    sid = (await ws_orig.next_frame())["session_id"]
    session = gw.get_session(sid)
    assert session is not None
    for idx in range(1, 4):
        session.add_event(
            GatewayEvent(
                type=EventType.TOKEN_STREAM,
                data={"content": f"chunk-{idx}", "session_id": sid},
                source="a1",
                target="c-orig",
            )
        )
    assert session._is_executing is False

    replay_paused = asyncio.Event()
    release_replay = asyncio.Event()

    class _PausingReplayWS(_CaptureWS):
        async def send_json(self, data: Dict[str, Any]) -> None:
            if data.get("type") == "replay" and not replay_paused.is_set():
                replay_paused.set()
                await release_replay.wait()
            await super().send_json(data)

    ws_new = _PausingReplayWS()
    gw._clients["c-new"] = ws_new
    gw._client_principals["c-new"] = "op-a"
    reconnect_task = asyncio.create_task(
        gw._handle_client_message(
            "c-new",
            {
                "type": handshake_type,
                "agent_id": "a1",
                "session_id": sid,
                "since": 1,
            },
        )
    )
    await asyncio.wait_for(replay_paused.wait(), timeout=2.0)

    # Previous socket submits a turn that starts and completes entirely while
    # c-new is paused in replay; both was_executing and _is_executing are False
    # when replay resumes.
    await gw._handle_client_message(
        "c-orig", {"type": "message", "content": "mid-replay turn"}
    )
    deadline = asyncio.get_running_loop().time() + 2.0
    while (
        session._is_executing
        or not any(
            e.data.get("type") == "response"
            and e.data.get("status") == "final"
            and e.data.get("content") == "answer:mid-replay turn"
            for e in session._events
        )
    ):
        assert asyncio.get_running_loop().time() < deadline
        await asyncio.sleep(0.01)

    assert session._is_executing is False

    release_replay.set()
    await asyncio.wait_for(reconnect_task, timeout=2.0)

    replayed_finals = [
        fin
        for f in ws_new.sent
        if f.get("type") == "replay" and (fin := _extract_final(f)) is not None
    ]
    assert replayed_finals == ["answer:mid-replay turn"]
    assert session._client_id == "c-new"
    assert session._pending_client_id is None
    assert session._pending_handoff is None
