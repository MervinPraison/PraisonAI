"""
Unit tests for gateway broadcast backpressure / slow-consumer protection.

Verifies that:
  * Each client gets a bounded outbound queue (`_ClientConn`).
  * A frame that would exceed the byte / frame ceilings is rejected so the
    caller can evict the slow consumer.
  * A slow / stalled consumer is evicted with a typed `SLOW_CONSUMER` close and
    does not stall delivery to healthy clients on the shared broadcast path.
  * The advertised gateway policy includes the buffered-bytes / queued-frames
    dimensions.
"""

import asyncio
from unittest.mock import AsyncMock

import pytest

from praisonaiagents.gateway import GatewayCloseCode, GatewayConfig
from praisonai_bot.gateway.server import (
    WebSocketGateway,
    _ClientConn,
    SLOW_CONSUMER_CLOSE_CODE,
)


class _StallingWS:
    """A websocket whose send_json blocks until released (a stalled client)."""

    def __init__(self):
        self.sent = []
        self.closed = False
        self.close_code = None
        self.close_reason = None
        self._gate = asyncio.Event()

    def release(self):
        self._gate.set()

    async def send_json(self, data):
        await self._gate.wait()
        self.sent.append(data)

    async def close(self, code=None, reason=None):
        self.closed = True
        self.close_code = code
        self.close_reason = reason


class _FastWS:
    """A websocket that accepts frames immediately (a healthy client)."""

    def __init__(self):
        self.sent = []
        self.closed = False

    async def send_json(self, data):
        self.sent.append(data)

    async def close(self, code=None, reason=None):
        self.closed = True


@pytest.mark.asyncio
async def test_offer_rejects_when_frame_ceiling_exceeded():
    ws = _StallingWS()
    conn = _ClientConn(ws, "c1", max_buffered_bytes=0, max_queued_frames=2)
    conn.start()
    try:
        # First two frames admitted (the drain task is blocked on the stall).
        assert conn.offer({"n": 1}) is True
        assert conn.offer({"n": 2}) is True
        # Third exceeds the 2-frame ceiling -> rejected (slow consumer).
        assert conn.offer({"n": 3}) is False
    finally:
        ws.release()
        await conn.close()


@pytest.mark.asyncio
async def test_offer_rejects_when_byte_ceiling_exceeded():
    ws = _StallingWS()
    conn = _ClientConn(ws, "c1", max_buffered_bytes=200, max_queued_frames=0)
    conn.start()
    try:
        # First frame (fits within the ceiling) admitted: one in-flight allowed.
        assert conn.offer({"payload": "x" * 100}) is True
        # Second would push buffered_bytes over the 200-byte ceiling.
        assert conn.offer({"payload": "y" * 100}) is False
    finally:
        ws.release()
        await conn.close()


@pytest.mark.asyncio
async def test_offer_rejects_oversized_single_frame():
    ws = _StallingWS()
    conn = _ClientConn(ws, "c1", max_buffered_bytes=40, max_queued_frames=0)
    conn.start()
    try:
        # A single frame that already exceeds the byte ceiling is rejected
        # outright so one oversized payload cannot blow the per-client bound.
        assert conn.offer({"payload": "x" * 100}) is False
    finally:
        ws.release()
        await conn.close()


@pytest.mark.asyncio
async def test_offer_unbounded_when_disabled():
    ws = _StallingWS()
    conn = _ClientConn(ws, "c1", max_buffered_bytes=0, max_queued_frames=0)
    conn.start()
    try:
        for i in range(50):
            assert conn.offer({"n": i}) is True
    finally:
        ws.release()
        await conn.close()


@pytest.mark.asyncio
async def test_healthy_client_drains_frames():
    ws = _FastWS()
    conn = _ClientConn(ws, "c1", max_buffered_bytes=1_000_000, max_queued_frames=100)
    conn.start()
    try:
        assert conn.offer({"hello": "world"}) is True
        # Give the drain task a chance to run.
        for _ in range(10):
            await asyncio.sleep(0)
            if ws.sent:
                break
        assert ws.sent == [{"hello": "world"}]
        assert conn.buffered_bytes == 0
    finally:
        await conn.close()


@pytest.mark.asyncio
async def test_broadcast_evicts_slow_consumer_without_stalling_healthy(skip_waits):
    gateway = WebSocketGateway(
        config=GatewayConfig(max_buffered_bytes=0, max_queued_frames=1)
    )
    slow_ws = _StallingWS()
    fast_ws = _FastWS()
    gateway.add_client("slow", slow_ws)
    gateway.add_client("fast", fast_ws)

    from praisonaiagents.gateway import GatewayEvent, EventType

    # Saturate the slow client's 1-frame queue so the next offer overflows.
    gateway._client_conns["slow"].offer({"prime": True})

    await gateway.broadcast(GatewayEvent(type=EventType.BROADCAST, data={"x": 1}))

    # Slow consumer evicted with a typed SLOW_CONSUMER close; healthy untouched.
    assert "slow" not in gateway._clients
    assert slow_ws.closed is True
    assert slow_ws.close_code == SLOW_CONSUMER_CLOSE_CODE
    assert slow_ws.close_reason == GatewayCloseCode.SLOW_CONSUMER.value
    assert "fast" in gateway._clients

    # Healthy client receives the broadcast frame.
    for _ in range(10):
        await asyncio.sleep(0)
        if fast_ws.sent:
            break
    assert any(f.get("data") == {"x": 1} for f in fast_ws.sent)

    slow_ws.release()
    await gateway._teardown_client_conn("fast")


class _FailingWS:
    """A websocket whose send_json always raises (broken transport)."""

    def __init__(self):
        self.closed = False

    async def send_json(self, data):
        raise RuntimeError("transport gone")

    async def close(self, code=None, reason=None):
        self.closed = True


@pytest.mark.asyncio
async def test_dead_drain_rejects_subsequent_offers():
    ws = _FailingWS()
    conn = _ClientConn(ws, "c1", max_buffered_bytes=0, max_queued_frames=0)
    conn.start()
    try:
        # First frame admitted, but the drain task fails sending it and marks
        # the connection closed.
        assert conn.offer({"n": 1}) is True
        for _ in range(10):
            await asyncio.sleep(0)
            if conn._closed:
                break
        assert conn._closed is True
        # Subsequent offers are rejected instead of buffering into a dead queue.
        assert conn.offer({"n": 2}) is False
    finally:
        await conn.close()


@pytest.mark.asyncio
async def test_eviction_clears_scope_and_session_state():
    gateway = WebSocketGateway(
        config=GatewayConfig(max_buffered_bytes=0, max_queued_frames=1)
    )
    ws = _StallingWS()
    gateway.add_client("c1", ws)
    gateway._client_scopes["c1"] = set()
    session = gateway.create_session("agent")
    gateway._client_sessions["c1"] = session.session_id

    await gateway._evict_slow_consumer("c1")

    assert "c1" not in gateway._clients
    assert "c1" not in gateway._client_conns
    assert "c1" not in gateway._client_scopes
    assert "c1" not in gateway._client_sessions
    ws.release()


@pytest.mark.asyncio
async def test_offer_sheds_droppable_frame_instead_of_rejecting():
    ws = _StallingWS()
    conn = _ClientConn(ws, "c1", max_buffered_bytes=0, max_queued_frames=1)
    conn.start()
    try:
        assert conn.offer({"n": 1}) is True
        # Over the ceiling: a droppable delta is shed, the client stays.
        assert conn.offer({"n": 2}, droppable=True) is True
        assert conn.shed_frames == 1
        assert conn._queue.qsize() == 1
        # A reliable frame still overflows -> caller evicts.
        assert conn.offer({"n": 3}) is False
    finally:
        ws.release()
        await conn.close()


@pytest.mark.asyncio
async def test_offer_rejects_droppable_frame_too_large_for_the_ceiling():
    """A delta that can never fit is rejected, not shed forever."""
    ws = _StallingWS()
    conn = _ClientConn(ws, "c1", max_buffered_bytes=10, max_queued_frames=0)
    conn.start()
    try:
        assert conn.offer({"text": "x" * 100}, droppable=True) is False
        assert conn.shed_frames == 0
    finally:
        ws.release()
        await conn.close()


def test_only_sequenced_live_deltas_are_droppable():
    from praisonaiagents.gateway import EventType
    from praisonai_bot.gateway.server import _is_droppable

    for t in (EventType.TOKEN_STREAM, EventType.REASONING_STREAM,
              EventType.TOOL_PROGRESS_STREAM):
        assert _is_droppable({"type": t.value, "seq": 1}) is True
        assert _is_droppable({"type": t, "sequence": 1}) is True
        # Without a sequence number a lost delta can't be detected.
        assert _is_droppable({"type": t.value}) is False
    for t in (EventType.MESSAGE, EventType.MESSAGE_ACK, EventType.STREAM_END,
              EventType.STREAM_ERROR, EventType.ERROR, EventType.TOOL_CALL_STREAM):
        assert _is_droppable({"type": t.value, "seq": 1}) is False
    assert _is_droppable({"type": "unknown", "seq": 1}) is False
    assert _is_droppable({}) is False


@pytest.mark.asyncio
async def test_broadcast_keeps_slow_client_for_token_deltas_but_evicts_on_reliable(skip_waits):
    from praisonaiagents.gateway import GatewayEvent, EventType

    gateway = WebSocketGateway(
        config=GatewayConfig(max_buffered_bytes=0, max_queued_frames=1)
    )
    slow_ws = _StallingWS()
    gateway.add_client("slow", slow_ws)
    gateway._client_conns["slow"].offer({"prime": True})

    # A sequenced delta is shed: the client sees the gap and resyncs.
    await gateway.broadcast(
        GatewayEvent(type=EventType.TOKEN_STREAM, data={"content": "hi"}, sequence=1)
    )
    assert "slow" in gateway._clients
    assert slow_ws.closed is False
    assert gateway._client_conns["slow"].shed_frames == 1

    await gateway.broadcast(
        GatewayEvent(type=EventType.STREAM_END, data={"content": "done"})
    )
    assert "slow" not in gateway._clients
    assert slow_ws.close_code == SLOW_CONSUMER_CLOSE_CODE
    slow_ws.release()


@pytest.mark.asyncio
async def test_session_frame_path_sheds_token_deltas(skip_waits):
    gateway = WebSocketGateway(
        config=GatewayConfig(max_buffered_bytes=0, max_queued_frames=1)
    )
    slow_ws = _StallingWS()
    gateway.add_client("slow", slow_ws)
    gateway._client_conns["slow"].offer({"prime": True})

    conn = gateway._client_conns["slow"]
    assert gateway._offer_or_coro("slow", {"type": "token_stream", "seq": 7}) is True
    assert "slow" in gateway._clients
    assert conn.shed_frames == 1
    outcome = gateway._offer_or_coro("slow", {"type": "message"})
    assert not isinstance(outcome, bool)
    await outcome
    assert "slow" not in gateway._clients
    slow_ws.release()


def test_policy_advertises_buffer_dimensions():
    config = GatewayConfig(max_buffered_bytes=2048, max_queued_frames=7)
    assert config.to_dict()["max_buffered_bytes"] == 2048
    assert config.to_dict()["max_queued_frames"] == 7


def test_config_rejects_negative_queued_frames():
    with pytest.raises(ValueError):
        GatewayConfig(max_queued_frames=-1)


def test_close_code_enum_value():
    assert GatewayCloseCode.SLOW_CONSUMER.value == "slow_consumer"


@pytest.mark.asyncio
async def test_broadcast_keeps_unsequenced_token_delta_reliable(skip_waits):
    from praisonaiagents.gateway import GatewayEvent, EventType

    gateway = WebSocketGateway(
        config=GatewayConfig(max_buffered_bytes=0, max_queued_frames=1)
    )
    slow_ws = _StallingWS()
    gateway.add_client("slow", slow_ws)
    gateway._client_conns["slow"].offer({"prime": True})

    # No sequence number, so a lost delta could not be detected: evict instead.
    await gateway.broadcast(
        GatewayEvent(type=EventType.TOKEN_STREAM, data={"content": "hi"})
    )
    assert "slow" not in gateway._clients
    assert slow_ws.close_code == SLOW_CONSUMER_CLOSE_CODE
    slow_ws.release()
