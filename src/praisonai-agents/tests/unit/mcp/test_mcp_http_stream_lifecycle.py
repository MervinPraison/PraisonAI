"""The HTTP transport and protocol session must exit on their owning task."""

import asyncio
import gc
from concurrent.futures import Future
from contextlib import asynccontextmanager
from threading import Event, Thread, get_ident
from types import SimpleNamespace
from unittest.mock import patch
from weakref import ref

import pytest


@pytest.fixture
def http_lifecycle(monkeypatch):
    pytest.importorskip("mcp")
    import anyio

    from praisonaiagents.mcp import mcp_http_stream as transport

    owner = asyncio.new_event_loop()
    idle = asyncio.new_event_loop()
    owner_ready = Event()
    startup_stalled = Event()
    stream_closed = Event()
    exited = []
    stall_at = None
    exit_gate = None
    exit_started = Future()
    caller = get_ident()
    owner.call_soon(owner_ready.set)
    thread = Thread(target=owner.run_forever, daemon=True)
    thread.start()
    assert owner_ready.wait(3)

    @asynccontextmanager
    async def fake_stream(**kwargs):
        with anyio.CancelScope():
            yield None, None, None
            if exit_gate is not None:
                exit_started.set_result(None)
                await asyncio.wrap_future(exit_gate)
        exited.append("stream")
        stream_closed.set()

    @asynccontextmanager
    async def fake_session(*args):
        async def initialize():
            if stall_at == "initialize":
                startup_stalled.set()
                await asyncio.Event().wait()
            if stall_at == "session_exit":
                raise RuntimeError("handshake failed")

        async def list_tools():
            return SimpleNamespace(tools=[SimpleNamespace(name="now", description="Tell the time.", inputSchema={})])

        with anyio.CancelScope():
            yield SimpleNamespace(initialize=initialize, list_tools=list_tools)
            exited.append("session")
            if stall_at == "session_exit":
                startup_stalled.set()
                await asyncio.Event().wait()

    monkeypatch.setattr(transport, "get_event_loop", lambda: owner if get_ident() == caller else idle)
    monkeypatch.setattr(transport, "streamablehttp_client", fake_stream)
    monkeypatch.setattr(transport, "ClientSession", fake_session)

    def connect(*, stall_startup_at=None, pause_exit=None):
        nonlocal stall_at, exit_gate
        stall_at = stall_startup_at
        exit_gate = pause_exit
        return transport.HTTPStreamMCPClient("https://unused.invalid/mcp", options={"oauth": False})

    try:
        yield connect, stream_closed, exited, startup_stalled, exit_started
    finally:
        owner.call_soon_threadsafe(owner.stop)
        thread.join(3)
        owner.close()
        idle.close()


@pytest.mark.parametrize("close_mode", ["thread", "async", "client_finalizer", "mcp_finalizer"])
def test_stream_cleanup_exits_both_scopes(http_lifecycle, close_mode):
    connect, stream_closed, exited, _, _ = http_lifecycle
    client = connect()
    if close_mode == "thread":
        worker = Thread(target=client.close, daemon=True)
        worker.start()
        worker.join(3)
        assert not worker.is_alive()
        assert stream_closed.is_set()
    elif close_mode == "async":
        asyncio.run(client.aclose())
        assert stream_closed.is_set()
    elif close_mode == "client_finalizer":
        weak_client = ref(client)
        del client
        assert weak_client() is None
        assert stream_closed.wait(3)
    else:
        from praisonaiagents.mcp.mcp import MCP

        mcp = MCP.__new__(MCP)
        mcp.http_stream_client = client
        with patch.object(client, "close", wraps=client.close) as close:
            mcp.__del__()
            close.assert_not_called()
        assert stream_closed.wait(3)

    assert exited == ["session", "stream"]


def test_the_stream_closes_only_when_nothing_holds_the_tools(http_lifecycle):
    from praisonaiagents import MCP

    _connect, stream_closed, exited, _, _ = http_lifecycle
    tools = [*MCP("https://unused.invalid/mcp", oauth=False)]
    gc.collect()
    assert not stream_closed.wait(0.3)
    del tools
    gc.collect()
    assert stream_closed.wait(3)
    assert exited == ["session", "stream"]


def test_cancelled_close_waiter_leaves_shared_cleanup_running(http_lifecycle):
    connect, stream_closed, exited, _, exit_started = http_lifecycle
    allow_exit = Future()
    client = connect(pause_exit=allow_exit)

    async def close_with_two_waiters():
        first = asyncio.create_task(client.aclose())
        try:
            await asyncio.wait_for(asyncio.wrap_future(exit_started), 3)
            second = asyncio.create_task(client.aclose())
            await asyncio.sleep(0)
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            assert not second.done()
        finally:
            allow_exit.set_result(None)
        await asyncio.wait_for(second, 3)

    asyncio.run(close_with_two_waiters())
    assert stream_closed.is_set()
    assert exited == ["session", "stream"]


@pytest.mark.parametrize("stall_at", ["initialize", "session_exit"])
def test_startup_timeout_exits_entered_contexts(http_lifecycle, monkeypatch, stall_at):
    from concurrent.futures import TimeoutError as StartupTimeoutError

    from praisonaiagents.mcp import mcp_http_stream as transport

    connect, stream_closed, exited, startup_stalled, _ = http_lifecycle
    wait_for_startup = transport.wait_for_mcp_startup

    def timeout_after_stall(future, timeout):
        assert startup_stalled.wait(3)
        return wait_for_startup(future, 0)

    monkeypatch.setattr(transport, "wait_for_mcp_startup", timeout_after_stall)
    with pytest.raises(StartupTimeoutError):
        connect(stall_startup_at=stall_at)

    assert stream_closed.wait(3)
    assert exited == ["session", "stream"]
