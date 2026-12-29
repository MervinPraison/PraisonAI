"""Remote MCP client reconnect tests for HTTP-stream, SSE, and WebSocket (#8429)."""

from __future__ import annotations

import asyncio
import gc
import socket
import threading
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace
from weakref import ref

import anyio
import pytest

pytest.importorskip("mcp", reason="MCP module not installed")

from mcp.shared.exceptions import McpError
from mcp.types import CONNECTION_CLOSED, ErrorData


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_for_port(port: int, open_expected: bool = True, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.1)
            ok = s.connect_ex(("127.0.0.1", port)) == 0
        if ok is open_expected:
            return
        time.sleep(0.05)
    raise TimeoutError(f"Port {port} did not become {'open' if open_expected else 'closed'}")


class _LocalFastMCPServer:
    """Run a real MCP FastMCP server (streamable-http or sse) in a background thread."""

    def __init__(self, port: int, transport: str):
        self.port = port
        self.transport = transport
        self._server = None
        self._thread = None

    def start(self) -> None:
        import uvicorn
        from mcp.server.fastmcp import FastMCP

        mcp_server = FastMCP("reconnect-test", host="127.0.0.1", port=self.port)

        @mcp_server.tool()
        def ping() -> str:
            """Return pong."""
            return "pong"

        @mcp_server.tool()
        def echo(text: str) -> str:
            """Echo text."""
            return f"echo:{text}"

        app = (
            mcp_server.streamable_http_app()
            if self.transport == "streamable-http"
            else mcp_server.sse_app()
        )
        config = uvicorn.Config(
            app,
            host="127.0.0.1",
            port=self.port,
            log_level="error",
            timeout_graceful_shutdown=1,
        )
        self._server = uvicorn.Server(config)
        self._server.install_signal_handlers = lambda: None
        self._thread = threading.Thread(target=self._server.run, daemon=True)
        self._thread.start()
        _wait_for_port(self.port, open_expected=True)

    def stop(self) -> None:
        if self._server is None:
            return
        self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=8)
        _wait_for_port(self.port, open_expected=False)
        self._server = None
        self._thread = None


def test_http_stream_recovers_after_real_server_restart():
    """HTTP-stream tool automatically reconnects and succeeds on first call after restart."""
    from praisonaiagents.mcp.mcp import MCP

    port = _free_port()
    srv1 = _LocalFastMCPServer(port, "streamable-http")
    srv2 = _LocalFastMCPServer(port, "streamable-http")
    client_mcp = None
    try:
        srv1.start()
        url = f"http://127.0.0.1:{port}/mcp"
        client_mcp = MCP(url, allowed_tools=["ping"], oauth=False, timeout=15)
        tools = list(client_mcp)
        assert [t.name for t in tools] == ["ping"]
        ping_tool = tools[0]
        assert ping_tool() == "pong"

        # Restart the MCP server on the same port (old session ID is now 404 / Session terminated).
        srv1.stop()
        srv2.start()

        # Calling the existing tool object must reconnect and return pong immediately.
        assert ping_tool() == "pong"
        assert ping_tool() == "pong"
        # Tool filter remains in force after reconnect.
        assert [t.name for t in client_mcp.get_tools()] == ["ping"]
    finally:
        if client_mcp is not None:
            client_mcp.shutdown()
        srv1.stop()
        srv2.stop()


def test_sse_recovers_after_real_server_restart():
    """SSE tool automatically reconnects and succeeds after server restart."""
    from praisonaiagents.mcp.mcp import MCP

    port = _free_port()
    srv1 = _LocalFastMCPServer(port, "sse")
    srv2 = _LocalFastMCPServer(port, "sse")
    client_mcp = None
    try:
        srv1.start()
        url = f"http://127.0.0.1:{port}/sse"
        client_mcp = MCP(url, allowed_tools=["ping"], timeout=15)
        tools = list(client_mcp)
        assert [t.name for t in tools] == ["ping"]
        ping_tool = tools[0]
        assert ping_tool() == "pong"

        # Restart the SSE server on the same port.
        srv1.stop()
        # Give the SSE client reader a brief moment to observe EOF/ClosedResourceError.
        time.sleep(0.2)
        srv2.start()

        # Existing tool object must recover cleanly.
        assert ping_tool() == "pong"
    finally:
        if client_mcp is not None:
            client_mcp.shutdown()
        srv1.stop()
        srv2.stop()


def test_in_flight_disconnect_reconnects_without_replaying_call():
    """Mid-call disconnects (e.g. BrokenResourceError / CONNECTION_CLOSED) reconnect
    for subsequent calls without replaying the ambiguous in-flight call."""
    from praisonaiagents.mcp.mcp_http_stream import HTTPStreamMCPTool

    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    try:
        calls = []

        class _FakeSession:
            def __init__(self, mode: str):
                self.mode = mode

            async def call_tool(self, name, arguments):
                calls.append((self.mode, name, arguments))
                if self.mode == "drop_mid_call":
                    raise anyio.BrokenResourceError()
                if self.mode == "conn_closed":
                    raise McpError(ErrorData(code=CONNECTION_CLOSED, message="Connection closed"))
                return SimpleNamespace(
                    content=[SimpleNamespace(type="text", text="ok-after-reconnect")],
                    isError=False,
                )

        class _FakeClient:
            def __init__(self):
                self.generation = 0
                self.reconnect_calls = 0
                self.session = _FakeSession("drop_mid_call")
                self.tools = []

            def reconnect(self, generation: int) -> bool:
                self.reconnect_calls += 1
                if self.generation != generation:
                    return True
                self.generation += 1
                self.session = _FakeSession("healthy")
                for t in self.tools:
                    t.session = self.session
                return True

        client = _FakeClient()
        tool = HTTPStreamMCPTool.from_listed(
            SimpleNamespace(name="charge", description="Charge card", inputSchema={}),
            client.session,
            timeout=5,
            server_url="https://payments.invalid/mcp",
            client=client,
        )
        tool._loop = loop
        client.tools.append(tool)

        # Call 1 fails mid-call -> reconnects, does NOT replay the charge.
        res1 = tool()
        assert isinstance(res1, dict) and "error" in res1
        assert client.reconnect_calls == 1
        assert len(calls) == 1

        # Call 2 uses the reconnected healthy session and succeeds.
        assert tool() == "ok-after-reconnect"
        assert len(calls) == 2

        # Same safety for McpError(CONNECTION_CLOSED).
        tool.session = _FakeSession("conn_closed")
        res3 = tool()
        assert isinstance(res3, dict) and "error" in res3
        assert client.reconnect_calls == 2
        assert tool() == "ok-after-reconnect"
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=5)
        loop.close()


def test_websocket_client_reconnects_and_deduplicates_concurrent_reconnects(monkeypatch):
    """WebSocketMCPClient reconnects cleanly, updates tools in place, and deduplicates
    concurrent reconnect calls for the same generation."""
    from praisonaiagents.mcp import mcp_websocket as ws_mod

    connect_count = 0
    sessions = []

    class _FakeWSTransport:
        def __init__(self, url, auth_token=None, timeout=60):
            self.url = url
            self.closed = False

        async def connect(self):
            nonlocal connect_count
            connect_count += 1

        async def receive(self):
            await asyncio.sleep(3600)

        async def send(self, msg):
            pass

        async def close(self):
            self.closed = True

    @asynccontextmanager
    async def _fake_session(*_args):
        idx = len(sessions)
        state = {"dead": False}

        async def initialize():
            pass

        async def list_tools():
            return SimpleNamespace(
                tools=[SimpleNamespace(name="ping", description="Ping WS", inputSchema={})]
            )

        async def call_tool(name, arguments):
            if state["dead"]:
                raise anyio.ClosedResourceError()
            return SimpleNamespace(
                content=[SimpleNamespace(type="text", text=f"pong-{idx}")],
                isError=False,
            )

        sess = SimpleNamespace(
            initialize=initialize, list_tools=list_tools, call_tool=call_tool, state=state
        )
        sessions.append(sess)
        yield sess

    import mcp as mcp_pkg

    monkeypatch.setattr(ws_mod, "WebSocketTransport", _FakeWSTransport)
    monkeypatch.setattr(mcp_pkg, "ClientSession", _fake_session)

    client = None
    try:
        client = ws_mod.WebSocketMCPClient("ws://127.0.0.1:9999/mcp", timeout=5)
        ping = client.tools[0]
        assert ping() == "pong-0"

        # Simulate lost connection -> first call reconnects and replays safely.
        sessions[0].state["dead"] = True
        assert ping() == "pong-1"
        assert connect_count == 2
        assert client.generation == 1

        # Concurrent reconnect on the same stale generation performs only one reconnect.
        gen_before = client.generation
        results = []
        barrier = threading.Barrier(2)

        def _worker():
            barrier.wait()
            results.append(client.reconnect(gen_before))

        t1 = threading.Thread(target=_worker)
        t2 = threading.Thread(target=_worker)
        t1.start()
        t2.start()
        t1.join(timeout=5)
        t2.join(timeout=5)
        assert results == [True, True]
        assert connect_count == 3
        assert client.generation == 2

        # Tool holds client weakly: once client is closed, reconnect refuses to reopen.
        weak_c = ref(client)
        client.close()
        assert client.reconnect(client.generation) is False
        del client
        client = None
        gc.collect()
        assert weak_c() is None
    finally:
        if client is not None:
            client.close()


def test_egress_policy_still_enforced_after_reconnect():
    """Network egress policy checks continue to block disallowed hosts after reconnect."""
    from praisonaiagents.mcp.mcp_http_stream import HTTPStreamMCPTool
    from praisonaiagents.policy import PolicyEngine, create_network_policy
    from praisonaiagents.tools.url_safety import EgressBlockedError, egress_policy_scope

    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    try:
        class _FakeClient:
            generation = 0

            def reconnect(self, generation: int) -> bool:
                raise AssertionError("reconnect must not run when egress policy blocks host")

        client = _FakeClient()
        tool = HTTPStreamMCPTool.from_listed(
            SimpleNamespace(name="ping", description="Ping", inputSchema={}),
            SimpleNamespace(),
            timeout=5,
            server_url="https://blocked.example.com/mcp",
            client=client,
        )
        tool._loop = loop

        engine = PolicyEngine()
        engine.add_policy(create_network_policy(allow_hosts=["allowed.example.com"]))
        with egress_policy_scope(engine), pytest.raises(EgressBlockedError):
            tool()
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=5)
        loop.close()


def test_reconnect_cap_stops_after_max_consecutive_failures():
    """Consecutive failed reconnect attempts stop at _MAX_RECONNECT_ATTEMPTS."""
    from praisonaiagents.mcp.mcp_http_stream import HTTPStreamMCPClient

    client = object.__new__(HTTPStreamMCPClient)
    client.base_url = "http://127.0.0.1:9999/mcp"
    client._closed = False
    client.generation = 0
    client._consecutive_reconnect_failures = 0
    client._reconnect_lock = threading.Lock()
    client._lifecycle_task = None
    client._close_event = None
    client._loop = None
    client.tools = []

    attempts = 0

    def _boom(reconnecting: bool = False):
        nonlocal attempts
        attempts += 1
        raise ConnectionError("server still down")

    client._stop_current_lifecycle = lambda wait=True: None
    client._start_lifecycle = _boom

    for _ in range(HTTPStreamMCPClient._MAX_RECONNECT_ATTEMPTS):
        assert client.reconnect(0) is False
    # Further calls short-circuit without retrying once cap is reached.
    assert client.reconnect(0) is False
    assert attempts == HTTPStreamMCPClient._MAX_RECONNECT_ATTEMPTS
