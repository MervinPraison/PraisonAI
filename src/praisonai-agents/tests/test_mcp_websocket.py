"""Tests for MCP WebSocket Transport - TDD approach.

These tests define the expected behavior of the WebSocket transport module.
WebSocket transport is an optional feature that requires the 'websockets' package.

Performance considerations:
- WebSocket is lazy-loaded only when ws:// or wss:// URLs are used
- No impact on existing stdio/SSE/HTTP transports
- Uses asyncio for non-blocking I/O
"""

import pytest
from unittest.mock import Mock


# Skip all tests if websockets is not installed
pytest.importorskip("websockets", reason="websockets package not installed")


class TestWebSocketURLDetection:
    """Test URL detection for WebSocket transport."""
    
    def test_detects_ws_url(self):
        """Test that ws:// URLs are detected as WebSocket."""
        from praisonaiagents.mcp.mcp_websocket import is_websocket_url
        
        assert is_websocket_url("ws://localhost:8080") is True
        assert is_websocket_url("ws://example.com/mcp") is True
        assert is_websocket_url("ws://127.0.0.1:3000/ws") is True
    
    def test_detects_wss_url(self):
        """Test that wss:// URLs are detected as WebSocket (secure)."""
        from praisonaiagents.mcp.mcp_websocket import is_websocket_url
        
        assert is_websocket_url("wss://localhost:8080") is True
        assert is_websocket_url("wss://example.com/mcp") is True
        assert is_websocket_url("wss://secure.server.com:443/ws") is True
    
    def test_rejects_http_urls(self):
        """Test that HTTP URLs are not detected as WebSocket."""
        from praisonaiagents.mcp.mcp_websocket import is_websocket_url
        
        assert is_websocket_url("http://localhost:8080") is False
        assert is_websocket_url("https://example.com/mcp") is False
        assert is_websocket_url("http://localhost:8080/sse") is False
    
    def test_rejects_non_url_strings(self):
        """Test that non-URL strings are not detected as WebSocket."""
        from praisonaiagents.mcp.mcp_websocket import is_websocket_url
        
        assert is_websocket_url("python") is False
        assert is_websocket_url("/path/to/script.py") is False
        assert is_websocket_url("npx @modelcontextprotocol/server") is False


class TestWebSocketMCPTool:
    """Test WebSocketMCPTool wrapper class."""
    
    def test_tool_has_required_attributes(self):
        """Test that tool wrapper has all required attributes for Agent."""
        from praisonaiagents.mcp.mcp_websocket import WebSocketMCPTool
        
        mock_session = Mock()
        tool = WebSocketMCPTool(
            name="test_tool",
            description="A test tool",
            session=mock_session,
            input_schema={"type": "object", "properties": {"query": {"type": "string"}}}
        )
        
        assert tool.name == "test_tool"
        assert tool.__name__ == "test_tool"
        assert tool.__qualname__ == "test_tool"
        assert tool.__doc__ == "A test tool"
        assert tool.description == "A test tool"
        assert hasattr(tool, '__signature__')
    
    def test_tool_generates_correct_signature(self):
        """Test that tool generates correct function signature from schema."""
        from praisonaiagents.mcp.mcp_websocket import WebSocketMCPTool
        import inspect
        
        mock_session = Mock()
        tool = WebSocketMCPTool(
            name="search",
            description="Search tool",
            session=mock_session,
            input_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "max_results": {"type": "integer"}
                },
                "required": ["query"]
            }
        )
        
        sig = tool.__signature__
        params = list(sig.parameters.keys())
        
        assert "query" in params
        assert "max_results" in params
        assert sig.parameters["query"].default == inspect.Parameter.empty
        assert sig.parameters["max_results"].default is None  # Optional
    
    def test_tool_converts_to_openai_format(self):
        """Test conversion to OpenAI tool format."""
        from praisonaiagents.mcp.mcp_websocket import WebSocketMCPTool
        
        mock_session = Mock()
        tool = WebSocketMCPTool(
            name="search",
            description="Search the web",
            session=mock_session,
            input_schema={
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"]
            }
        )
        
        openai_tool = tool.to_openai_tool()
        
        assert openai_tool["type"] == "function"
        assert openai_tool["function"]["name"] == "search"
        assert openai_tool["function"]["description"] == "Search the web"
        assert "parameters" in openai_tool["function"]
    
    def test_tool_fixes_array_schemas(self):
        """Test that array schemas without items are fixed for OpenAI compatibility."""
        from praisonaiagents.mcp.mcp_websocket import WebSocketMCPTool
        
        mock_session = Mock()
        tool = WebSocketMCPTool(
            name="process",
            description="Process items",
            session=mock_session,
            input_schema={
                "type": "object",
                "properties": {
                    "items": {"type": "array"}  # Missing 'items' attribute
                }
            }
        )
        
        openai_tool = tool.to_openai_tool()
        items_schema = openai_tool["function"]["parameters"]["properties"]["items"]
        
        assert "items" in items_schema  # Should be added
        assert items_schema["items"]["type"] == "string"  # Default


class TestWebSocketTransport:
    """Test WebSocketTransport low-level implementation."""
    
    def test_transport_handles_session_id(self):
        """Test that transport handles MCP session ID."""
        from praisonaiagents.mcp.mcp_websocket import WebSocketTransport
        
        transport = WebSocketTransport("ws://localhost:8080/mcp")
        
        assert transport.session_id is None
        
        transport.session_id = "test-session-123"
        assert transport.session_id == "test-session-123"
    
    def test_transport_initialization(self):
        """Test transport initializes with correct parameters."""
        from praisonaiagents.mcp.mcp_websocket import WebSocketTransport
        
        transport = WebSocketTransport(
            "wss://example.com/mcp",
            auth_token="secret",
            max_retries=5,
            timeout=30.0
        )
        
        assert transport.url == "wss://example.com/mcp"
        assert transport.auth_token == "secret"
        assert transport.max_retries == 5
        assert transport.timeout == 30.0
    
    @pytest.mark.asyncio
    async def test_transport_send_requires_connection(self):
        """Test that send raises error when not connected."""
        from praisonaiagents.mcp.mcp_websocket import WebSocketTransport
        
        transport = WebSocketTransport("ws://localhost:8080/mcp")
        
        with pytest.raises(RuntimeError, match="WebSocket not connected"):
            await transport.send({"test": 1})


class TestWebSocketReconnection:
    """Test WebSocket reconnection with exponential backoff."""
    
    def test_exponential_backoff_calculation(self):
        """Test exponential backoff delay calculation."""
        from praisonaiagents.mcp.mcp_websocket import calculate_backoff
        
        # First retry: base delay
        assert calculate_backoff(attempt=0, base_delay=1.0, max_delay=60.0) == 1.0
        
        # Second retry: 2x
        assert calculate_backoff(attempt=1, base_delay=1.0, max_delay=60.0) == 2.0
        
        # Third retry: 4x
        assert calculate_backoff(attempt=2, base_delay=1.0, max_delay=60.0) == 4.0
        
        # Should cap at max_delay
        assert calculate_backoff(attempt=10, base_delay=1.0, max_delay=60.0) == 60.0


class TestWebSocketMCPClient:
    """Test WebSocketMCPClient high-level interface."""
    
    def test_client_initialization(self):
        """Test client can be initialized with WebSocket URL."""
        # This test will be implemented after the basic structure is in place
        pass
    
    def test_client_lists_tools(self):
        """Test client can list available tools from server."""
        pass
    
    def test_client_calls_tool(self):
        """Test client can call a tool and get result."""
        pass
    
    def test_client_handles_timeout(self):
        """Test client handles timeout correctly."""
        pass
    
    def test_client_is_iterable(self):
        """Test client tools are iterable."""
        pass
    
    def test_client_converts_to_openai_tools(self):
        """Test client can convert all tools to OpenAI format."""
        pass


class TestMCPClassWebSocketIntegration:
    """Test MCP class integration with WebSocket transport."""
    
    def test_mcp_detects_ws_url(self):
        """Test MCP class detects ws:// URL and uses WebSocket transport."""
        # Will be implemented after WebSocketMCPClient is ready
        pass
    
    def test_mcp_detects_wss_url(self):
        """Test MCP class detects wss:// URL and uses WebSocket transport."""
        pass
    
    def test_mcp_websocket_tools_work_with_agent(self):
        """Test WebSocket tools work correctly with Agent class."""
        pass


class TestWebSocketKeepalive:
    """Test WebSocket keepalive/ping-pong handling."""
    
    def test_ping_interval_configurable(self):
        """Test that ping interval is configurable."""
        import asyncio
        # Create event loop for asyncio.Queue() used in __init__
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
        
        from praisonaiagents.mcp.mcp_websocket import WebSocketTransport
        
        transport = WebSocketTransport(
            "ws://localhost:8080/mcp",
            ping_interval=60.0,
            ping_timeout=20.0
        )
        
        assert transport.ping_interval == 60.0
        assert transport.ping_timeout == 20.0


class TestWebSocketPerformance:
    """Test WebSocket transport performance characteristics."""
    
    def test_lazy_import_websocket_module(self):
        """Test that mcp_websocket module can be imported."""
        # Just verify the module imports without errors
        from praisonaiagents.mcp.mcp_websocket import (
            is_websocket_url,
            calculate_backoff,
            WebSocketTransport,
            WebSocketMCPTool
        )
        
        # Verify functions exist
        assert callable(is_websocket_url)
        assert callable(calculate_backoff)


@pytest.fixture
def ws_server():
    """A real local MCP-over-WebSocket server; yields (url, handshake headers)."""
    import json
    import threading
    from websockets.sync.server import serve

    seen = []

    def handler(ws):
        for raw in ws:
            msg = json.loads(raw)
            if "id" not in msg:
                continue
            if msg["method"] == "initialize":
                result = {
                    "protocolVersion": msg["params"]["protocolVersion"],
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "test", "version": "1"},
                }
            elif msg["method"] == "tools/list":
                result = {"tools": [{"name": "echo", "inputSchema": {
                    "type": "object", "properties": {"text": {"type": "string"}}}}]}
            else:
                text = msg["params"]["arguments"]["text"]
                if text == "bye":
                    ws.close()  # normal closure with the call still pending
                    return
                result = {"content": [{"type": "text", "text": f"echo: {text}"}]}
            ws.send('{"jsonrpc": "2.0"}')  # invalid frames; the client must skip them
            ws.send('null')
            ws.send('{"error": "bad"}')
            ws.send(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": result}))

    # recorded before the handshake response, so the client cannot outrun it
    def record(conn, request):
        seen.append(request.headers)

    with serve(handler, "127.0.0.1", 0, subprotocols=["mcp"], process_request=record) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        yield f"ws://127.0.0.1:{server.socket.getsockname()[1]}", seen
        server.shutdown()
        thread.join(timeout=5)


class TestWebSocketLiveConnection:
    """Round trips against a local server, using the installed websockets."""

    async def test_transport_sends_session_header(self, ws_server):
        from praisonaiagents.mcp.mcp_websocket import WebSocketTransport

        url, seen = ws_server
        transport = WebSocketTransport(url, session_id="abc", max_retries=0)
        await transport.connect()
        await transport.close()

        assert seen[0]["Mcp-Session-Id"] == "abc"

    def test_mcp_lists_and_calls_tools(self, ws_server, caplog):
        pytest.importorskip("mcp")
        from praisonaiagents import MCP
        from praisonaiagents.mcp.mcp_websocket import logger

        url, _ = ws_server
        mcp = MCP(url, timeout=10)
        # set after construction, which resets the logger level
        caplog.set_level("DEBUG", logger=logger.name)
        try:
            tools = list(mcp)
            assert [t.__name__ for t in tools] == ["echo"]
            assert "echo: hi" in str(tools[0](text="hi"))
        finally:
            mcp.shutdown()
        assert "session context exit failed" not in caplog.text

    def test_server_close_fails_calls_without_waiting_for_timeout(self, ws_server):
        pytest.importorskip("mcp")
        import time
        from praisonaiagents import MCP

        url, _ = ws_server
        mcp = MCP(url, timeout=20)
        try:
            tool = list(mcp)[0]
            start = time.monotonic()
            pending = str(tool(text="bye"))
            later = tool(text="hi")
            assert time.monotonic() - start < 10
            assert "rror" in pending
            assert later == "echo: hi"  # the same tool, on a new connection
        finally:
            mcp.shutdown()

    def test_dropped_mcp_is_collected_and_disconnects(self, ws_server):
        pytest.importorskip("mcp")
        import gc
        import time
        import weakref

        from praisonaiagents import MCP

        url, _ = ws_server
        mcp = MCP(url, timeout=10)
        transport = mcp.websocket_client.transport
        ref = weakref.ref(mcp)
        del mcp

        # the finalizer closes on the client's loop, so give it a moment
        deadline = time.monotonic() + 5
        while (ref() is not None or transport._ws is not None) and time.monotonic() < deadline:
            gc.collect()
            time.sleep(0.05)

        assert ref() is None
        assert transport._ws is None

    async def test_failed_write_ends_the_read_stream(self):
        pytest.importorskip("mcp")
        import asyncio
        import anyio
        from mcp.shared.message import SessionMessage
        from mcp.types import JSONRPCMessage
        from praisonaiagents.mcp.mcp_websocket import WebSocketMCPClient

        class BrokenTransport:
            _closed = False

            async def receive(self):
                await asyncio.Event().wait()

            async def send(self, message):
                raise OSError("broken pipe")

        client = object.__new__(WebSocketMCPClient)
        client.transport = BrokenTransport()
        read_stream, write_stream = client._create_streams()
        ping = JSONRPCMessage.model_validate({"jsonrpc": "2.0", "id": 1, "method": "ping"})
        try:
            await write_stream.send(SessionMessage(ping))
            with anyio.fail_after(2):
                with pytest.raises(anyio.EndOfStream):
                    await read_stream.receive()
        finally:
            client._cancel_pumps()

    async def test_cancelled_enter_stops_the_owner_task(self):
        import asyncio
        import contextlib
        from praisonaiagents.mcp.mcp_websocket import _OwnedContext

        @contextlib.asynccontextmanager
        async def never_enters():
            await asyncio.Event().wait()
            yield

        context = _OwnedContext(never_enters())
        entering = asyncio.create_task(context.__aenter__())
        await asyncio.sleep(0.01)
        entering.cancel()
        with pytest.raises(asyncio.CancelledError):
            await entering

        assert context._task.done()

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
