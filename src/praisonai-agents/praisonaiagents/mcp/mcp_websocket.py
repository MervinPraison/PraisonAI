"""
WebSocket Transport for MCP (Model Context Protocol).

This module provides WebSocket-based transport for connecting to MCP servers.
WebSocket transport offers:
- Long-lived bidirectional communication
- Better cloud provider support (hibernatable connections)
- Lower protocol overhead compared to HTTP
- Session persistence across network interruptions

This is an optional transport - the 'websockets' package is only imported
when ws:// or wss:// URLs are used, ensuring no performance impact on
existing stdio/SSE/HTTP transports.

Based on SEP-1288: WebSocket Transport for MCP (in review).
Protocol Revision: 2025-11-25
"""

import asyncio
from contextlib import AsyncExitStack
import json
from praisonaiagents._logging import get_logger
import threading
import re
from typing import Any, Dict, Optional, List

logger = get_logger("mcp-websocket")

# Import shared utilities for thread-safe event loop and schema fixing
from ..trace.redact import redact_string
from .mcp_schema_utils import RemoteMCPTool, ThreadLocalEventLoop
from ._remote_client import ReconnectingClient
from .mcp_utils import list_all_tools, wait_for_mcp_startup

def is_websocket_url(url: str) -> bool:
    """
    Check if a URL is a WebSocket URL.
    
    Args:
        url: The URL string to check
        
    Returns:
        True if the URL starts with ws:// or wss://, False otherwise
    """
    if not isinstance(url, str):
        return False
    return bool(re.match(r'^wss?://', url, re.IGNORECASE))

def calculate_backoff(attempt: int, base_delay: float = 1.0, max_delay: float = 60.0) -> float:
    """
    Calculate exponential backoff delay for reconnection.
    
    Args:
        attempt: The retry attempt number (0-indexed)
        base_delay: Base delay in seconds
        max_delay: Maximum delay cap in seconds
        
    Returns:
        Delay in seconds for this attempt
    """
    delay = base_delay * (2 ** attempt)
    return min(delay, max_delay)

# Thread-local event loop for WebSocket operations (thread-safe)
_event_loop_manager = ThreadLocalEventLoop()

def get_event_loop():
    """Get or create a thread-local event loop for WebSocket operations."""
    return _event_loop_manager.get_loop()

class WebSocketTransport:
    """
    Low-level WebSocket transport for MCP communication.
    
    This class handles the WebSocket connection and JSON-RPC message framing.
    It supports:
    - Secure (wss://) and insecure (ws://) connections
    - Session ID management
    - Authentication via subprotocol or headers
    - Automatic reconnection with exponential backoff
    """
    
    def __init__(
        self,
        url: str,
        session_id: Optional[str] = None,
        auth_token: Optional[str] = None,
        max_retries: int = 3,
        retry_delay: float = 1.0,
        timeout: float = 30.0,
        ping_interval: float = 30.0,
        ping_timeout: float = 10.0
    ):
        """
        Initialize WebSocket transport.
        
        Args:
            url: WebSocket URL (ws:// or wss://)
            session_id: Optional MCP session ID
            auth_token: Optional authentication token
            max_retries: Maximum reconnection attempts
            retry_delay: Base delay between retries (exponential backoff)
            timeout: Connection timeout in seconds
            ping_interval: Interval between ping messages (keepalive)
            ping_timeout: Timeout for ping response
        """
        self.url = url
        self.session_id = session_id
        self.auth_token = auth_token
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.timeout = timeout
        self.ping_interval = ping_interval
        self.ping_timeout = ping_timeout
        
        self._ws = None
        self._closed = False
        self._message_queue: asyncio.Queue = asyncio.Queue()
        self._receive_task = None
    
    async def __aenter__(self):
        """Async context manager entry - establish connection."""
        await self.connect()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit - close connection."""
        await self.close()
    
    async def connect(self):
        """Establish WebSocket connection."""
        try:
            # Lazy import websockets
            import websockets
        except ImportError:
            raise ImportError(
                "websockets package is required for WebSocket transport. "
                "Install it with: pip install websockets"
            )
        
        # Build connection options
        extra_headers = {}
        subprotocols = []
        
        # Add session ID if present
        if self.session_id:
            extra_headers['Mcp-Session-Id'] = self.session_id
        
        # Add auth token via subprotocol (SEP-1288 recommendation)
        if self.auth_token:
            # Smuggle auth token in subprotocol list
            # Format: "mcp-auth-<base64-encoded-token>"
            import base64
            encoded_token = base64.b64encode(self.auth_token.encode()).decode()
            subprotocols.append(f"mcp-auth-{encoded_token}")
        
        # Always include MCP subprotocol
        subprotocols.append("mcp")
        
        # websockets>=14 renamed extra_headers to additional_headers
        major = int(websockets.__version__.split(".")[0])
        headers_kwarg = "additional_headers" if major >= 14 else "extra_headers"

        # Connect with retry logic
        last_error = None
        for attempt in range(self.max_retries + 1):
            try:
                self._ws = await asyncio.wait_for(
                    websockets.connect(
                        self.url,
                        **{headers_kwarg: extra_headers or None},
                        subprotocols=subprotocols if subprotocols else None,
                        ping_interval=self.ping_interval,
                        ping_timeout=self.ping_timeout,
                        close_timeout=10
                    ),
                    timeout=self.timeout
                )
                logger.debug(f"WebSocket connected to {redact_string(self.url)}")
                
                # Start background receive task
                self._receive_task = asyncio.create_task(self._receive_loop())
                return
                
            except Exception as e:
                last_error = e
                if attempt < self.max_retries:
                    delay = calculate_backoff(attempt, self.retry_delay)
                    logger.warning(f"WebSocket connection failed, retrying in {delay}s: {e}")
                    await asyncio.sleep(delay)
                else:
                    raise ConnectionError(f"Failed to connect after {self.max_retries + 1} attempts: {last_error}")
    
    async def _receive_loop(self):
        """Background task to receive messages and queue them."""
        try:
            async for message in self._ws:
                try:
                    data = json.loads(message)
                    # {"error": ...} alone is how receive() is told the socket died
                    if not isinstance(data, dict) or data.keys() == {"error"}:
                        logger.warning("Skipping invalid JSON-RPC message")
                        continue
                    await self._message_queue.put(data)
                except json.JSONDecodeError as e:
                    logger.error(f"Failed to parse WebSocket message: {e}")
            # A normal close ends the loop without raising
            if not self._closed:
                await self._message_queue.put({"error": "WebSocket connection closed"})
        except Exception as e:
            if not self._closed:
                logger.error(f"WebSocket receive error: {e}")
                await self._message_queue.put({"error": str(e)})
    
    async def send(self, message: Dict[str, Any]):
        """
        Send a JSON-RPC message over WebSocket.
        
        Args:
            message: JSON-RPC message dictionary
        """
        if self._ws is None:
            raise RuntimeError("WebSocket not connected")
        
        data = json.dumps(message)
        await self._ws.send(data)
        logger.debug(f"Sent: {message.get('method', message.get('id', 'response'))}")
    
    async def receive(self) -> Dict[str, Any]:
        """
        Receive a JSON-RPC message from WebSocket.
        
        Returns:
            Parsed JSON-RPC message dictionary
        """
        message = await self._message_queue.get()
        if "error" in message and len(message) == 1:
            raise ConnectionError(message["error"])
        return message
    
    async def close(self):
        """Close WebSocket connection."""
        self._closed = True
        
        if self._receive_task:
            self._receive_task.cancel()
            try:
                await self._receive_task
            except asyncio.CancelledError:
                pass
        
        if self._ws:
            await self._ws.close()
            self._ws = None
        
        logger.debug("WebSocket connection closed")

class _OwnedContext:
    """Enter and exit a context in one task; anyio refuses an exit from another."""

    def __init__(self, context):
        self._context = context

    async def __aenter__(self):
        entered = asyncio.get_running_loop().create_future()
        self._exit = asyncio.Event()
        async def hold():
            async with self._context as value:
                entered.set_result(value)
                await self._exit.wait()
        self._task = asyncio.create_task(hold())
        try:
            await asyncio.wait([entered, self._task], return_when=asyncio.FIRST_COMPLETED)
        except asyncio.CancelledError:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            raise
        if not entered.done():
            self._task.result()  # raises what stopped the enter
        return entered.result()

    async def __aexit__(self, *exc_info):
        self._exit.set()
        await self._task

class WebSocketMCPTool(RemoteMCPTool):
    """
    A wrapper for an MCP tool that can be used with praisonaiagents.
    
    This class wraps a tool from a WebSocket MCP server and makes it
    compatible with the Agent class tool interface.
    """

    _logger = logger

    def _fallback_loop(self):
        return get_event_loop()

class WebSocketMCPClient(ReconnectingClient):
    """
    High-level client for connecting to MCP servers over WebSocket.
    
    This client handles:
    - Connection establishment and lifecycle
    - Tool discovery and wrapping
    - Session management
    - Automatic reconnection
    
    Example:
        ```python
        from praisonaiagents.mcp.mcp_websocket import WebSocketMCPClient
        
        client = WebSocketMCPClient("ws://localhost:8080/mcp")
        for tool in client.tools:
            print(tool.name)
        ```
    """
    
    _LABEL = "WebSocket"

    def __init__(
        self,
        server_url: str,
        debug: bool = False,
        timeout: int = 60,
        auth_token: Optional[str] = None,
        options: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize WebSocket MCP client.
        
        Args:
            server_url: WebSocket URL (ws:// or wss://)
            debug: Enable debug logging
            timeout: Timeout for operations in seconds
            auth_token: Optional authentication token
            options: Additional configuration options
        """
        self.server_url = server_url
        self.debug = debug
        self.timeout = timeout
        self.auth_token = auth_token
        self.options = options or {}
        
        self.session = None
        self.transport = None
        self._pumps: List[asyncio.Task] = []
        self.tools: List[WebSocketMCPTool] = []
        self._init_reconnect(server_url)
        # The loop that owns ``self.session``. ``get_event_loop()`` is
        # thread-local, so close() must not look it up again: a finalizer or a
        # caller on another thread would get a different, idle loop and the
        # scheduled cleanup would never run.
        self._loop = None
        
        # Configure logging
        if debug:
            logger.setLevel(10)  # DEBUG
        else:
            logger.setLevel(30)  # WARNING

        # Initialize connection
        self._initialize()
    
    def _initialize(self):
        """Initialize the connection and discover tools."""
        loop = get_event_loop()
        self._loop = loop
        
        # Start event loop in background thread if not running
        def run_event_loop():
            asyncio.set_event_loop(loop)
            loop.run_forever()
        
        self.loop_thread = threading.Thread(target=run_event_loop, daemon=True)
        self.loop_thread.start()
        
        # Run initialization
        future = asyncio.run_coroutine_threadsafe(self._async_initialize(), loop)
        self.tools = wait_for_mcp_startup(future, self.timeout)
    
    async def _async_initialize(self):
        """Asynchronously initialize connection and discover tools."""
        logger.debug(f"Connecting to MCP server at {redact_string(self.server_url)}")
        
        tools_data = await self._open_session()
        logger.debug(f"Found {len(tools_data)} tools: {[t.name for t in tools_data]}")
        
        return [
            WebSocketMCPTool.from_listed(tool, self.session, self.timeout, server_url=self.server_url, client=self)
            for tool in tools_data
        ]

    async def _open_session(self):
        """Open a transport and a session on it, and return the server's tool list."""
        # Lazy import mcp package
        try:
            from mcp import ClientSession
        except ImportError:
            raise ImportError(
                "mcp package is required. Install it with: pip install mcp"
            )
        
        # Create transport
        self.transport = WebSocketTransport(
            self.server_url,
            auth_token=self.auth_token,
            timeout=self.timeout
        )
        async with AsyncExitStack() as startup:
            startup.push_async_callback(self.transport.close)
            await self.transport.connect()
            read_stream, write_stream = self._create_streams()
            startup.callback(self._cancel_pumps)
            self._session_context = _OwnedContext(ClientSession(read_stream, write_stream))
            self.session = await startup.enter_async_context(self._session_context)
            await self.session.initialize()
            logger.debug("Listing tools...")
            tools_data = await list_all_tools(self.session)
            startup.pop_all()
        return tools_data

    def _reopen(self):
        loop = self._loop
        if loop is None or loop.is_closed() or not loop.is_running():
            raise ConnectionError("the client's event loop is not running")

        async def reopen():
            await self._close_session()
            if self._closed:
                raise ConnectionError("the client was closed")
            return await self._open_session()

        return wait_for_mcp_startup(asyncio.run_coroutine_threadsafe(reopen(), loop), self.timeout)

    def _discard(self):
        asyncio.run_coroutine_threadsafe(self._close_session(), self._loop)

    async def _close_session(self):
        """Close the session, its pumps and the transport; a failing step does not stop the next."""
        context, transport = getattr(self, "_session_context", None), self.transport
        self._session_context = self.session = self.transport = None
        if context is not None:
            try:
                await context.__aexit__(None, None, None)
            except Exception:
                logger.debug("WebSocket MCP: session context exit failed", exc_info=True)
        self._cancel_pumps()
        if transport is not None:
            try:
                await transport.close()
            except Exception:
                logger.debug("WebSocket MCP: transport close failed", exc_info=True)

    def _create_streams(self):
        """Bridge the transport to the memory streams ``ClientSession`` expects."""
        import anyio
        from mcp.shared.message import SessionMessage
        from mcp.types import JSONRPCMessage

        incoming, read_stream = anyio.create_memory_object_stream(0)
        write_stream, outgoing = anyio.create_memory_object_stream(0)
        # The tasks must not hold self, or a dropped client is never collected
        transport = self.transport

        async def read():
            async with incoming:
                try:
                    while not transport._closed:
                        message = await transport.receive()
                        try:
                            parsed = JSONRPCMessage.model_validate(message)
                        except ValueError:
                            logger.warning("Skipping invalid JSON-RPC message")
                            continue
                        await incoming.send(SessionMessage(parsed))
                except Exception as e:
                    if not transport._closed:
                        logger.error(f"Read error: {e}")

        async def write():
            async with outgoing:
                try:
                    async for item in outgoing:
                        await transport.send(
                            item.message.model_dump(by_alias=True, mode="json", exclude_none=True)
                        )
                except Exception as e:
                    if not transport._closed:
                        logger.error(f"Write error: {e}")

        self._pumps = [asyncio.create_task(read()), asyncio.create_task(write())]
        # One dead direction ends both: pending requests get EOF, later sends fail
        for pump, other in (self._pumps, self._pumps[::-1]):
            pump.add_done_callback(lambda _, other=other: other.cancel())
        return read_stream, write_stream

    def _cancel_pumps(self):
        for task in getattr(self, "_pumps", ()):
            task.cancel()

    def __iter__(self):
        """Return iterator over tools."""
        return iter(self.tools)
    
    def to_openai_tools(self) -> List[Dict[str, Any]]:
        """Convert all tools to OpenAI format."""
        return [tool.to_openai_tool() for tool in self.tools]
    
    async def aclose(self):
        """Async cleanup."""
        if self._closed:
            return
        
        self._closed = True
        await self._close_session()

    def close(self, wait: bool = True):
        """Synchronous cleanup. ``wait=False`` only schedules it (finalizers)."""
        if self._closed:
            return
        
        try:
            loop = getattr(self, "_loop", None)
            if loop is not None and not loop.is_closed():
                future = asyncio.run_coroutine_threadsafe(self.aclose(), loop)
                if wait:
                    future.result(timeout=5)
            else:
                # Never connected (or its loop is gone): nothing to close.
                self._closed = True
        except Exception:
            self._closed = True
    
    def __del__(self):
        """Cleanup on garbage collection."""
        try:
            if not self._closed:
                self.close(wait=False)
        except Exception:
            pass
