"""
SSE (Server-Sent Events) client implementation for MCP (Model Context Protocol).
This module provides the necessary classes and functions to connect to an MCP server
over SSE transport.
"""

import asyncio
from contextlib import AsyncExitStack
from praisonaiagents._logging import get_logger
import threading
import json

try:
    from mcp import ClientSession
    from mcp.client.sse import sse_client
    MCP_AVAILABLE = True
except ImportError:
    MCP_AVAILABLE = False
    ClientSession = None
    sse_client = None

logger = get_logger("mcp-sse")

# Import shared utilities for thread-safe event loop and schema fixing
from ..trace.redact import redact_string
from .mcp_schema_utils import RemoteMCPTool, ThreadLocalEventLoop
from .mcp_utils import list_all_tools, wait_for_mcp_startup

# Thread-local event loop for async operations (thread-safe)
_event_loop_manager = ThreadLocalEventLoop()

def get_event_loop():
    """Get or create a thread-local event loop."""
    return _event_loop_manager.get_loop()

class SSEMCPTool(RemoteMCPTool):
    """A wrapper for an MCP tool that can be used with praisonaiagents."""

    _logger = logger

    def _fallback_loop(self):
        return get_event_loop()

class SSEMCPClient:
    """A client for connecting to an MCP server over SSE."""
    
    def __init__(self, server_url: str, debug: bool = False, timeout: int = 60):
        """
        Initialize an SSE MCP client.
        
        Args:
            server_url: The URL of the SSE MCP server
            debug: Whether to enable debug logging
            timeout: Timeout in seconds for operations (default: 60)
        """
        # Check if MCP is available
        if not MCP_AVAILABLE:
            raise ImportError(
                "MCP (Model Context Protocol) package is not installed. "
                "Install it with: pip install praisonaiagents[mcp]"
            )

        self.server_url = server_url
        self.debug = debug
        self.timeout = timeout
        self.session = None
        self.tools = []

        # Set up logging
        if debug:
            logger.setLevel(10)  # DEBUG
        else:
            # Set to WARNING by default to hide INFO messages
            logger.setLevel(30)  # WARNING

        self._initialize()
        
    def _initialize(self):
        """Initialize the connection and tools."""
        # Use the global event loop
        loop = get_event_loop()
        
        # Start a background thread to run the event loop
        def run_event_loop():
            asyncio.set_event_loop(loop)
            loop.run_forever()
        
        self.loop_thread = threading.Thread(target=run_event_loop, daemon=True)
        self.loop_thread.start()
        
        # Run the initialization in the event loop
        future = asyncio.run_coroutine_threadsafe(self._async_initialize(), loop)
        wait_for_mcp_startup(future, self.timeout)
    
    async def _async_initialize(self):
        """Asynchronously initialize the connection and tools."""
        logger.debug(f"Connecting to MCP server at {redact_string(self.server_url)}")
        
        async with AsyncExitStack() as startup:
            self._streams_context = sse_client(url=self.server_url)
            streams = await startup.enter_async_context(self._streams_context)
            self._session_context = ClientSession(*streams)
            self.session = await startup.enter_async_context(self._session_context)
            await self.session.initialize()
            logger.debug("Listing tools...")
            tools_data = await list_all_tools(self.session)
            startup.pop_all()
        logger.debug(f"Found {len(tools_data)} tools: {[tool.name for tool in tools_data]}")
        
        # Not returned: the open connection keeps this task and its result, and the
        # tools lead back to the client.
        self.tools = [
            SSEMCPTool.from_listed(tool, self.session, self.timeout, server_url=self.server_url)
            for tool in tools_data
        ]
    
    def __iter__(self):
        """Return an iterator over the tools."""
        return iter(self.tools)
    
    def to_openai_tools(self):
        """Convert all tools to OpenAI format."""
        return [tool.to_openai_tool() for tool in self.tools]
