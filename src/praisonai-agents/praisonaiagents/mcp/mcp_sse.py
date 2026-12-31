"""
SSE (Server-Sent Events) client implementation for MCP (Model Context Protocol).
This module provides the necessary classes and functions to connect to an MCP server
over SSE transport.
"""

import sys
from typing import Dict, Optional

from praisonaiagents._logging import get_logger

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
from ._remote_client import LifecycleClient
from .mcp_utils import list_all_tools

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


class SSEMCPClient(LifecycleClient):
    """A client for connecting to an MCP server over SSE."""

    _LABEL = "SSE"
    headers = None

    def __init__(self, server_url: str, debug: bool = False, timeout: int = 60,
                 headers: Optional[Dict[str, str]] = None):
        """
        Initialize an SSE MCP client.

        Args:
            server_url: The URL of the SSE MCP server
            debug: Whether to enable debug logging
            timeout: Timeout in seconds for operations (default: 60)
            headers: HTTP headers to send with every request. Never logged.
        """
        if not MCP_AVAILABLE:
            raise ImportError(
                "MCP (Model Context Protocol) package is not installed. "
                "Install it with: pip install praisonaiagents[mcp]"
            )

        self.server_url = server_url
        self.debug = debug
        self.timeout = timeout
        self.headers = headers or None
        self.session = None
        self.tools = []
        self._init_reconnect(server_url)

        if debug:
            logger.setLevel(10)  # DEBUG
        else:
            logger.setLevel(30)  # WARNING

        self._initialize()

    def _initialize(self):
        """Initialize the connection and tools."""
        self._loop = get_event_loop()
        self.loop_thread = None
        self.tools = self._start_lifecycle(reconnecting=False)

    async def _async_initialize(self, *, reconnecting: bool = False):
        """Asynchronously initialize the connection and tools."""
        logger.debug(f"Connecting to MCP server at {redact_string(self.server_url)}")

        streams_context = sse_client(url=self.server_url, headers=self.headers)
        streams = await streams_context.__aenter__()
        self._streams_context = streams_context

        session_context = ClientSession(*streams)
        self.session = await session_context.__aenter__()
        self._session_context = session_context
        await self.session.initialize()
        logger.debug("Listing tools...")
        tools_data = await list_all_tools(self.session)
        logger.debug(f"Found {len(tools_data)} tools: {[tool.name for tool in tools_data]}")
        if reconnecting:
            return tools_data

        return [
            SSEMCPTool.from_listed(
                tool, self.session, self.timeout, server_url=self.server_url, client=self
            )
            for tool in tools_data
        ]

    def __del__(self):
        try:
            if not self._closed:
                self._signal_close()
        except Exception:
            if not sys.is_finalizing():
                logger.debug("SSE MCP: could not signal cleanup", exc_info=True)

    def __iter__(self):
        """Return an iterator over the tools."""
        return iter(self.tools)

    def to_openai_tools(self):
        """Convert all tools to OpenAI format."""
        return [tool.to_openai_tool() for tool in self.tools]
