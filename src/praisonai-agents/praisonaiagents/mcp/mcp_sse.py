"""
SSE (Server-Sent Events) client implementation for MCP (Model Context Protocol).
This module provides the necessary classes and functions to connect to an MCP server
over SSE transport.
"""

import asyncio
from concurrent.futures import CancelledError, Future, TimeoutError as FutureTimeoutError
import sys
import threading
import weakref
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
from .mcp_schema_utils import RemoteMCPTool, ThreadLocalEventLoop, get_running_loop_or_none, rebind_remote_tools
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

    _MAX_RECONNECT_ATTEMPTS = 3

    def __init__(self, server_url: str, debug: bool = False, timeout: int = 60):
        """
        Initialize an SSE MCP client.

        Args:
            server_url: The URL of the SSE MCP server
            debug: Whether to enable debug logging
            timeout: Timeout in seconds for operations (default: 60)
        """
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
        self._closed = False
        self.generation = 0
        self._reconnect_lock = threading.Lock()
        self._consecutive_reconnect_failures = 0

        if debug:
            logger.setLevel(10)  # DEBUG
        else:
            logger.setLevel(30)  # WARNING

        self._initialize()

    def _start_lifecycle(self, *, reconnecting: bool = False):
        """Launch a lifecycle task on ``self._loop`` and wait for initialization."""
        loop = self._loop
        if not loop.is_running():
            def run_event_loop():
                asyncio.set_event_loop(loop)
                loop.run_forever()

            self.loop_thread = threading.Thread(target=run_event_loop, daemon=True)
            self.loop_thread.start()

        ready = Future()
        close_event = asyncio.Event()
        self._close_event = close_event
        lifecycle = asyncio.run_coroutine_threadsafe(
            self._run_lifecycle(ready, close_event, reconnecting=reconnecting), loop
        )
        self._lifecycle = lifecycle
        try:
            return wait_for_mcp_startup(ready, self.timeout)
        except BaseException:
            if not ready.done() or ready.cancelled():
                lifecycle.cancel()
            else:
                self._stop_current_lifecycle(wait=False)
            raise

    def _stop_current_lifecycle(self, *, wait: bool = True) -> None:
        """Tear down the active lifecycle task without marking the client closed."""
        loop = getattr(self, "_loop", None)
        lifecycle = getattr(self, "_lifecycle", None)
        close_event = getattr(self, "_close_event", None)
        if lifecycle is None or lifecycle.done() or loop is None or loop.is_closed() or sys.is_finalizing():
            return
        try:
            if close_event is not None:
                loop.call_soon_threadsafe(close_event.set)
        except RuntimeError:
            return
        if wait and get_running_loop_or_none() is None and loop.is_running():
            try:
                lifecycle.result(timeout=min(5, self.timeout))
            except (CancelledError, FutureTimeoutError):
                pass

    def _initialize(self):
        """Initialize the connection and tools."""
        self._loop = get_event_loop()
        self.loop_thread = None
        self.tools = self._start_lifecycle(reconnecting=False)

    def reconnect(self, generation: int) -> bool:
        """Replace a dead SSE session and update existing tool wrappers in place."""
        with self._reconnect_lock:
            if self._closed:
                return False
            if self.generation != generation:
                return True
            if self._consecutive_reconnect_failures >= self._MAX_RECONNECT_ATTEMPTS:
                return False
            logger.warning(
                "SSE MCP session lost (%s); reconnecting (attempt %d/%d)",
                redact_string(self.server_url),
                self._consecutive_reconnect_failures + 1,
                self._MAX_RECONNECT_ATTEMPTS,
            )
            self._stop_current_lifecycle(wait=True)
            try:
                tools_data = self._start_lifecycle(reconnecting=True)
            except Exception as exc:
                self._consecutive_reconnect_failures += 1
                logger.error("SSE MCP reconnect failed: %s", exc)
                return False
            rebind_remote_tools(self.tools, self.session, self._loop, tools_data)
            self.generation += 1
            self._consecutive_reconnect_failures = 0
            return True

    async def _run_lifecycle(self, ready, close_event, *, reconnecting: bool = False):
        """Enter and exit SSE's AnyIO contexts in the same task."""
        try:
            result = await self._async_initialize(reconnecting=reconnecting)
        except BaseException as error:
            await self._cleanup_contexts()
            if ready.set_running_or_notify_cancel():
                ready.set_exception(error)
            return

        client_ref = weakref.ref(self)
        contexts = self._session_context, self._streams_context
        del self  # The task must not keep the client alive until signalled.
        try:
            if ready.set_running_or_notify_cancel():
                ready.set_result(result)
                del ready, result
                await close_event.wait()
        finally:
            client = client_ref()
            if client is None:
                await SSEMCPClient._exit_contexts(*contexts)
            else:
                await client._cleanup_contexts()

    async def _async_initialize(self, *, reconnecting: bool = False):
        """Asynchronously initialize the connection and tools."""
        logger.debug(f"Connecting to MCP server at {redact_string(self.server_url)}")

        streams_context = sse_client(url=self.server_url)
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

    async def _cleanup_contexts(self):
        contexts = getattr(self, "_session_context", None), getattr(self, "_streams_context", None)
        self._session_context = self._streams_context = self.session = None
        await self._exit_contexts(*contexts)

    @staticmethod
    async def _exit_contexts(session_context, streams_context):
        for label, context in (("session", session_context), ("streams", streams_context)):
            if context is None:
                continue
            try:
                await context.__aexit__(None, None, None)
            except Exception:
                logger.debug("SSE MCP: %s context exit failed", label, exc_info=True)

    def _signal_close(self):
        self._closed = True
        loop = getattr(self, "_loop", None)
        lifecycle = getattr(self, "_lifecycle", None)
        close_event = getattr(self, "_close_event", None)
        if lifecycle is None or lifecycle.done() or loop is None or loop.is_closed() or sys.is_finalizing():
            return None
        try:
            if close_event is not None:
                loop.call_soon_threadsafe(close_event.set)
        except RuntimeError:
            return None
        return lifecycle

    def close(self):
        """Signal teardown and wait briefly when called from synchronous code."""
        lifecycle = self._signal_close()
        if lifecycle is None or get_running_loop_or_none() is not None or not self._loop.is_running():
            return
        try:
            lifecycle.result(timeout=5)
        except (CancelledError, FutureTimeoutError):
            pass

    def shutdown(self):
        """Close the SSE MCP client connection."""
        self.close()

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
