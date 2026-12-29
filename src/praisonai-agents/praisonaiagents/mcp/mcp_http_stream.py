"""
HTTP Stream client implementation for MCP (Model Context Protocol).
This module provides the necessary classes and functions to connect to an MCP server
over HTTP Stream transport, implementing the Streamable HTTP transport protocol.
"""

import asyncio
import atexit
from concurrent.futures import CancelledError, Future, TimeoutError as FutureTimeoutError
import os
import sys
from praisonaiagents._logging import get_logger
import threading
import json
import logging
import time
import uuid
import weakref
from typing import List, Dict, Any, Optional, Callable, Iterable, Union

try:
    from mcp import ClientSession
    try:
        from mcp.client.streamable_http import streamablehttp_client
    except ImportError:
        streamablehttp_client = None
    MCP_AVAILABLE = True
except ImportError:
    MCP_AVAILABLE = False
    ClientSession = None
    streamablehttp_client = None

try:
    import aiohttp
except ImportError:
    aiohttp = None

logger = get_logger("mcp-http-stream")

# Import shared utilities for thread-safe event loop and schema fixing
from ..trace.redact import redact_string
from .mcp_schema_utils import RemoteMCPTool, ThreadLocalEventLoop, get_running_loop_or_none, rebind_remote_tools
from .mcp_session import parse_sse_event
from .mcp_utils import list_all_tools, wait_for_mcp_startup

# Thread-local event loop for async operations (thread-safe)
_event_loop_manager = ThreadLocalEventLoop()

# Global registry of active clients for cleanup
_active_clients = weakref.WeakSet()
_cleanup_registered = False

def get_event_loop():
    """Get or create a thread-local event loop."""
    return _event_loop_manager.get_loop()

def _cleanup_all_clients():
    """Clean up all active clients at program exit."""
    if not _active_clients:
        return
    
    # Create a copy to avoid modification during iteration
    clients_to_cleanup = list(_active_clients)
    
    for client in clients_to_cleanup:
        try:
            if hasattr(client, '_force_cleanup'):
                client._force_cleanup()
        except Exception:
            # Ignore exceptions during cleanup
            pass

class _BenignSessionTerminationFilter(logging.Filter):
    """Demote benign DELETE warnings only in this transport's closing task."""

    _BENIGN = frozenset(f"Session termination failed: {code}" for code in (404, 405, 410))

    def __init__(self):
        super().__init__()
        self._owner = asyncio.current_task()

    def filter(self, record: logging.LogRecord) -> bool:
        if record.levelno != logging.WARNING or record.exc_info is not None:
            return True
        if get_running_loop_or_none() is None or asyncio.current_task() is not self._owner:
            return True
        message = record.getMessage()
        if message not in self._BENIGN:
            return True
        logger.debug("MCP session teardown skipped (%s)", message)
        return False


def _register_cleanup():
    """Register the cleanup function to run at program exit."""
    global _cleanup_registered
    if not _cleanup_registered:
        atexit.register(_cleanup_all_clients)
        _cleanup_registered = True

def _bounded_httpx_client_factory(max_response_bytes):
    import httpx

    class BoundedStream(httpx.AsyncByteStream):
        def __init__(self, stream):
            self.stream = stream

        async def __aiter__(self):
            total_bytes = 0
            async for chunk in self.stream:
                total_bytes += len(chunk)
                if total_bytes > max_response_bytes:
                    raise ValueError(f"MCP response exceeded maximum of {max_response_bytes} bytes")
                yield chunk

        async def aclose(self):
            await self.stream.aclose()

    class BoundedClient(httpx.AsyncClient):
        async def send(self, request, *, stream=False, **kwargs):
            response = await super().send(request, stream=True, **kwargs)
            encoding = response.headers.get("content-encoding", "identity").lower()
            if encoding not in ("", "identity"):
                await response.aclose()
                raise ValueError("Compressed MCP responses are not supported with a response byte limit")
            content_length = response.headers.get("content-length")
            try:
                content_length = int(content_length) if content_length is not None else None
            except ValueError:
                content_length = None
            if content_length is not None and content_length > max_response_bytes:
                await response.aclose()
                raise ValueError(f"MCP response exceeded maximum of {max_response_bytes} bytes")
            response.stream = BoundedStream(response.stream)
            if not stream:
                try:
                    await response.aread()
                except BaseException:
                    await response.aclose()
                    raise
                await response.aclose()
            return response

    def create_client(headers=None, timeout=None, auth=None):
        request_headers = dict(headers or {})
        request_headers["Accept-Encoding"] = "identity"
        return BoundedClient(
            headers=request_headers,
            timeout=timeout,
            auth=auth,
            trust_env=True,
        )

    return create_client


def _is_interactive_tty() -> bool:
    if os.environ.get("CI", "").strip().lower() not in ("", "0", "false") or os.environ.get("GITHUB_ACTIONS"):
        return False
    try:
        return bool(sys.stdin and sys.stdin.isatty())
    except (OSError, ValueError, AttributeError):
        return False


def _build_httpx_oauth(server_url: str, headers: Optional[Dict[str, str]] = None,
                       options: Optional[Dict[str, Any]] = None):
    """Build an ``httpx.Auth`` for OAuth bearer attachment and 401 refresh, or None."""
    opts = options or {}
    oauth_opt = opts.get("oauth")
    if oauth_opt is False or (headers and any(k.lower() == "authorization" for k in headers)):
        return None
    storage = opts.get("auth_storage")
    if storage is None:
        from pathlib import Path
        from ..paths import get_mcp_auth_path
        if not oauth_opt and not Path(get_mcp_auth_path()).is_file():
            return None
        from .mcp_auth_storage import MCPAuthStorage
        storage = MCPAuthStorage()
    name = opts.get("name")
    entry = storage.get_for_url(name, server_url) if name else None
    found = (name, entry) if entry else storage.find_by_url(server_url)
    if not oauth_opt and not found:
        return None
    mcp_name = name or (found[0] if found else server_url)
    if isinstance(oauth_opt, dict) and oauth_opt.get("client_id") and not ((storage.get_for_url(mcp_name, server_url) or {}).get("client_info") or {}).get("client_id"):
        storage.set_client_info(mcp_name, {"client_id": oauth_opt["client_id"]}, server_url=server_url)
    import httpx
    from .oauth_provider import InteractiveAuthRequired, MCPOAuthProvider

    provider = MCPOAuthProvider(mcp_name=mcp_name, server_url=server_url, storage=storage, open_browser=False)

    class _MCPOAuthAuth(httpx.Auth):
        def __init__(self):
            self._lock: Optional[asyncio.Lock] = None

        def _handle_401(self, www_auth: Optional[str], failed_hdr: Optional[str]) -> str:
            current = provider.get_valid_token()
            if current and f"Bearer {current}" != failed_hdr:
                return current
            if refreshed := provider.refresh_token():
                return refreshed
            if not _is_interactive_tty():
                raise InteractiveAuthRequired(
                    f"Interactive OAuth is required for {server_url}. Run `praisonai mcp auth {mcp_name}` from a terminal."
                )
            if current:
                storage.set_tokens(mcp_name, {}, server_url=server_url)
            provider.open_browser = True
            return provider.ensure_authenticated(www_authenticate=www_auth)

        async def async_auth_flow(self, request):
            if not any(k.lower() == "authorization" for k in request.headers):
                if token := await asyncio.to_thread(provider.get_valid_token):
                    request.headers["Authorization"] = f"Bearer {token}"
            response = yield request
            if response.status_code != 401:
                return
            self._lock = self._lock or asyncio.Lock()
            async with self._lock:
                new_token = await asyncio.to_thread(
                    self._handle_401, response.headers.get("www-authenticate"), request.headers.get("Authorization")
                )
            request.headers["Authorization"] = f"Bearer {new_token}"
            yield request

    return _MCPOAuthAuth()

class HTTPStreamMCPTool(RemoteMCPTool):
    """A wrapper for an MCP tool that can be used with praisonaiagents."""

    _logger = logger

    def __init__(self, name: str, description: str, session: ClientSession, input_schema: Optional[Dict[str, Any]] = None, timeout: int = 60, annotations: Optional[Any] = None):
        """Store the tool metadata and the annotations the server gave for it."""
        super().__init__(name, description, session, input_schema, timeout)
        self.annotations = annotations

    def _fallback_loop(self):
        return get_event_loop()

class HTTPStreamTransport:
    """
    HTTP Stream Transport implementation for MCP.
    
    This transport provides a single endpoint for all MCP communication,
    supporting both batch (JSON) and streaming (SSE) response modes.
    
    Per MCP Protocol Revision 2025-11-25:
    - Includes MCP-Protocol-Version header on all requests
    - Handles session management via Mcp-Session-Id header
    - Supports SSE resumability via Last-Event-ID
    """
    
    # Default protocol version for backward compatibility
    DEFAULT_PROTOCOL_VERSION = '2025-03-26'
    
    def __init__(self, base_url: str, session_id: Optional[str] = None, options: Optional[Dict[str, Any]] = None):
        self.base_url = base_url
        self.session_id = session_id
        self.options = options or {}
        self.response_mode = self.options.get('responseMode', 'batch')
        self.protocol_version = self.options.get('protocol_version', self.DEFAULT_PROTOCOL_VERSION)
        
        # Track last event ID for resumability
        self.last_event_id: Optional[str] = None
        self._retry_delay_ms: int = 3000  # Default retry delay
        
        self.headers = {
            'Content-Type': 'application/json',
            'Accept': 'application/json, text/event-stream',
            'Mcp-Protocol-Version': self.protocol_version  # Required per spec
        }
        if session_id:
            self.headers['Mcp-Session-Id'] = session_id
        
        # Add custom headers if provided
        if 'headers' in self.options:
            self.headers.update(self.options['headers'])
        
        self._session = None
        self._sse_task = None
        self._message_queue = asyncio.Queue()
        self._pending_requests = {}
        self._closing = False
        self._closed = False
        
    async def __aenter__(self):
        self._session = aiohttp.ClientSession()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        # Prevent double closing
        if self._closed:
            return
        
        # Set closing flag to stop listener gracefully
        self._closing = True
        self._closed = True
        
        if self._sse_task:
            self._sse_task.cancel()
            try:
                await self._sse_task
            except asyncio.CancelledError:
                pass
        if self._session:
            await self._session.close()
    
    def __del__(self):
        """Lightweight cleanup during garbage collection."""
        # Note: We cannot safely run async cleanup in __del__
        # The best practice is to use async context managers or explicit close() calls
        pass
    
    
    async def send_request(self, request: Dict[str, Any]) -> Union[Dict[str, Any], None]:
        """Send a request to the HTTP Stream endpoint."""
        if not self._session:
            raise RuntimeError("Transport not initialized. Use async context manager.")
        
        try:
            async with self._session.post(self.base_url, json=request, headers=self.headers) as response:
                # Update session ID if provided in response
                if 'Mcp-Session-Id' in response.headers:
                    self.session_id = response.headers['Mcp-Session-Id']
                    self.headers['Mcp-Session-Id'] = self.session_id
                
                # Handle different response types
                content_type = response.headers.get('Content-Type', '')
                
                if 'text/event-stream' in content_type:
                    # Stream mode - process SSE events
                    return await self._process_sse_response(response)
                else:
                    # Batch mode - return JSON response
                    return await response.json()
                    
        except Exception as e:
            logger.error(f"Error sending request: {e}")
            raise
    
    def _read_event(self, event_text: str) -> List[Any]:
        """Remember the event's id and retry delay for resumability; return its message, if any, in a list."""
        event = parse_sse_event(event_text)
        if event.get('id'):
            self.last_event_id = event['id']
        if 'retry' in event:
            self._retry_delay_ms = event['retry']
        data = event.get('data')
        if not data:
            return []
        try:
            return [json.loads(data)]
        except json.JSONDecodeError:
            logger.error(f"Failed to parse SSE event: {data}")
            return []
    
    async def _process_sse_response(self, response):
        """Process SSE response stream with resumability support."""
        buffer = ""
        async for chunk in response.content:
            buffer += chunk.decode('utf-8')
            
            # Process complete SSE events
            while "\n\n" in buffer:
                event, buffer = buffer.split("\n\n", 1)
                for message in self._read_event(event):
                    if 'id' in message and message['id'] in self._pending_requests:
                        # This is a response to a pending request
                        self._pending_requests[message['id']].set_result(message)
                    else:
                        # This is a server-initiated message
                        await self._message_queue.put(message)
    
    async def terminate_session(self) -> bool:
        """
        Terminate the session via HTTP DELETE.
        
        Per MCP spec: Clients that no longer need a particular session
        SHOULD send an HTTP DELETE to the MCP endpoint with the
        Mcp-Session-Id header to explicitly terminate the session.
        
        Returns:
            True if session was terminated, False if server doesn't support it
        """
        if not self._session or not self.session_id:
            return False
        
        try:
            headers = {
                'Mcp-Session-Id': self.session_id,
                'Mcp-Protocol-Version': self.protocol_version
            }
            async with self._session.delete(self.base_url, headers=headers) as response:
                if response.status == 405:
                    # Server doesn't allow client-initiated session termination
                    logger.debug("Server does not allow session termination via DELETE")
                    return False
                elif response.status in (200, 202, 204):
                    # Session terminated successfully
                    self.session_id = None
                    self.headers.pop('Mcp-Session-Id', None)
                    return True
                else:
                    logger.warning(f"Unexpected response to DELETE: {response.status}")
                    return False
        except Exception as e:
            logger.error(f"Error terminating session: {e}")
            return False
    
    async def start_sse_listener(self):
        """Start listening for SSE events from the server."""
        if self._sse_task is None or self._sse_task.done():
            self._sse_task = asyncio.create_task(self._sse_listener())
    
    async def _sse_listener(self):
        """Background task to listen for SSE events with resumability support."""
        while True:
            try:
                # Check if we should stop
                if hasattr(self, '_closing') and self._closing:
                    break
                    
                url = self.base_url
                
                # Build headers per MCP spec
                headers = {
                    'Accept': 'text/event-stream',
                    'Cache-Control': 'no-cache',
                    'Mcp-Protocol-Version': self.protocol_version  # Required per spec
                }
                if self.session_id:
                    headers['Mcp-Session-Id'] = self.session_id
                
                # Include Last-Event-ID for resumability per spec
                if self.last_event_id:
                    headers['Last-Event-ID'] = self.last_event_id
                
                async with self._session.get(url, headers=headers) as response:
                    # Handle session expiration (HTTP 404)
                    if response.status == 404:
                        logger.warning("Session expired (HTTP 404), need to reinitialize")
                        self.session_id = None
                        self.headers.pop('Mcp-Session-Id', None)
                        break
                    
                    buffer = ""
                    async for chunk in response.content:
                        # Check if we should stop
                        if hasattr(self, '_closing') and self._closing:
                            break
                            
                        buffer += chunk.decode('utf-8')
                        
                        # Process complete SSE events
                        while "\n\n" in buffer:
                            event, buffer = buffer.split("\n\n", 1)
                            for message in self._read_event(event):
                                await self._message_queue.put(message)
                                
            except asyncio.CancelledError:
                # Proper shutdown
                break
            except Exception as e:
                if not (hasattr(self, '_closing') and self._closing):
                    logger.error(f"SSE listener error: {e}")
                    # Use retry delay from server or default
                    await asyncio.sleep(self._retry_delay_ms / 1000.0)
                else:
                    break
    
    def read_stream(self):
        """Create a read stream for the ClientSession."""
        async def _read():
            while True:
                message = await self._message_queue.get()
                yield message
        return _read()
    
    def write_stream(self):
        """Create a write stream for the ClientSession."""
        async def _write(message):
            if hasattr(message, 'to_dict'):
                message = message.to_dict()
            response = await self.send_request(message)
            return response
        return _write

class HTTPStreamMCPClient:
    """A client for connecting to an MCP server over HTTP Stream transport."""

    _MAX_RECONNECT_ATTEMPTS = 3

    def __init__(self, server_url: str, debug: bool = False, timeout: int = 60, options: Optional[Dict[str, Any]] = None):
        """
        Initialize an HTTP Stream MCP client.
        
        Args:
            server_url: The URL of the HTTP Stream MCP server
            debug: Whether to enable debug logging
            timeout: Timeout in seconds for operations (default: 60)
            options: Additional configuration options for the transport
        """
        # Check if MCP is available
        if not MCP_AVAILABLE:
            raise ImportError(
                "MCP (Model Context Protocol) package is not installed. "
                "Install it with: pip install praisonaiagents[mcp]"
            )

        # The official streamablehttp_client (httpx-based) is required for the
        # Streamable HTTP transport.
        if streamablehttp_client is None:
            raise ImportError(
                "The installed 'mcp' package does not provide the Streamable HTTP "
                "client (mcp.client.streamable_http.streamablehttp_client). "
                "This transport was removed in mcp 2.x; install a compatible "
                "version with: pip install \"mcp<2\""
            )

        # Use the server URL exactly as provided. The official
        # streamablehttp_client posts to this URL directly, so silently
        # rewriting a bare-host URL (e.g. appending '/mcp') would POST to a
        # non-existent endpoint, yielding HTTP 404 which the SDK surfaces as
        # "Session terminated" during initialize().
        self.base_url = server_url
        
        self.debug = debug
        self.timeout = timeout
        self.options = options or {}
        self.max_response_bytes = self.options.get('max_response_bytes')
        if self.max_response_bytes is not None and (
            isinstance(self.max_response_bytes, bool)
            or not isinstance(self.max_response_bytes, int)
            or self.max_response_bytes <= 0
        ):
            raise ValueError("max_response_bytes must be a positive integer")
        self.session = None
        self.tools = []
        self.transport = None
        self._closed = False
        self.generation = 0
        self._reconnect_lock = threading.Lock()
        self._consecutive_reconnect_failures = 0
        
        # Set up logging
        if debug:
            logger.setLevel(10)  # DEBUG
        else:
            # Set to WARNING by default to hide INFO messages
            logger.setLevel(30)  # WARNING

        # Register this client for cleanup and setup exit handler
        _active_clients.add(self)
        _register_cleanup()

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
        """Replace a dead session and update existing tool wrappers in place.

        Serialized per client; returns True if this call or another thread
        advanced ``self.generation`` past *generation*.
        """
        with self._reconnect_lock:
            if self._closed:
                return False
            if self.generation != generation:
                return True
            if self._consecutive_reconnect_failures >= self._MAX_RECONNECT_ATTEMPTS:
                return False
            logger.warning(
                "HTTP-stream MCP session lost (%s); reconnecting (attempt %d/%d)",
                redact_string(self.base_url),
                self._consecutive_reconnect_failures + 1,
                self._MAX_RECONNECT_ATTEMPTS,
            )
            self._stop_current_lifecycle(wait=True)
            try:
                tools_data = self._start_lifecycle(reconnecting=True)
            except Exception as exc:
                self._consecutive_reconnect_failures += 1
                logger.error("HTTP-stream MCP reconnect failed: %s", exc)
                return False
            rebind_remote_tools(self.tools, self.session, self._loop, tools_data)
            self.generation += 1
            self._consecutive_reconnect_failures = 0
            return True

    async def _run_lifecycle(self, ready, close_event, *, reconnecting: bool = False):
        """Enter and exit MCP's AnyIO contexts in the same task."""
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
                del ready, result  # The tools lead back to the client.
                await close_event.wait()
        finally:
            client = client_ref()
            if client is None:
                await HTTPStreamMCPClient._exit_contexts(*contexts)
            else:
                await client._cleanup_contexts()
    
    async def _async_initialize(self, *, reconnecting: bool = False):
        """Asynchronously initialize the connection and tools."""
        logger.debug(f"Connecting to MCP server at {redact_string(self.base_url)}")

        # Use the official MCP SDK's Streamable HTTP client so that the read and
        # write streams are proper anyio memory-object streams that ClientSession
        # can drive. A hand-rolled transport would pass a plain function where the
        # SDK expects a stream with .send()/.receive(), breaking session.initialize().
        if streamablehttp_client is None:
            raise ImportError(
                "The installed 'mcp' package does not provide "
                "mcp.client.streamable_http.streamablehttp_client. "
                "This transport was removed in mcp 2.x; install a compatible "
                "version with: pip install \"mcp<2\""
            )

        headers = self.options.get('headers') or None
        auth = _build_httpx_oauth(self.base_url, headers=headers, options=self.options)

        client_options = {
            "url": self.base_url,
            "headers": headers,
            "timeout": self.timeout,
        }
        if auth is not None:
            client_options["auth"] = auth
        if self.max_response_bytes is not None:
            client_options["httpx_client_factory"] = _bounded_httpx_client_factory(
                self.max_response_bytes
            )
        streams_context = streamablehttp_client(**client_options)
        read_stream, write_stream, _ = await streams_context.__aenter__()
        self._streams_context = streams_context

        session_context = ClientSession(read_stream, write_stream)
        self.session = await session_context.__aenter__()
        self._session_context = session_context
        await self.session.initialize()
        logger.debug("Listing tools...")
        tools_data = await list_all_tools(self.session)
        logger.debug(f"Found {len(tools_data)} tools: {[tool.name for tool in tools_data]}")
        if reconnecting:
            return tools_data

        return [
            HTTPStreamMCPTool.from_listed(
                tool, self.session, self.timeout, server_url=self.base_url,
                client=self, annotations=getattr(tool, 'annotations', None)
            )
            for tool in tools_data
        ]
    
    def __iter__(self):
        """Return an iterator over the tools."""
        return iter(self.tools)
    
    def to_openai_tools(self):
        """Convert all tools to OpenAI format."""
        return [tool.to_openai_tool() for tool in self.tools]
    
    async def __aenter__(self):
        """Async context manager entry."""
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        await self.aclose()
    
    async def _cleanup_contexts(self):
        """Exit any entered SDK contexts, tolerating partial initialization."""
        contexts = getattr(self, "_session_context", None), getattr(self, "_streams_context", None)
        self._session_context = self._streams_context = self.session = None
        await self._exit_contexts(*contexts)

    @staticmethod
    async def _exit_contexts(session_context, streams_context):
        async def exit_context(label, context):
            if context is None:
                return
            try:
                await context.__aexit__(None, None, None)
            except Exception:
                logger.debug("HTTP-stream MCP: %s context exit failed", label, exc_info=True)

        try:
            await exit_context("session", session_context)
        finally:
            if streams_context is not None:
                sdk_logger = logging.getLogger("mcp.client.streamable_http")
                teardown_filter = _BenignSessionTerminationFilter()
                sdk_logger.addFilter(teardown_filter)
                try:
                    await exit_context("streams", streams_context)
                finally:
                    sdk_logger.removeFilter(teardown_filter)

    async def aclose(self):
        """Async cleanup method to close all resources."""
        lifecycle = self._signal_close()
        if lifecycle is not None:
            await asyncio.shield(asyncio.wrap_future(lifecycle))

    def _signal_close(self):
        self._closed = True
        loop = getattr(self, "_loop", None)
        lifecycle = getattr(self, "_lifecycle", None)
        if lifecycle is None or lifecycle.done() or loop is None or loop.is_closed() or sys.is_finalizing():
            return None
        try:
            loop.call_soon_threadsafe(self._close_event.set)
        except RuntimeError:  # Loop closed concurrently.
            return None
        return lifecycle

    def close(self):
        """Signal teardown and wait briefly when called from synchronous code."""
        lifecycle = self._signal_close()
        if lifecycle is None or get_running_loop_or_none() is not None or not self._loop.is_running():
            return
        try:
            lifecycle.result(timeout=5)
        except CancelledError:
            logger.debug("HTTP-stream MCP: teardown task was cancelled")
        except FutureTimeoutError:
            logger.debug("HTTP-stream MCP: teardown continues after close timed out")

    def _force_cleanup(self):
        """Signal teardown without waiting from finalizers."""
        self._signal_close()
    
    def __del__(self):
        """Cleanup when object is garbage collected."""
        try:
            if not self._closed:
                self._force_cleanup()
        except Exception:
            # Never raise exceptions in __del__
            pass
