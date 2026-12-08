"""
HTTP Stream client implementation for MCP (Model Context Protocol).
This module provides the necessary classes and functions to connect to an MCP server
over HTTP Stream transport, implementing the Streamable HTTP transport protocol.
"""

import asyncio
import atexit
import concurrent.futures
import contextvars
import inspect
import logging
import math
import os
import sys
from praisonaiagents._logging import get_logger
import threading
import json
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

_BENIGN_TEARDOWN_STATUSES = frozenset({404, 410})
_BENIGN_TEARDOWN_MESSAGES = frozenset({
    "Session termination failed: 404",
    "Session termination failed: 410",
})
_ACTIVE_TEARDOWN_OWNER: contextvars.ContextVar[Optional[Any]] = contextvars.ContextVar(
    "_http_stream_teardown_owner", default=None
)


class _BenignTeardownFilter(logging.Filter):
    def __init__(self, owner: Any = None):
        super().__init__()
        self._owner = owner

    def filter(self, record: logging.LogRecord) -> bool:
        if self._owner is not None and _ACTIVE_TEARDOWN_OWNER.get() is not self._owner:
            return True
        if record.levelno == logging.WARNING:
            try:
                msg = record.getMessage()
            except Exception:
                return True
            if self._owner is not None and getattr(self._owner, "_delete_hook_installed", False):
                if (
                    record.exc_info is None
                    and getattr(self._owner, "_last_delete_status", None) in _BENIGN_TEARDOWN_STATUSES
                    and msg in _BENIGN_TEARDOWN_MESSAGES
                ):
                    self._owner._last_delete_status = None
                    logger.debug("HTTP-stream MCP: %s (ignored)", msg)
                    return False
                return True
            if record.exc_info is None and msg in _BENIGN_TEARDOWN_MESSAGES:
                logger.debug("HTTP-stream MCP: %s (ignored)", msg)
                return False
        return True

# Import shared utilities for thread-safe event loop and schema fixing
from ..trace.redact import redact_string
from .mcp_schema_utils import ThreadLocalEventLoop, build_openai_tool_dict, build_tool_signature, get_running_loop_or_none, remote_tool_error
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


def _default_httpx_client_factory():
    if streamablehttp_client is not None:
        try:
            default = inspect.signature(streamablehttp_client).parameters["httpx_client_factory"].default
            if callable(default) and default is not inspect.Parameter.empty:
                return default
        except (KeyError, TypeError, ValueError):
            pass
    return None


def _wrap_httpx_factory_for_teardown(base_factory, owner):
    def create_client(headers=None, timeout=None, auth=None):
        client = base_factory(headers=headers, timeout=timeout, auth=auth)
        owner._delete_hook_installed = True

        async def _record_delete_status(response):
            if _ACTIVE_TEARDOWN_OWNER.get() is owner:
                owner._last_delete_status = response.status_code

        hooks = client.event_hooks
        hooks["response"] = [*hooks.get("response", ()), _record_delete_status]
        return client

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

class HTTPStreamMCPTool:
    """A wrapper for an MCP tool that can be used with praisonaiagents."""
    
    def __init__(self, name: str, description: str, session: ClientSession, input_schema: Optional[Dict[str, Any]] = None, timeout: int = 60, annotations: Optional[Any] = None):
        """Store the tool metadata, build its call signature, and remember the session's event loop."""
        self.name = name
        self.__name__ = name  # Required for Agent to recognize it as a tool
        self.__qualname__ = name  # Required for Agent to recognize it as a tool
        self.__doc__ = description  # Required for Agent to recognize it as a tool
        self.description = description
        self.session = session
        self.input_schema = input_schema or {}
        self.timeout = timeout
        self.annotations = annotations
        
        # Create a signature based on input schema
        self.__signature__ = build_tool_signature(input_schema)
        # The client creates this wrapper on the loop that owns ``session``
        self._loop = get_running_loop_or_none()
        
    def __call__(self, **kwargs):
        """Synchronous wrapper for the async call."""
        logger.debug(f"Tool {self.name} called with args: {kwargs}")
        
        # Run on the session's loop; the caller's thread-local loop is not running
        loop = self._loop or get_event_loop()
        
        # Run the async call in the event loop
        future = asyncio.run_coroutine_threadsafe(self._async_call(**kwargs), loop)
        try:
            # Wait for the result with a timeout
            return future.result(timeout=self.timeout)
        except Exception as e:
            future.cancel()
            logger.error(f"Error calling tool {self.name}: {e!r}")
            return remote_tool_error(self.name, e, self.timeout)
    
    async def _async_call(self, **kwargs):
        """Call the tool with the provided arguments."""
        logger.debug(f"Async calling tool {self.name} with args: {kwargs}")
        try:
            from ..streaming.events import mcp_progress_callback
            progress_callback = mcp_progress_callback(self.name)
            if progress_callback is None:
                result = await self.session.call_tool(self.name, kwargs)
            else:
                result = await self.session.call_tool(
                    self.name, kwargs, progress_callback=progress_callback
                )
            if getattr(result, 'isError', False):
                raise RuntimeError(f"MCP tool {self.name} failed: {result.content}")
            
            # Extract text from result
            if hasattr(result, 'content') and result.content:
                if hasattr(result.content[0], 'text'):
                    return result.content[0].text
                return str(result.content[0])
            return str(result)
        except Exception as e:
            logger.error(f"Error in _async_call for {self.name}: {e}")
            raise
    
    def to_openai_tool(self):
        """Convert the tool to OpenAI format."""
        return build_openai_tool_dict(self.name, self.description, self.input_schema)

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
    
    async def _process_sse_response(self, response):
        """Process SSE response stream with resumability support."""
        buffer = ""
        async for chunk in response.content:
            buffer += chunk.decode('utf-8')
            
            # Process complete SSE events
            while "\n\n" in buffer:
                event, buffer = buffer.split("\n\n", 1)
                lines = event.strip().split("\n")
                
                # Parse SSE event fields per spec
                event_id = None
                data_lines = []
                retry_value = None
                
                for line in lines:
                    if line.startswith("id:"):
                        # Track event ID for resumability
                        event_id = line[3:].strip()
                    elif line.startswith("data:"):
                        data_lines.append(line[5:].strip())
                    elif line.startswith("retry:"):
                        # Handle retry field per SSE spec
                        try:
                            retry_value = int(line[6:].strip())
                        except ValueError:
                            pass
                
                # Update last event ID for resumability
                if event_id:
                    self.last_event_id = event_id
                
                # Update retry delay if provided
                if retry_value is not None:
                    self._retry_delay_ms = retry_value
                
                # Process data if present
                data = '\n'.join(data_lines) if data_lines else None
                if data:
                    try:
                        message = json.loads(data)
                        # Process the message
                        if 'id' in message and message['id'] in self._pending_requests:
                            # This is a response to a pending request
                            self._pending_requests[message['id']].set_result(message)
                        else:
                            # This is a server-initiated message
                            await self._message_queue.put(message)
                    except json.JSONDecodeError:
                        logger.error(f"Failed to parse SSE event: {data}")
    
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
                            lines = event.strip().split("\n")
                            
                            # Parse SSE event fields
                            event_id = None
                            data_lines = []
                            retry_value = None
                            
                            for line in lines:
                                if line.startswith("id:"):
                                    event_id = line[3:].strip()
                                elif line.startswith("data:"):
                                    data_lines.append(line[5:].strip())
                                elif line.startswith("retry:"):
                                    try:
                                        retry_value = int(line[6:].strip())
                                    except ValueError:
                                        pass
                            
                            # Update last event ID for resumability
                            if event_id:
                                self.last_event_id = event_id
                            
                            # Update retry delay if provided
                            if retry_value is not None:
                                self._retry_delay_ms = retry_value
                            
                            # Process data
                            data = '\n'.join(data_lines) if data_lines else None
                            if data:
                                try:
                                    message = json.loads(data)
                                    await self._message_queue.put(message)
                                except json.JSONDecodeError:
                                    logger.error(f"Failed to parse SSE event: {data}")
                                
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


class _HTTPStreamSessionOwner:
    """Own entered SDK contexts and close signaling outside HTTPStreamMCPClient refs."""

    def __init__(self):
        self.loop = None
        self.closed = False
        self.session = None
        self.session_context = None
        self.streams_context = None
        self.lifecycle_future = None
        self.close_event = None
        self.close_future = None
        self.close_task = None
        self._delete_hook_installed = False
        self._last_delete_status = None

    async def cleanup_contexts(self):
        session_context, self.session_context, self.session = (
            self.session_context, None, None
        )
        if session_context is not None:
            try:
                await session_context.__aexit__(None, None, None)
            except Exception:
                logger.debug("HTTP-stream MCP: session context exit failed", exc_info=True)

        streams_context, self.streams_context = self.streams_context, None
        if streams_context is not None:
            self._last_delete_status = None
            sdk_logger = logging.getLogger("mcp.client.streamable_http")
            teardown_filter = _BenignTeardownFilter(self)
            token = _ACTIVE_TEARDOWN_OWNER.set(self)
            sdk_logger.addFilter(teardown_filter)
            try:
                await streams_context.__aexit__(None, None, None)
            except Exception:
                logger.debug("HTTP-stream MCP: streams context exit failed", exc_info=True)
            finally:
                sdk_logger.removeFilter(teardown_filter)
                _ACTIVE_TEARDOWN_OWNER.reset(token)

    async def open_session(
        self,
        base_url: str,
        timeout: float,
        options: Dict[str, Any],
        max_response_bytes: Optional[int],
    ):
        logger.debug(f"Connecting to MCP server at {redact_string(base_url)}")
        if streamablehttp_client is None:
            raise ImportError(
                "The installed 'mcp' package does not provide "
                "mcp.client.streamable_http.streamablehttp_client. "
                "This transport was removed in mcp 2.x; install a compatible "
                "version with: pip install \"mcp<2\""
            )

        headers = options.get('headers') or None
        auth = _build_httpx_oauth(base_url, headers=headers, options=options)

        client_options = {
            "url": base_url,
            "headers": headers,
            "timeout": timeout,
        }
        if auth is not None:
            client_options["auth"] = auth
        base_factory = (
            _bounded_httpx_client_factory(max_response_bytes)
            if max_response_bytes is not None
            else _default_httpx_client_factory()
        )
        if base_factory is not None:
            client_options["httpx_client_factory"] = _wrap_httpx_factory_for_teardown(base_factory, self)
        self.streams_context = streamablehttp_client(**client_options)

        # Unwind already-entered contexts if any handshake step fails.
        try:
            read_stream, write_stream, _ = await self.streams_context.__aenter__()
            self.session_context = ClientSession(read_stream, write_stream)
            self.session = await self.session_context.__aenter__()
            await self.session.initialize()
            logger.debug("Listing tools...")
            tools_data = await list_all_tools(self.session)
        except BaseException:
            await self.cleanup_contexts()
            raise
        logger.debug(f"Found {len(tools_data)} tools: {[tool.name for tool in tools_data]}")

        tools = []
        for tool in tools_data:
            input_schema = tool.inputSchema if hasattr(tool, 'inputSchema') else None
            tools.append(HTTPStreamMCPTool(
                name=tool.name,
                description=tool.description if hasattr(tool, 'description') else f"Call the {tool.name} tool",
                session=self.session,
                input_schema=input_schema,
                timeout=timeout,
                annotations=getattr(tool, 'annotations', None),
            ))
        return tools

    async def run_lifecycle(
        self,
        ready_future,
        base_url: str,
        timeout: float,
        options: Dict[str, Any],
        max_response_bytes: Optional[int],
    ):
        close_event = asyncio.Event()
        self.close_event = close_event
        try:
            try:
                tools = await self.open_session(base_url, timeout, options, max_response_bytes)
            except BaseException as exc:
                if not ready_future.done():
                    ready_future.set_exception(exc)
                return
            if not ready_future.done():
                ready_future.set_result(tools)
            if not self.closed:
                await close_event.wait()
        finally:
            self.closed = True
            self.close_event = None
            await self.cleanup_contexts()

    def signal_close(self, loop):
        close_event = self.close_event
        if close_event is not None and loop is not None and not loop.is_closed():
            if get_running_loop_or_none() is loop:
                close_event.set()
            else:
                loop.call_soon_threadsafe(close_event.set)

    async def aclose(self):
        lifecycle_future = self.lifecycle_future
        loop = self.loop
        if (
            lifecycle_future is not None
            and not lifecycle_future.done()
            and loop is not None
            and not loop.is_closed()
        ):
            self.closed = True
            self.signal_close(loop)
            if loop.is_running():
                try:
                    await asyncio.shield(asyncio.wrap_future(lifecycle_future))
                except asyncio.CancelledError:
                    if not lifecycle_future.cancelled():
                        raise
            return
        if self.closed:
            return
        self.closed = True
        await self.cleanup_contexts()

    def _force_cleanup(self):
        if self.closed:
            return
        loop = self.loop
        future = self.close_future
        if not sys.is_finalizing() and future is not None and not future.done() and loop is not None and not loop.is_closed() and loop.is_running():
            return
        if not sys.is_finalizing() and loop is not None and not loop.is_closed():
            lifecycle = self.lifecycle_future
            try:
                if lifecycle is not None and not lifecycle.done():
                    self.signal_close(loop)
                elif loop.is_running() and (self.session_context is not None or self.streams_context is not None):
                    asyncio.run_coroutine_threadsafe(self.cleanup_contexts(), loop)
            except Exception:
                logger.debug("HTTP-stream MCP: forced cleanup scheduling failed", exc_info=True)
        self.closed = True


class HTTPStreamMCPClient:
    """A client for connecting to an MCP server over HTTP Stream transport."""
    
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
        owner = _HTTPStreamSessionOwner()
        self._owner = owner
        self.tools = []
        self.transport = None
        
        # Set up logging
        if debug:
            logger.setLevel(10)  # DEBUG
        else:
            # Set to WARNING by default to hide INFO messages
            logger.setLevel(30)  # WARNING

        # Weakref finalizer ensures GC triggers teardown without holding client refs.
        self._finalizer = weakref.finalize(self, owner._force_cleanup)
        _active_clients.add(self)
        _register_cleanup()
        
        self._initialize()

    def _get_owner(self) -> _HTTPStreamSessionOwner:
        owner = self.__dict__.get("_owner")
        if owner is None:
            owner = _HTTPStreamSessionOwner()
            self.__dict__["_owner"] = owner
        return owner

    @property
    def _loop(self):
        return self._get_owner().loop

    @_loop.setter
    def _loop(self, value):
        self._get_owner().loop = value

    @property
    def _closed(self):
        return self._get_owner().closed

    @_closed.setter
    def _closed(self, value):
        self._get_owner().closed = value

    @property
    def session(self):
        return self._get_owner().session

    @session.setter
    def session(self, value):
        self._get_owner().session = value

    @property
    def _session_context(self):
        return self._get_owner().session_context

    @_session_context.setter
    def _session_context(self, value):
        self._get_owner().session_context = value

    @property
    def _streams_context(self):
        return self._get_owner().streams_context

    @_streams_context.setter
    def _streams_context(self, value):
        self._get_owner().streams_context = value

    @property
    def _lifecycle_future(self):
        return self._get_owner().lifecycle_future

    @_lifecycle_future.setter
    def _lifecycle_future(self, value):
        self._get_owner().lifecycle_future = value

    @property
    def _close_event(self):
        return self._get_owner().close_event

    @_close_event.setter
    def _close_event(self, value):
        self._get_owner().close_event = value

    @property
    def _close_future(self):
        return self._get_owner().close_future

    @_close_future.setter
    def _close_future(self, value):
        self._get_owner().close_future = value

    @property
    def _close_task(self):
        return self._get_owner().close_task

    @_close_task.setter
    def _close_task(self, value):
        self._get_owner().close_task = value
        
    def _initialize(self):
        """Initialize the connection and tools."""
        owner = self._get_owner()
        loop = get_event_loop()
        owner.loop = loop
        self.loop_thread = None
        if not loop.is_running():
            def run_event_loop():
                asyncio.set_event_loop(loop)
                loop.run_forever()

            self.loop_thread = threading.Thread(target=run_event_loop, daemon=True)
            self.loop_thread.start()

        # Pass standalone owner instead of bound self._run_lifecycle so the task never retains self.
        ready_future = concurrent.futures.Future()
        lifecycle_future = asyncio.run_coroutine_threadsafe(
            owner.run_lifecycle(
                ready_future,
                self.base_url,
                self.timeout,
                self.options,
                self.max_response_bytes,
            ),
            loop,
        )
        owner.lifecycle_future = lifecycle_future
        try:
            self.tools = wait_for_mcp_startup(ready_future, self.timeout)
        except BaseException:
            if ready_future.cancelled() or not ready_future.done():
                lifecycle_future.cancel()
            elif ready_future.exception() is None:
                self.close(wait=False)
            raise
    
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
        await self._get_owner().cleanup_contexts()

    def _signal_lifecycle_close(self, loop):
        self._get_owner().signal_close(loop)

    async def aclose(self):
        """Async cleanup method to close all resources."""
        await self._get_owner().aclose()
    
    _CLOSE_WAIT_TIMEOUT = 5

    def _on_close_task_done(self, done_task, future):
        if getattr(self, "_close_task", None) is done_task: self._close_task = None
        if getattr(self, "_close_future", None) is future: self._close_future = None
        if done_task.cancelled():
            future.cancel()
            return
        exc = done_task.exception()
        if exc is not None:
            logger.debug("HTTP-stream MCP: async close task failed", exc_info=exc)
            if not future.done(): future.set_exception(exc)
        elif not future.done():
            future.set_result(done_task.result())

    def _pending_teardown_future(self):
        pending = getattr(self, "_close_future", None)
        if pending is None or pending.done():
            lifecycle = getattr(self, "_lifecycle_future", None)
            pending = lifecycle if (self._closed and lifecycle is not None and not lifecycle.done()) else None
        return pending if (pending is not None and not pending.done()) else None

    @property
    def teardown_pending(self) -> bool:
        return self._pending_teardown_future() is not None

    def wait_teardown(self, timeout: Optional[float] = None) -> bool:
        """Wait bounded time for an in-flight teardown on the owner loop; return True when done."""
        wait_timeout = self._CLOSE_WAIT_TIMEOUT if timeout is None else timeout
        if (
            isinstance(wait_timeout, bool)
            or not isinstance(wait_timeout, (int, float))
            or not math.isfinite(wait_timeout)
            or wait_timeout < 0
            or wait_timeout > threading.TIMEOUT_MAX
        ):
            raise ValueError(f"Unsupported teardown timeout: {wait_timeout!r}")
        pending = self._pending_teardown_future()
        if pending is None:
            return True
        loop = getattr(self, "_loop", None)
        if loop is None or loop.is_closed() or not loop.is_running() or get_running_loop_or_none() is not None:
            return False
        try:
            pending.result(timeout=wait_timeout)
        except (TimeoutError, concurrent.futures.TimeoutError):
            return False
        except Exception:
            if not pending.done():
                raise
            return not self.teardown_pending
        return not self.teardown_pending

    def _wait_close_future(self, future):
        try:
            future.result(timeout=self._CLOSE_WAIT_TIMEOUT)
        except (TimeoutError, concurrent.futures.TimeoutError):
            logger.debug("HTTP-stream MCP: synchronous close timed out; cleanup continues on owner loop")

    def close(self, wait: bool = True):
        """Synchronous cleanup. ``wait=False`` only schedules it (finalizers)."""
        if sys.is_finalizing():
            self._closed = True
            return

        coro = None
        try:
            loop = getattr(self, "_loop", None)
            pending = getattr(self, "_close_future", None)
            if pending is None or pending.done():
                lifecycle = getattr(self, "_lifecycle_future", None)
                pending = lifecycle if (self._closed and lifecycle is not None and not lifecycle.done()) else None
            if pending is not None and not pending.done():
                if loop is not None and not loop.is_closed():
                    if wait and get_running_loop_or_none() is None and loop.is_running():
                        self._wait_close_future(pending)
                    return
                self._force_cleanup()
                return
            if self._closed:
                return
            if loop is None:
                self._closed = True
                return
            if not loop.is_closed():
                running_loop = get_running_loop_or_none()
                if running_loop is loop:
                    coro = self.aclose()
                    task = self._close_task = loop.create_task(coro)
                    coro = None
                    future = self._close_future = concurrent.futures.Future()
                    task.add_done_callback(lambda t, f=future: self._on_close_task_done(t, f))
                    return
                if not loop.is_running():
                    lifecycle = getattr(self, "_lifecycle_future", None)
                    if lifecycle is not None and not lifecycle.done():
                        self._closed = True
                        self._signal_lifecycle_close(loop)
                        return
                    if wait and running_loop is None:
                        self._closed = True
                        return
                # Schedule cleanup without blocking - add callback for fallback
                coro = self.aclose()
                future = asyncio.run_coroutine_threadsafe(coro, loop)
                coro = None
                self._close_future = future
                
                # Add a completion callback for fallback cleanup if async fails
                def _cleanup_callback(fut):
                    if getattr(self, "_close_future", None) is fut:
                        self._close_future = None
                    if fut.cancelled():
                        return
                    try:
                        fut.result()  # This will raise if aclose() failed
                    except Exception:
                        # If async cleanup failed, try force cleanup
                        try:
                            self._force_cleanup()
                        except Exception:
                            pass
                
                future.add_done_callback(_cleanup_callback)
                if wait and running_loop is None:
                    self._wait_close_future(future)
            else:
                # Event loop is closed, use force cleanup immediately
                self._force_cleanup()
        except Exception:
            if coro is not None:
                coro.close()
            logger.debug("HTTP-stream MCP: synchronous close failed", exc_info=True)
            self._force_cleanup()
    
    def _force_cleanup(self):
        """Force cleanup of resources (for __del__ / process-exit paths)."""
        owner = self.__dict__.get("_owner")
        if owner is not None:
            owner._force_cleanup()

    def __del__(self):
        """Cleanup when object is garbage collected."""
        try:
            owner = self.__dict__.get("_owner")
            if owner is not None and not owner.closed:
                owner._force_cleanup()
        except Exception:
            # Never raise exceptions in __del__
            pass
