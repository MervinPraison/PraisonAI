"""
MCP Schema Utilities.

This module provides shared schema manipulation utilities for MCP transports.
These utilities ensure compatibility with OpenAI's function calling format
and other LLM providers.

DRY: This module centralizes schema fixing logic that was previously
duplicated across mcp.py, mcp_sse.py, mcp_http_stream.py, and mcp_websocket.py.
"""

import inspect
import json
import keyword
import threading
import weakref
from typing import Any, Dict, Optional


def fix_array_schemas(schema: Any) -> Any:
    """
    Fix array schemas by adding missing 'items' attribute required by OpenAI.

    Thin wrapper around the single canonical ``fix_array_schemas`` helper in
    ``praisonaiagents.llm.schema_utils``. Kept here for backward compatibility
    with the MCP transports (``mcp_sse``, ``mcp_http_stream``, ``mcp_websocket``)
    that import this symbol directly.

    Args:
        schema: The schema dictionary to fix

    Returns:
        dict: The fixed schema with 'items' added to array types

    Example:
        >>> schema = {"type": "array"}
        >>> fixed = fix_array_schemas(schema)
        >>> fixed
        {'type': 'array', 'items': {'type': 'string'}}
    """
    from ..llm.schema_utils import fix_array_schemas as _fix_array_schemas
    return _fix_array_schemas(schema)


def build_openai_tool_dict(name: str, description: str, input_schema: Any) -> Dict[str, Any]:
    """
    Build an OpenAI function-calling tool dict for an MCP tool.

    DRY: This centralizes the OpenAI tool-dict construction (including the
    ``__praisonai_deferrable__`` marker) that was previously duplicated across
    ``mcp_sse``, ``mcp_http_stream``, and ``mcp_websocket``.

    Args:
        name: The tool name
        description: The tool description
        input_schema: JSON Schema for the tool input

    Returns:
        dict: OpenAI function-calling tool dict with array schemas fixed and
        the MCP deferrable marker set.
    """
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": fix_array_schemas(input_schema),
        },
        "__praisonai_deferrable__": True,  # Mark MCP tools as deferrable for tool search
    }


_JSON_TYPE_ANNOTATIONS = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
    "array": list,
    "object": dict,
}


def build_tool_signature(input_schema: Optional[Dict[str, Any]]) -> inspect.Signature:
    """
    Build the Python signature of an MCP tool wrapper from its input schema.

    DRY: shared by the stdio, SSE, HTTP-stream, and WebSocket tool wrappers.

    MCP input schemas are JSON Schema, so a property name need not be a valid
    Python parameter name (``from``, ``class``, ``max-results``), and required
    properties may follow optional ones. ``inspect.Parameter`` rejects both,
    which would otherwise abort the whole server connection. Representable
    properties become named parameters, required ones first; the others are
    accepted through a trailing ``**kwargs``, so callers still pass them by
    their original names. The signature is for introspection only: the schema
    sent to the LLM is built from ``input_schema`` itself.

    Args:
        input_schema: JSON Schema for the tool input

    Returns:
        inspect.Signature: Signature describing the tool's arguments
    """
    schema = input_schema if isinstance(input_schema, dict) else {}
    properties = schema.get("properties")
    if not isinstance(properties, dict):
        return inspect.Signature([])
    required = schema.get("required") or []

    required_params = []
    optional_params = []
    has_unnamed = False
    for name, prop_schema in properties.items():
        if not isinstance(name, str) or not name.isidentifier() or keyword.iskeyword(name):
            has_unnamed = True
            continue
        prop_type = prop_schema.get("type", "string") if isinstance(prop_schema, dict) else "string"
        annotation = _JSON_TYPE_ANNOTATIONS.get(prop_type, Any) if isinstance(prop_type, str) else Any
        is_required = name in required
        param = inspect.Parameter(
            name=name,
            kind=inspect.Parameter.POSITIONAL_OR_KEYWORD,
            default=inspect.Parameter.empty if is_required else None,
            annotation=annotation,
        )
        (required_params if is_required else optional_params).append(param)

    params = required_params + optional_params
    if has_unnamed:
        taken = {param.name for param in params}
        var_keyword = "kwargs"
        while var_keyword in taken:
            var_keyword = f"_{var_keyword}"
        params.append(inspect.Parameter(var_keyword, inspect.Parameter.VAR_KEYWORD))
    return inspect.Signature(params)


class ThreadLocalEventLoop:
    """
    Thread-local event loop storage for MCP transports.
    
    This class provides thread-safe event loop management, ensuring that
    multiple MCP instances don't share the same event loop, which could
    cause race conditions.
    
    Usage:
        event_loop_manager = ThreadLocalEventLoop()
        loop = event_loop_manager.get_loop()
        # Use loop for async operations
        event_loop_manager.cleanup()
    """
    
    def __init__(self):
        """Initialize thread-local storage."""
        self._local = threading.local()
        self._lock = threading.Lock()
    
    def get_loop(self):
        """
        Get or create an event loop for the current thread.
        
        Returns:
            asyncio.AbstractEventLoop: Event loop for current thread
        """
        import asyncio
        
        # Check if we have a loop for this thread
        loop = getattr(self._local, 'loop', None)
        
        if loop is None or loop.is_closed():
            with self._lock:
                # Double-check after acquiring lock
                loop = getattr(self._local, 'loop', None)
                if loop is None or loop.is_closed():
                    loop = asyncio.new_event_loop()
                    self._local.loop = loop
        
        return loop
    
    def set_loop(self, loop):
        """
        Set the event loop for the current thread.
        
        Args:
            loop: The event loop to set
        """
        self._local.loop = loop
    
    def cleanup(self):
        """Clean up the event loop for the current thread."""
        loop = getattr(self._local, 'loop', None)
        if loop is not None and not loop.is_closed():
            try:
                loop.close()
            except Exception:
                pass
        self._local.loop = None


# Singleton instance for backward compatibility with existing code
# that uses get_event_loop() function pattern
_default_event_loop_manager = ThreadLocalEventLoop()


def get_thread_local_event_loop():
    """
    Get or create a thread-local event loop.
    
    This is a drop-in replacement for the global get_event_loop() functions
    in the transport modules, providing thread safety.
    
    Returns:
        asyncio.AbstractEventLoop: Event loop for current thread
    """
    return _default_event_loop_manager.get_loop()


def get_running_loop_or_none():
    """
    Return the event loop running in the current thread, or ``None``.

    The SSE, HTTP-stream, and WebSocket tool wrappers are created inside their
    client's ``_async_initialize`` coroutine, so this captures the loop that
    owns the MCP session. Their synchronous ``__call__`` must schedule work on
    that loop: callers such as the agent's tool executor run in other threads,
    where the thread-local loop exists but is not running.

    Returns:
        asyncio.AbstractEventLoop or None: The running loop, if any
    """
    import asyncio

    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        return None


def remote_tool_error(tool_name: str, exc: BaseException, timeout: Optional[float]) -> Dict[str, Any]:
    """
    Build the structured error dict for a failed SSE/HTTP-stream/WebSocket tool call.

    Mirrors the stdio transport (``{"error": ..., "mcp_error": True}``, plus
    ``"timeout": True`` for timeouts) so the agent's retry policy, circuit
    breaker and ON_RETRY hook treat remote MCP failures like native tool
    failures instead of a successful ``"Error: ..."`` string. The exception
    type is kept in the message so the shared classifier can tell a
    ``ReadTimeout``/``ConnectError`` from a permanent failure.
    """
    import asyncio
    import concurrent.futures

    if isinstance(exc, (TimeoutError, asyncio.TimeoutError, concurrent.futures.TimeoutError)) and not str(exc):
        return {
            "error": f"MCP tool call timed out after {timeout} seconds",
            "timeout": True,
            "mcp_error": True,
        }
    detail = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
    return {"error": f"MCP tool '{tool_name}' failed: {detail}", "mcp_error": True}


def _block_text(block: Any) -> str:
    """Text for one content block; binary blocks become a short marker so base64 never reaches the prompt."""
    if hasattr(block, "text"):
        return block.text
    resource = getattr(block, "resource", None)
    if resource is not None:
        return getattr(resource, "text", None) or f"[resource: {getattr(resource, 'uri', '')}]"
    kind = getattr(block, "type", "content")
    if kind == "resource_link":
        return f"[resource_link: {getattr(block, 'uri', '')}]"
    return f"[{kind}: {getattr(block, 'mimeType', None) or 'unknown'}]"


def tool_result_text(result: Any) -> str:
    """Text of every content block of an MCP ``CallToolResult``, one block per line.

    A tool may return several blocks (one per file, per search hit, ...); all of
    them reach the agent. Images, audio and other binary blocks become a marker.
    """
    content = getattr(result, "content", None) or []
    structured = getattr(result, "structuredContent", None)
    if not content and structured is None:
        return "" if getattr(result, "isError", False) else str(result)

    text = "\n".join(_block_text(block) for block in content)
    # An image marker or a resource link alone can hide the tool's actual
    # answer. Avoid duplicating JSON when the server also rendered it as text.
    if structured is not None and not any(
        (getattr(block, "text", None) or getattr(getattr(block, "resource", None), "text", None) or "").strip()
        for block in content
    ):
        return "\n".join(part for part in (text.strip(), json.dumps(structured, default=str)) if part)
    return text


def tool_result_output(tool_name: str, result: Any) -> Any:
    """What a tool call hands the agent: the result text, or the structured error dict when ``isError`` is set."""
    text = tool_result_text(result)
    if getattr(result, "isError", False):
        return {"error": text.strip() or f"MCP tool '{tool_name}' reported an error (isError=True)", "mcp_error": True}
    return text


def _iter_exception_causes(exc: BaseException):
    """Yield ``exc`` and any wrapped causes/sub-exceptions without cycling."""
    stack: list[BaseException] = [exc]
    seen: set[int] = set()
    while stack:
        current = stack.pop()
        obj_id = id(current)
        if obj_id in seen:
            continue
        seen.add(obj_id)
        yield current
        sub_exceptions = getattr(current, "exceptions", None)
        if isinstance(sub_exceptions, (tuple, list)):
            for sub in reversed(sub_exceptions):
                if isinstance(sub, BaseException):
                    stack.append(sub)
        for next_exc in (current.__cause__, current.__context__):
            if isinstance(next_exc, BaseException):
                stack.append(next_exc)


def _is_mcp_session_terminated(exc: BaseException) -> bool:
    """True when ``exc`` is an MCP 404 / 'Session terminated' rejection."""
    try:
        from mcp.shared.exceptions import McpError
        if isinstance(exc, McpError):
            msg = getattr(getattr(exc, "error", None), "message", None) or str(exc)
            if isinstance(msg, str) and "session terminated" in msg.lower():
                return True
    except ImportError:
        pass
    try:
        import httpx
        if isinstance(exc, httpx.HTTPStatusError):
            response = getattr(exc, "response", None)
            if getattr(response, "status_code", None) == 404:
                return True
    except ImportError:
        pass
    return False


def is_session_lost(exc: BaseException) -> bool:
    """True when ``exc`` indicates the MCP transport/session is gone."""
    anyio_types: tuple[type[BaseException], ...] = ()
    try:
        import anyio
        anyio_types = (
            anyio.ClosedResourceError,
            anyio.BrokenResourceError,
            anyio.EndOfStream,
        )
    except ImportError:
        pass

    mcp_error_cls = None
    connection_closed_code = None
    try:
        from mcp.shared.exceptions import McpError
        from mcp.types import CONNECTION_CLOSED
        mcp_error_cls = McpError
        connection_closed_code = CONNECTION_CLOSED
    except ImportError:
        pass

    for candidate in _iter_exception_causes(exc):
        if anyio_types and isinstance(candidate, anyio_types):
            return True
        if isinstance(candidate, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, EOFError, ConnectionError)):
            return True
        if _is_mcp_session_terminated(candidate):
            return True
        if (
            mcp_error_cls is not None
            and isinstance(candidate, mcp_error_cls)
            and getattr(getattr(candidate, "error", None), "code", None) == connection_closed_code
        ):
            return True
    return False


def was_never_accepted(exc: BaseException) -> bool:
    """True only when ``exc`` proves the server never accepted/executed the call.

    - HTTP 404 / ``McpError('Session terminated')``: rejected before dispatch.
    - ``anyio.ClosedResourceError``: client transport stream was already closed
      before the request could be sent.

    Mid-flight drops (``BrokenResourceError``, ``EndOfStream``,
    ``ConnectionResetError``, ``McpError(CONNECTION_CLOSED)``) return False so
    the client still reconnects for later calls without replaying a call that
    may already have run on the server.
    """
    closed_resource_cls = None
    try:
        import anyio
        closed_resource_cls = anyio.ClosedResourceError
    except ImportError:
        pass

    for candidate in _iter_exception_causes(exc):
        if _is_mcp_session_terminated(candidate):
            return True
        if closed_resource_cls is not None and isinstance(candidate, closed_resource_cls):
            return True
    return False


def rebind_remote_tools(tools: Any, new_session: Any, new_loop: Any, tools_data: Any = None) -> None:
    """Update ``session`` and ``_loop`` in-place on existing RemoteMCPTool wrappers by name."""
    fresh_by_name = {getattr(t, "name", None): t for t in (tools_data or ())}
    for tool in tools or ():
        tool.session = new_session
        tool._loop = new_loop
        fresh = fresh_by_name.get(getattr(tool, "name", None))
        if fresh is not None:
            if getattr(fresh, "description", None):
                tool.description = fresh.description
                tool.__doc__ = fresh.description
            schema = getattr(fresh, "inputSchema", None)
            if schema is not None:
                tool.input_schema = schema
                tool.__signature__ = build_tool_signature(schema)
            if hasattr(fresh, "annotations"):
                tool.annotations = getattr(fresh, "annotations", None)


class RemoteMCPTool:
    """
    Callable wrapper for one tool of a remote MCP server.

    Base of the SSE, HTTP-stream and WebSocket wrappers. Each subclass names
    its transport's logger in ``_logger`` and, in ``_fallback_loop``, the loop
    to use for a wrapper that was not created on the session's loop.
    """

    # The server this tool runs on, for the network egress policy of the calling agent.
    # Not annotated: get_type_hints() of a tool would give the type to an argument of this name.
    server_url = None  # type: Optional[str]

    def __init__(self, name: str, description: str, session: Any, input_schema: Optional[Dict[str, Any]] = None, timeout: int = 60, client: Any = None):
        """Store the tool metadata, build its call signature, and remember the session's event loop."""
        self.name = name
        self.__name__ = name  # Required for Agent to recognize it as a tool
        self.__qualname__ = name  # Required for Agent to recognize it as a tool
        self.__doc__ = description  # Required for Agent to recognize it as a tool
        self.description = description
        self.session = session
        self.input_schema = input_schema or {}
        self.timeout = timeout
        self.__signature__ = build_tool_signature(input_schema)
        # The client creates this wrapper on the loop that owns ``session``
        self._loop = get_running_loop_or_none()
        # Weak reference so the client can be garbage-collected when unreferenced.
        self._client_ref = weakref.ref(client) if client is not None else None

    @classmethod
    def from_listed(cls, tool: Any, session: Any, timeout: int, *, server_url: Optional[str] = None, client: Any = None, **extra: Any):
        """Wrap one entry of the tool list of the server at *server_url*, with the hints the server gave for it."""
        wrapped = cls(
            name=tool.name,
            description=tool.description if hasattr(tool, 'description') else f"Call the {tool.name} tool",
            session=session,
            input_schema=getattr(tool, 'inputSchema', None),
            timeout=timeout,
            **extra,
        )
        wrapped.annotations = getattr(tool, 'annotations', None)
        wrapped.server_url = server_url
        if client is not None:
            wrapped._client_ref = weakref.ref(client)
        return wrapped

    def _call_on_session(self, kwargs: Dict[str, Any]) -> Any:
        """Dispatch ``_call_session`` onto the session's running event loop."""
        import asyncio

        # Run on the session's loop; the caller's thread-local loop is not running
        loop = self._loop or self._fallback_loop()
        # Waiting on our own loop would time out and leave the tool queued
        # to run after the caller has already received a failure.
        if loop is get_running_loop_or_none():
            raise RuntimeError("Cannot block the MCP session loop; call this tool via asyncio.to_thread")
        if not loop.is_running():
            raise RuntimeError("MCP session loop is not running")

        abandoned = threading.Event()
        call = self._call_session(kwargs, abandoned)
        try:
            future = asyncio.run_coroutine_threadsafe(call, loop)
        except RuntimeError:
            # The loop can close between the check and submission.
            call.close()
            raise
        try:
            return future.result(timeout=self.timeout)
        except Exception:
            # The scheduled work may start before asyncio handles future.cancel().
            abandoned.set()
            future.cancel()
            raise

    def __call__(self, **kwargs):
        """Synchronous wrapper for the async call.

        Raises ``EgressBlockedError`` if the calling agent's network egress
        policy refuses the server's host.
        """
        if self.server_url:
            # Checked here: the session's loop runs in another thread, without the policy
            from urllib.parse import urlsplit
            from ..tools.url_safety import EgressBlockedError, check_egress_host, egress_policy_active
            if egress_policy_active():
                try:
                    host = urlsplit(self.server_url).hostname
                except ValueError:  # its text repeats parts of the URL, so it is not passed on
                    host = None
                if not host:
                    raise EgressBlockedError(
                        f"Host of the MCP server of '{self.name}' is unknown, so the egress policy cannot check it.")
                check_egress_host(host, purpose="mcp")

        self._logger.debug(f"Tool {self.name} called with args: {kwargs}")

        client = self._client_ref() if self._client_ref is not None else None
        generation = getattr(client, "generation", 0) if client is not None else 0
        try:
            return self._call_on_session(kwargs)
        except Exception as e:
            if not isinstance(e, RuntimeError) or "MCP session loop" not in str(e):
                self._logger.error(f"Error calling tool {self.name}: {e!r}")
            if client is None or not hasattr(client, "reconnect") or not is_session_lost(e):
                return remote_tool_error(self.name, e, self.timeout)
            if not client.reconnect(generation):
                return remote_tool_error(self.name, e, self.timeout)
            if not was_never_accepted(e):
                return remote_tool_error(self.name, e, self.timeout)
            try:
                return self._call_on_session(kwargs)
            except Exception as retry_err:
                self._logger.error(f"Error calling tool {self.name} after reconnect: {retry_err!r}")
                return remote_tool_error(self.name, retry_err, self.timeout)

    async def _async_call(self, **kwargs):
        """Call the tool with the provided arguments."""
        return await self._call_session(kwargs)

    async def _call_session(self, arguments, abandoned=None):
        self._logger.debug(f"Async calling tool {self.name} with args: {arguments}")
        try:
            from ..streaming.events import mcp_progress_callback
            progress_callback = mcp_progress_callback(self.name)
            if abandoned is not None and abandoned.is_set():
                from asyncio import CancelledError
                raise CancelledError()
            if progress_callback is None:
                result = await self.session.call_tool(self.name, arguments)
            else:
                result = await self.session.call_tool(
                    self.name, arguments, progress_callback=progress_callback
                )
            return tool_result_output(self.name, result)
        except Exception as e:
            self._logger.error(f"Error in _async_call for {self.name}: {e}")
            raise

    def to_openai_tool(self) -> Dict[str, Any]:
        """Convert the tool to OpenAI format."""
        return build_openai_tool_dict(self.name, self.description, self.input_schema)
