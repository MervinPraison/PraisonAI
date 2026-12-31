"""
StreamEvent protocol for PraisonAI streaming.

This module defines the minimal streaming event protocol that both OpenAI SDK
and LiteLLM streaming paths map their native chunks/events into.

Design principles:
- Zero overhead when not used (lazy imports, no global state)
- Multi-agent safe (per-agent callbacks, no shared mutable state)
- Async-safe (separate sync/async callback interfaces)
- Provider-agnostic (same events for OpenAI, LiteLLM, etc.)
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Awaitable, Callable, Dict, List, Optional, Protocol
import time
import logging

logger = logging.getLogger(__name__)


class StreamEventType(Enum):
    """Types of streaming events emitted during LLM response streaming."""
    
    REQUEST_START = "request_start"      # Before API call is made
    HEADERS_RECEIVED = "headers_received"  # When HTTP 200 headers arrive
    FIRST_TOKEN = "first_token"          # First content delta received (TTFT marker)
    DELTA_TEXT = "delta_text"            # Text content delta
    DELTA_TOOL_CALL = "delta_tool_call"  # Tool call delta (function name, args chunk)
    TOOL_CALL_END = "tool_call_end"      # Tool call complete (stream end marker)
    TOOL_CALL_START = "tool_call_start"  # Tool execution starting (complete parsed args)
    TOOL_PROGRESS = "tool_progress"      # Incremental progress/output while a tool is running
    TOOL_CALL_RESULT = "tool_call_result"  # Tool execution completed (with result)
    TODO_UPDATED = "todo_updated"        # Todo list mutated (full ordered list in metadata["todos"])
    LAST_TOKEN = "last_token"            # Final content delta
    STREAM_END = "stream_end"            # Stream completed successfully
    ERROR = "error"                      # Error during streaming
    STREAM_UNAVAILABLE = "stream_unavailable"  # Streaming not available in current configuration
    RETRY = "retry"                      # Backing off before retrying a failed request (rate limit/transient)
    MODEL_FALLBACK = "model_fallback"    # Primary model unavailable; switched to a backup (Issue #3820)


@dataclass
class StreamEvent:
    """
    A single streaming event emitted during LLM response streaming.
    
    Attributes:
        type: The type of event (see StreamEventType)
        timestamp: High-precision timestamp (time.perf_counter())
        content: Text content for DELTA_TEXT events
        tool_call: Tool call data for DELTA_TOOL_CALL events
        metadata: Additional event-specific metadata
        error: Error message for ERROR events
        is_reasoning: Whether this content is reasoning/thinking (default False)
        agent_id: Optional agent identifier for multi-agent scenarios
        session_id: Optional session identifier for tracking
        run_id: Optional run identifier for correlation
    """
    type: StreamEventType
    timestamp: float = field(default_factory=time.perf_counter)
    content: Optional[str] = None
    tool_call: Optional[Dict[str, Any]] = None
    metadata: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    is_reasoning: bool = False
    agent_id: Optional[str] = None
    session_id: Optional[str] = None
    run_id: Optional[str] = None
    
    def __repr__(self) -> str:
        parts = [f"StreamEvent({self.type.value}"]
        if self.content:
            preview = self.content[:20] + "..." if len(self.content) > 20 else self.content
            parts.append(f", content={preview!r}")
        if self.tool_call:
            parts.append(f", tool_call={self.tool_call.get('name', 'unknown')}")
        if self.error:
            parts.append(f", error={self.error!r}")
        parts.append(")")
        return "".join(parts)


class StreamCallback(Protocol):
    """Protocol for synchronous stream event callbacks."""
    
    def __call__(self, event: StreamEvent) -> None:
        """Called when a stream event is emitted."""
        ...


class AsyncStreamCallback(Protocol):
    """Protocol for asynchronous stream event callbacks."""
    
    async def __call__(self, event: StreamEvent) -> None:
        """Called when a stream event is emitted (async)."""
        ...


@dataclass
class StreamMetrics:
    """
    Timing metrics for a streaming response.
    
    Tracks key timestamps to measure:
    - TTFT (Time To First Token): How long until first token arrives
    - Stream Duration: How long the token streaming takes
    - Total Time: End-to-end request time
    
    All times are in seconds, measured with time.perf_counter() for precision.
    """
    request_start: float = 0.0
    headers_received: float = 0.0
    first_token: float = 0.0
    last_token: float = 0.0
    stream_end: float = 0.0
    token_count: int = 0
    
    @property
    def ttft(self) -> float:
        """Time To First Token in seconds (first_token - request_start)."""
        if self.first_token and self.request_start:
            return self.first_token - self.request_start
        return 0.0
    
    @property
    def stream_duration(self) -> float:
        """Duration of token streaming in seconds (last_token - first_token)."""
        if self.last_token and self.first_token:
            return self.last_token - self.first_token
        return 0.0
    
    @property
    def total_time(self) -> float:
        """Total request time in seconds (stream_end - request_start)."""
        if self.stream_end and self.request_start:
            return self.stream_end - self.request_start
        return 0.0
    
    @property
    def tokens_per_second(self) -> float:
        """Token generation rate (tokens / stream_duration)."""
        if self.stream_duration > 0 and self.token_count > 0:
            return self.token_count / self.stream_duration
        return 0.0
    
    def update_from_event(self, event: StreamEvent) -> None:
        """Update metrics from a StreamEvent."""
        if event.type == StreamEventType.REQUEST_START:
            self.request_start = event.timestamp
        elif event.type == StreamEventType.HEADERS_RECEIVED:
            self.headers_received = event.timestamp
        elif event.type == StreamEventType.FIRST_TOKEN:
            self.first_token = event.timestamp
            self.token_count = 1
        elif event.type == StreamEventType.DELTA_TEXT:
            self.token_count += 1
        elif event.type == StreamEventType.LAST_TOKEN:
            self.last_token = event.timestamp
        elif event.type == StreamEventType.STREAM_END:
            self.stream_end = event.timestamp
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert metrics to dictionary for logging/display."""
        return {
            "ttft_ms": round(self.ttft * 1000, 1),
            "stream_duration_ms": round(self.stream_duration * 1000, 1),
            "total_time_ms": round(self.total_time * 1000, 1),
            "token_count": self.token_count,
            "tokens_per_second": round(self.tokens_per_second, 1),
        }
    
    def format_summary(self) -> str:
        """Format metrics as a human-readable summary string."""
        return (
            f"TTFT: {self.ttft*1000:.0f}ms | "
            f"Stream: {self.stream_duration*1000:.0f}ms | "
            f"Total: {self.total_time*1000:.0f}ms | "
            f"Tokens: {self.token_count} ({self.tokens_per_second:.1f}/s)"
        )


class StreamEventEmitter:
    """
    Manages stream event callbacks for an agent or streaming session.
    
    Thread-safe and multi-agent safe - each agent has its own emitter instance.
    Supports both sync and async callbacks.
    
    Usage:
        emitter = StreamEventEmitter()
        emitter.add_callback(my_callback)
        
        # During streaming:
        emitter.emit(StreamEvent(type=StreamEventType.DELTA_TEXT, content="Hello"))
    """
    
    def __init__(self) -> None:
        self._callbacks: List[StreamCallback] = []
        self._async_callbacks: List[AsyncStreamCallback] = []
        self._metrics: Optional[StreamMetrics] = None
        self._collect_metrics: bool = False
    
    def add_callback(self, callback: StreamCallback) -> None:
        """Add a synchronous callback to receive stream events."""
        self._callbacks.append(callback)
    
    def remove_callback(self, callback: StreamCallback) -> None:
        """Remove a synchronous callback."""
        if callback in self._callbacks:
            self._callbacks.remove(callback)
    
    def add_async_callback(self, callback: AsyncStreamCallback) -> None:
        """Add an asynchronous callback to receive stream events."""
        self._async_callbacks.append(callback)
    
    def remove_async_callback(self, callback: AsyncStreamCallback) -> None:
        """Remove an asynchronous callback."""
        if callback in self._async_callbacks:
            self._async_callbacks.remove(callback)
    
    def enable_metrics(self) -> None:
        """Enable metrics collection for this streaming session."""
        self._collect_metrics = True
        self._metrics = StreamMetrics()
    
    def get_metrics(self) -> Optional[StreamMetrics]:
        """Get collected metrics (None if metrics not enabled)."""
        return self._metrics
    
    def reset_metrics(self) -> None:
        """Reset metrics for a new streaming session."""
        if self._collect_metrics:
            self._metrics = StreamMetrics()
    
    def emit(self, event: StreamEvent) -> None:
        """
        Emit a stream event to all registered callbacks.
        
        This is the synchronous emission path. For async streaming,
        use emit_async().
        """
        # Update metrics if enabled
        if self._collect_metrics and self._metrics:
            self._metrics.update_from_event(event)
        
        # Call all sync callbacks. Iterate over a snapshot so callbacks
        # registered/removed concurrently (e.g. a run-progress probe added
        # from the event loop while the agent emits from a worker thread)
        # cannot corrupt iteration or raise "list changed size".
        for callback in list(self._callbacks):
            try:
                callback(event)
            except Exception as e:
                # Log callback errors but don't let them break streaming
                logger.warning("Streaming callback failed: %s", e, exc_info=True)
    
    async def emit_async(self, event: StreamEvent) -> None:
        """
        Emit a stream event to all registered callbacks (async version).
        
        Calls both sync and async callbacks.
        """
        # Update metrics if enabled
        if self._collect_metrics and self._metrics:
            self._metrics.update_from_event(event)
        
        # Call sync callbacks (snapshot — see emit() for rationale).
        for callback in list(self._callbacks):
            try:
                callback(event)
            except Exception as e:
                # Log callback errors but don't let them break streaming
                logger.warning("Streaming sync callback failed in async context: %s", e, exc_info=True)
        
        # Call async callbacks
        for callback in list(self._async_callbacks):
            try:
                await callback(event)
            except Exception as e:
                # Log callback errors but don't let them break streaming
                logger.warning("Streaming async callback failed: %s", e, exc_info=True)
    
    @property
    def has_callbacks(self) -> bool:
        """Check if any callbacks are registered."""
        return bool(self._callbacks or self._async_callbacks)


def create_text_printer_callback(flush: bool = True) -> StreamCallback:
    """
    Create a simple callback that prints text deltas to stdout.
    
    Args:
        flush: Whether to flush stdout after each print (default True)
    
    Returns:
        A StreamCallback that prints the text of FIRST_TOKEN and DELTA_TEXT events
    """
    text_types = (StreamEventType.FIRST_TOKEN, StreamEventType.DELTA_TEXT)

    def printer(event: StreamEvent) -> None:
        if event.type in text_types and event.content and not event.is_reasoning:
            print(event.content, end="", flush=flush)
        elif event.type == StreamEventType.STREAM_END:
            print()  # Newline at end
    
    return printer


def create_metrics_callback(metrics: StreamMetrics) -> StreamCallback:
    """
    Create a callback that updates a StreamMetrics instance.
    
    Args:
        metrics: The StreamMetrics instance to update
    
    Returns:
        A StreamCallback that updates the metrics
    """
    def updater(event: StreamEvent) -> None:
        metrics.update_from_event(event)
    
    return updater


# ---------------------------------------------------------------------------
# Tool-progress channel
#
# A thread-local channel that lets a running tool push incremental progress
# (stdout/stderr lines, percentage, status text) while it executes, without
# having to change the tool's signature. The agent's tool-execution loop
# activates a sink around each tool call; the tool calls ``emit_tool_progress``
# to surface partial output. Zero overhead when no sink is active.
# ---------------------------------------------------------------------------

import contextlib as _contextlib
import contextvars as _contextvars

_tool_progress_sink: "_contextvars.ContextVar[Optional[StreamCallback]]" = (
    _contextvars.ContextVar("praisonai_tool_progress_sink", default=None)
)


def _forward_tool_progress(
    sink: Optional[StreamCallback],
    output: Optional[str],
    progress: Optional[float],
    metadata: Optional[Dict[str, Any]],
) -> bool:
    if sink is None:
        return False
    md: Dict[str, Any] = dict(metadata) if metadata else {}
    if progress is not None:
        md["progress"] = progress
    try:
        sink(StreamEvent(type=StreamEventType.TOOL_PROGRESS, content=output, metadata=md or None))
    except Exception as e:  # never break tool execution on a progress failure
        logger.debug("emit_tool_progress sink failed: %s", e)
        return False
    return True


def emit_tool_progress(
    output: Optional[str] = None,
    *,
    progress: Optional[float] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> bool:
    """Emit incremental progress from inside a running tool.

    Tools (or wrappers around long-running work) call this to surface partial
    output while they execute. If no sink is active (the common case outside an
    agent run) this is a cheap no-op that returns ``False``.

    Args:
        output: Partial text/output chunk (e.g. a line of stdout).
        progress: Optional completion fraction in the range 0.0–1.0.
        metadata: Optional structured metadata (e.g. ``{"stream": "stderr"}``).

    Returns:
        ``True`` if the progress was forwarded to an active sink, else ``False``.
    """
    return _forward_tool_progress(
        _tool_progress_sink.get(), output, progress, metadata
    )


def mcp_progress_callback(
    tool_name: str,
) -> Optional[Callable[[float, Optional[float], Optional[str]], Awaitable[None]]]:
    """Capture this tool's stream sink for MCP's transport callback."""
    sink = _tool_progress_sink.get()
    if sink is None:
        return None

    last_emit = float("-inf")

    async def report(current: float, total: Optional[float], message: Optional[str]) -> None:
        nonlocal last_emit
        now = time.monotonic()
        if now - last_emit < 0.1:
            return
        last_emit = now
        ratio = current / total if isinstance(current, (int, float)) and total else None
        _forward_tool_progress(
            sink,
            output=message,
            progress=ratio,
            metadata={"source": "mcp", "tool": tool_name, "mcp_progress": current,
                      "mcp_total": total},
        )

    return report


def emit_todo_update(
    todos: List[Dict[str, Any]],
    *,
    metadata: Optional[Dict[str, Any]] = None,
) -> bool:
    """Emit the full, ordered todo list after a mutation.

    The built-in todo tool calls this on every add/update so any subscribed
    frontend (CLI live checklist, TUI, web, Python) can render the current
    state. Reuses the same thread-local sink as ``emit_tool_progress`` (active
    around each tool call), so it is a cheap no-op when nothing is listening.

    Args:
        todos: The complete ordered list of todo dicts.
        metadata: Optional extra metadata merged into the event.

    Returns:
        ``True`` if forwarded to an active sink, else ``False``.
    """
    sink = _tool_progress_sink.get()
    if sink is None:
        return False
    md: Dict[str, Any] = dict(metadata) if metadata else {}
    md["todos"] = todos
    try:
        sink(StreamEvent(
            type=StreamEventType.TODO_UPDATED,
            metadata=md,
        ))
    except Exception as e:  # never break tool execution on a progress failure
        logger.debug("emit_todo_update sink failed: %s", e)
        return False
    return True


@_contextlib.contextmanager
def tool_progress_channel(sink: Optional[StreamCallback]):
    """Activate a progress sink for the duration of a tool call.

    The agent's tool-execution loop wraps each tool invocation with this so that
    ``emit_tool_progress`` calls made by the tool are forwarded to ``sink``.
    Passing ``None`` explicitly clears any inherited sink for the duration of the
    context, so nested no-callback execution never leaks progress into a parent
    channel.
    """
    token = _tool_progress_sink.set(sink)
    try:
        yield
    finally:
        _tool_progress_sink.reset(token)


# ``Protocol``-suffixed names (G-26, the project naming rule). The original
# names stay and are the same class, so existing imports keep working.
StreamCallbackProtocol = StreamCallback
AsyncStreamCallbackProtocol = AsyncStreamCallback
