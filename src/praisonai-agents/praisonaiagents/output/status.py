"""
Actions Output Mode for PraisonAI Agents.

Provides a filtered output mode that shows only:
1. Agent lifecycle events (start/end)
2. Tool calls (name, args, duration, status)
3. Final agent output

This module integrates with the existing display callback system
and uses the existing redaction utilities.

Usage:
    from praisonaiagents import Agent
    
    # Enable via preset
    agent = Agent(instructions="...", output="actions")
    agent.start("Do something")
    
    # Or via OutputConfig
    from praisonaiagents.config import OutputConfig
    agent = Agent(
        instructions="...",
        output=OutputConfig(actions_trace=True)
    )
"""

import json
import sys
import time
import threading
from datetime import datetime
from typing import Any, Dict, Optional, TextIO

from .._logging import get_logger

logger = get_logger(__name__)

# Global state for actions mode
_status_output_enabled = False
_status_output: Optional['StatusOutput'] = None
_agent_start_times: Dict[str, float] = {}
_output_lock = threading.Lock()  # Multi-agent safe output lock
_ai_call_count = 0  # Track AI call count for context display


def _format_timestamp(ts: float) -> str:
    """Format timestamp as HH:MM:SS.mmm."""
    dt = datetime.fromtimestamp(ts)
    return dt.strftime("%H:%M:%S.") + f"{int(dt.microsecond / 1000):03d}"


def _format_duration(duration_ms: Optional[float]) -> str:
    """Format duration in human-readable form."""
    if duration_ms is None:
        return ""
    if duration_ms < 1000:
        return f"{duration_ms:.0f}ms"
    return f"{duration_ms / 1000:.1f}s"


def _occupied_tokens(tokens_in: int, usage: Any) -> int:
    """Window fill for this call. Falls back to the reported input count."""
    if usage is None:
        return tokens_in or 0
    try:
        from ..context.budgeter import occupancy_tokens
        occupied = occupancy_tokens(usage)
    except Exception:
        logger.debug("context occupancy unavailable", exc_info=True)
        return tokens_in or 0
    return occupied or tokens_in or 0


def _context_usage(occupied: int, model: Optional[str]) -> Optional[Dict[str, int]]:
    """Full-window occupancy for this call, or None when it cannot be shown.

    Display must not raise, and must not invent a window for an unknown model.
    """
    if not occupied:
        return None
    try:
        from ..context.budgeter import context_window_usage
        return context_window_usage(occupied, model)
    except Exception:
        logger.debug("context usage unavailable", exc_info=True)
        return None


def _truncate(text: str, max_len: int = 50) -> str:
    """Truncate text with ellipsis."""
    if not text:
        return ""
    if len(text) <= max_len:
        return text
    return text[:max_len - 3] + "..."


class StatusOutput:
    """
    Sink for actions-only output.
    
    Formats and outputs action events in a clean, readable format.
    Supports both human-readable text and JSONL output.
    
    Thread-safe for multi-agent concurrent execution.
    """
    
    def __init__(
        self,
        file: TextIO = None,
        format: str = "text",  # "text" or "jsonl"
        redact: bool = True,
        use_color: bool = True,
        show_timestamps: bool = True,  # NEW: control timestamp display
        show_metrics: bool = False,  # Enable metrics display for debug mode
        show_tool_output: bool = True,  # Show tool result output inline
    ):
        self._file = file or sys.stderr  # Use stderr to not interfere with agent output
        self._format = format
        self._redact = redact
        self._use_color = use_color
        self._show_timestamps = show_timestamps
        self._show_metrics = show_metrics
        self._show_tool_output = show_tool_output
        self._console = None
        self._tool_start_times: Dict[str, float] = {}
        self._lock = threading.Lock()  # Per-sink lock for thread safety
    
    def _get_console(self):
        """Get Rich console for colored output."""
        if self._console is None and self._use_color:
            try:
                from rich.console import Console
                self._console = Console(file=self._file, force_terminal=True)
            except ImportError:
                self._console = None
        return self._console
    
    def _redact_args(self, args: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """Redact sensitive data from args."""
        if args is None or not self._redact:
            return args
        try:
            from ..trace.redact import redact_dict
            return redact_dict(args)
        except ImportError:
            return args
    
    def _format_args(self, args: Optional[Dict[str, Any]]) -> str:
        """Format tool arguments for display."""
        if not args:
            return ""
        
        redacted = self._redact_args(args)
        parts = []
        for k, v in (redacted or {}).items():
            if isinstance(v, str):
                v_str = f'"{_truncate(v, 80)}"'
            else:
                v_str = _truncate(str(v), 80)
            parts.append(f"{k}={v_str}")
        
        return _truncate(", ".join(parts), 200)
    
    def agent_start(self, agent_name: str) -> None:
        """Record agent start."""
        ts = time.time()
        with _output_lock:
            _agent_start_times[agent_name] = ts
        
        if self._format == "jsonl":
            self._emit_jsonl("agent_start", agent_name=agent_name, timestamp=ts)
        else:
            self._emit_text(f"▶ Agent:{agent_name} started", ts, "green")
    
    def agent_end(self, agent_name: str, duration_ms: Optional[float] = None) -> None:
        """Record agent end."""
        ts = time.time()
        
        # Calculate duration if not provided
        if duration_ms is None:
            with _output_lock:
                start_ts = _agent_start_times.pop(agent_name, None)
            if start_ts:
                duration_ms = (ts - start_ts) * 1000
        
        duration_str = f" [{_format_duration(duration_ms)}]" if duration_ms else ""
        
        if self._format == "jsonl":
            self._emit_jsonl("agent_end", agent_name=agent_name, timestamp=ts, duration_ms=duration_ms)
        else:
            self._emit_text(f"◀ Agent:{agent_name} completed{duration_str}", ts, "green")
    
    def llm_start(self, model: str = None, agent_name: Optional[str] = None) -> None:
        """Record LLM call start."""
        global _ai_call_count
        ts = time.time()
        with _output_lock:
            self._llm_start_time = ts
            _ai_call_count += 1
            call_count = _ai_call_count
        
        # Context based on call sequence
        if call_count == 1:
            context = "thinking"
        else:
            context = "responding"
        
        if self._format == "jsonl":
            self._emit_jsonl("llm_start", model=model, agent_name=agent_name, timestamp=ts)
        else:
            self._emit_text(f"▸ AI → {context}...", ts, "yellow")
    
    def llm_end(
        self, 
        duration_ms: Optional[float] = None, 
        agent_name: Optional[str] = None,
        model: Optional[str] = None,
        tokens_in: int = 0,
        tokens_out: int = 0,
        cost: Optional[float] = None,
        latency_ms: Optional[float] = None,
        usage: Any = None,
    ) -> None:
        """Record LLM call end with optional metrics for debug mode."""
        ts = time.time()
        
        # Use latency_ms if provided and positive, otherwise calculate from start time
        if latency_ms is not None and latency_ms > 0:
            duration_ms = latency_ms
        elif duration_ms is None and hasattr(self, '_llm_start_time'):
            with _output_lock:
                start_ts = self._llm_start_time
            if start_ts:
                duration_ms = (ts - start_ts) * 1000
        
        # Track session totals for summary (shared instance across all agents,
        # so guard the read-modify-write with the module lock to avoid
        # under-counting when two LLM calls land concurrently).
        with _output_lock:
            if not hasattr(self, '_session_tokens_in'):
                self._session_tokens_in = 0
                self._session_tokens_out = 0
                self._session_cost = 0.0
                self._session_llm_calls = 0

            self._session_tokens_in += tokens_in
            self._session_tokens_out += tokens_out
            if cost:
                self._session_cost += cost
            self._session_llm_calls += 1
        
        # Only show metrics line in debug mode (when show_metrics is enabled).
        # The window lookup stays off the quiet text path.
        show_metrics = getattr(self, '_show_metrics', False)
        window = None
        if self._format == "jsonl" or show_metrics:
            window = _context_usage(_occupied_tokens(tokens_in, usage), model)

        if self._format == "jsonl":
            self._emit_jsonl("llm_end", agent_name=agent_name, timestamp=ts, 
                           duration_ms=duration_ms, model=model, 
                           tokens_in=tokens_in, tokens_out=tokens_out, cost=cost,
                           context_tokens=window["used"] if window else None,
                           context_window_size=window["limit"] if window else None,
                           context_usage_percent=window["percent"] if window else None)
        elif show_metrics and (tokens_in > 0 or tokens_out > 0):
            # Debug mode: show metrics line
            duration_str = f" [{_format_duration(duration_ms)}]" if duration_ms else ""
            model_str = model.split('/')[-1] if model else "?"  # Short model name
            cost_str = f" (~${cost:.4f})" if cost else ""
            
            metrics_line = f"  │ 📊 {model_str}: {tokens_in}→{tokens_out} tokens{cost_str}{duration_str}"
            if window:
                metrics_line += (
                    f" · context {window['percent']}% ({window['used']}/{window['limit']})"
                )
            self._emit_text(metrics_line, ts, "dim", show_timestamp=False)
    
    def tool_start(self, tool_name: str, tool_args: Optional[Dict[str, Any]] = None, agent_name: Optional[str] = None) -> None:
        """Record tool start - stores info for inline display with result."""
        ts = time.time()
        with _output_lock:
            self._tool_start_times[tool_name] = ts
        self._pending_tool_args = tool_args  # Store for display with result
        self._pending_tool_name = tool_name
        
        # Don't emit anything here - wait for result to show inline
    
    def tool_end(
        self,
        tool_name: str,
        duration_ms: Optional[float] = None,
        status: str = "ok",
        result_summary: Optional[str] = None,
        agent_name: Optional[str] = None,
        error_message: Optional[str] = None,
    ) -> None:
        """Record tool end with inline display showing tool call and result."""
        ts = time.time()
        
        # Calculate duration if not provided
        if duration_ms is None:
            with _output_lock:
                start_ts = self._tool_start_times.pop(tool_name, None)
            if start_ts:
                duration_ms = (ts - start_ts) * 1000
        
        if self._format == "jsonl":
            self._emit_jsonl(
                "tool_end",
                tool_name=tool_name,
                duration_ms=duration_ms,
                status=status,
                result_summary=_truncate(result_summary, 200) if result_summary else None,
                agent_name=agent_name,
                error_message=error_message,
                timestamp=ts,
            )
        else:
            # Build inline tool call with result: │ → tool(args) → result
            args_str = ""
            if hasattr(self, '_pending_tool_args') and self._pending_tool_args:
                args_str = self._format_args(self._pending_tool_args)
            
            result_str = ""
            if self._show_tool_output:
                if result_summary:
                    result_str = f" → {_truncate(result_summary, 50)}"
                elif error_message:
                    result_str = f" → ✗ {_truncate(error_message, 50)}"
            elif error_message:
                # Always show errors even when output is hidden
                result_str = f" → ✗ {_truncate(error_message, 50)}"
            
            color = "cyan" if status == "ok" else "red"
            self._emit_text(f"  │ → {tool_name}({args_str}){result_str}", ts, color)
    
    def output(self, content: str, agent_name: Optional[str] = None) -> None:
        """Record final output."""
        ts = time.time()
        
        if self._format == "jsonl":
            self._emit_jsonl("output", content=_truncate(content, 500), agent_name=agent_name, timestamp=ts)
        else:
            separator = "─" * 50
            self._emit_text(separator, ts, "dim", show_timestamp=False)
            self._emit_text("Final Output:", ts, "bold", show_timestamp=False)
            # Print actual content to stdout (not stderr) so users see it
            with self._lock:  # Thread-safe output
                from .encoding import safe_text
                print(safe_text(content, sys.stdout))
    
    def _emit_text(self, message: str, ts: float, style: str = None, show_timestamp: bool = True) -> None:
        """Emit a text line. Thread-safe for multi-agent execution."""
        # Respect both instance-level and per-call timestamp settings
        should_show_ts = show_timestamp and self._show_timestamps
        ts_str = f"[{_format_timestamp(ts)}] " if should_show_ts else ""
        
        with self._lock:  # Thread-safe output
            console = self._get_console()
            from .encoding import safe_text
            if console and self._use_color:
                # Rich's legacy Windows renderer encodes with the terminal
                # encoding (cp1252 by default) using strict error handling and
                # has no fallback, so decorative glyphs (e.g. ▸ U+25B8) crash
                # the agent loop. Sanitize the message to ASCII-safe glyphs
                # when the target stream cannot encode them.
                safe_msg = safe_text(message, self._file)
                # Escape markup-like sequences (e.g. tool args "['x']" or error
                # text containing "[/tag]") so Rich does not treat dynamic
                # message content as markup and raise MarkupError.
                from rich.markup import escape as _escape
                safe_msg = _escape(safe_msg)
                if style:
                    console.print(f"[dim]{ts_str}[/dim][{style}]{safe_msg}[/{style}]")
                else:
                    console.print(f"[dim]{ts_str}[/dim]{safe_msg}")
            else:
                print(safe_text(f"{ts_str}{message}", self._file), file=self._file)
    
    def _emit_jsonl(self, event_type: str, **kwargs) -> None:
        """Emit a JSONL line. Thread-safe for multi-agent execution."""
        import json
        data = {"event": event_type, **{k: v for k, v in kwargs.items() if v is not None}}
        with self._lock:  # Thread-safe output
            print(json.dumps(data, default=str), file=self._file)


def enable_status_output(
    file: TextIO = None,
    format: str = "text",
    redact: bool = True,
    use_color: bool = True,
    show_timestamps: bool = True,
    show_metrics: bool = False,  # Enable metrics for debug mode
    show_tool_output: bool = True,  # Show tool result output inline
) -> StatusOutput:
    """
    Enable actions output mode globally.
    
    This registers callbacks with the display system to capture
    tool calls and agent lifecycle events.
    
    Args:
        file: Output file (default: stderr)
        format: Output format ("text" or "jsonl")
        redact: Whether to redact sensitive data (default: True)
        use_color: Whether to use colored output (default: True)
        show_timestamps: Whether to show timestamps (default: True)
        show_metrics: Whether to show token/cost metrics (default: False)
        show_tool_output: Whether to show tool result output inline (default: True)
    
    Returns:
        StatusOutput instance for programmatic access
    """
    global _status_output_enabled, _status_output, _ai_call_count
    
    # Reset AI call counter for new agent run
    _ai_call_count = 0
    
    _status_output = StatusOutput(
        file=file,
        format=format,
        redact=redact,
        use_color=use_color,
        show_timestamps=show_timestamps,
        show_metrics=show_metrics,
        show_tool_output=show_tool_output,
    )
    _status_output_enabled = True
    
    # Register callbacks with the display system
    from ..main import register_display_callback
    
    def _error_of(tool_output):
        """The error alone: the rest of a failed result is output, which may be hidden."""
        from ..tools.trust import EXTERNAL_CONTENT_FENCE_CLOSE, EXTERNAL_CONTENT_FENCE_OPEN
        text = str(tool_output or "")
        if text.startswith(EXTERNAL_CONTENT_FENCE_OPEN):  # around the whole result of an external tool
            text = text[len(EXTERNAL_CONTENT_FENCE_OPEN):].removesuffix(EXTERNAL_CONTENT_FENCE_CLOSE).strip()
        if text.startswith("{"):
            try:
                text = json.loads(text).get("error")
            except ValueError:  # cut off or not JSON: only an error at the start is known to be one
                head, sep, rest = text.partition('"error":')
                text = rest.lstrip() if sep and head == "{" else ""
                for end in ("", '"'):  # as it is, or the error itself is cut off
                    try:
                        text = json.JSONDecoder().raw_decode(text.rstrip("\\") + end if end else text)[0]
                        break
                    except ValueError:
                        pass
                else:
                    text = ""
            if isinstance(text, str) and text.startswith(EXTERNAL_CONTENT_FENCE_OPEN):
                return _error_of(text)
        return str(text or "failed")[:200]

    def on_tool_call(message: str = None, tool_name: str = None, tool_input: dict = None, tool_output: str = None, success: bool = True, **kwargs):
        """Callback for tool calls."""
        if not _status_output_enabled or _status_output is None:
            return
        
        if tool_name:
            # Emit tool_start when we see a tool call
            _status_output.tool_start(tool_name, tool_input)
            # Emit tool_end immediately since we have the output
            if tool_output is not None:
                summary = str(tool_output)[:200] if tool_output else None
                _status_output.tool_end(
                    tool_name,
                    status="ok" if success else "error",
                    result_summary=summary if success else None,
                    error_message=None if success else _error_of(tool_output),
                )
    
    def on_interaction(message: str = None, response: str = None, agent_name: str = None, generation_time: float = None, **kwargs):
        """Callback for agent interactions (final output)."""
        if not _status_output_enabled or _status_output is None:
            return
        
        # Only emit output for final responses
        if response:
            _status_output.output(response, agent_name)
    
    def on_error(message: str = None, **kwargs):
        """Callback for errors."""
        if not _status_output_enabled or _status_output is None:
            return
        
        if message:
            ts = time.time()
            _status_output._emit_text(f"✗ Error: {message}", ts, "red")
    
    def on_llm_start(model: str = None, agent_name: str = None, **kwargs):
        """Callback for LLM calls."""
        if not _status_output_enabled or _status_output is None:
            return
        
        _status_output.llm_start(model=model, agent_name=agent_name)
    
    def on_llm_end(model: str = None, tokens_in: int = 0, tokens_out: int = 0, cost: float = None, latency_ms: float = None, usage: Any = None, **kwargs):
        """Callback for LLM call completion with metrics."""
        if not _status_output_enabled or _status_output is None:
            return
        
        _status_output.llm_end(
            model=model, tokens_in=tokens_in, tokens_out=tokens_out,
            cost=cost, latency_ms=latency_ms, usage=usage,
        )
    
    # Register the callbacks
    register_display_callback('tool_call', on_tool_call)
    register_display_callback('interaction', on_interaction)
    register_display_callback('error', on_error)
    register_display_callback('llm_start', on_llm_start)
    register_display_callback('llm_end', on_llm_end)
    
    return _status_output


def disable_status_output() -> None:
    """Disable actions output mode."""
    global _status_output_enabled, _status_output
    _status_output_enabled = False
    _status_output = None


def is_status_output_enabled() -> bool:
    """Check if actions mode is enabled."""
    return _status_output_enabled


def get_status_output() -> Optional[StatusOutput]:
    """Get the current actions sink."""
    return _status_output


__all__ = [
    "StatusOutput",
    "enable_status_output",
    "disable_status_output",
    "is_status_output_enabled",
    "get_status_output",
]
