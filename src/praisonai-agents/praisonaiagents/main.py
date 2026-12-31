import os
import time
import json
import logging
import threading
import contextvars
from contextlib import contextmanager
from praisonaiagents._logging import get_logger
from typing import List, Optional, Dict, Any, Union, Literal, Type, TYPE_CHECKING
import asyncio

from ._lazy import create_lazy_getattr

logger = logging.getLogger(__name__)

def _rich():
    """Lazy-load Rich display classes (cached by sys.modules after first call)."""
    from rich.console import Console
    from rich.panel import Panel
    from rich.text import Text
    from rich.markdown import Markdown
    return Console, Panel, Text, Markdown

# Import token metrics if available
try:
    from .telemetry.token_collector import TokenMetrics
except ImportError:
    TokenMetrics = None

# Logging is already configured in _logging.py via __init__.py

# Global list to store error logs - with bounded size to prevent memory leaks
from collections import deque
MAX_ERROR_LOGS = 1000  # Maximum number of error logs to keep in memory
error_logs = deque(maxlen=MAX_ERROR_LOGS)  # Ring buffer that auto-evicts old errors
_error_logs_lock = threading.Lock()

# When the PraisonAI CLI runs with ``--output json``, Rich error panels on stdout
# would corrupt the machine-readable envelope. Callers bracket agent runs with
# :func:`suppress_agent_display_errors`.
_suppress_display_errors: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "suppress_display_errors", default=False
)


@contextmanager
def suppress_agent_display_errors(enabled: bool = True):
    """Suppress Rich ``display_error`` panels (log to logger instead)."""
    token = _suppress_display_errors.set(bool(enabled))
    try:
        yield
    finally:
        _suppress_display_errors.reset(token)

# Separate registries for sync and async callbacks
sync_display_callbacks = {}
async_display_callbacks = {}
_callbacks_lock = threading.Lock()
callbacks_lock = _callbacks_lock  # public name for other PraisonAI packages (G-22); the private name stays

# Global approval callback registry
approval_callback = None
_approval_callback_lock = threading.Lock()

# ─────────────────────────────────────────────────────────────────────────────
# PraisonAI Unique Color Palette: "Elegant Intelligence"
# Creates a visual narrative flow: Agent → Task → Working → Response
# ─────────────────────────────────────────────────────────────────────────────
PRAISON_COLORS = {
    # Agent identity - grounded, stable
    "agent": "#86A789",       # Soft Sage Green
    "agent_text": "#D2E3C8",  # Light sage for text
    
    # Task/Question - input, attention-grabbing
    "task": "#FF9B9B",        # Warm Coral
    "task_text": "#FFE5E5",   # Light coral for text
    
    # Working/Processing - action, energy
    "working": "#FFB347",     # Amber
    "working_text": "#FFF3E0", # Light amber for text
    
    # Response/Output - completion, calm
    "response": "#4A90D9",    # Ocean Blue
    "response_text": "#E3F2FD", # Light blue for text
    
    # Tool calls - special action
    "tool": "#9B7EDE",        # Violet Accent
    "tool_text": "#EDE7F6",   # Light violet for text
    
    # Reasoning - thought process
    "reasoning": "#78909C",   # Blue Gray
    "reasoning_text": "#ECEFF1", # Light gray for text
    
    # Error/Warning - alert
    "error": "#E57373",       # Alert Red
    "error_text": "#FFEBEE",  # Light red for text
    
    # Metrics - meta information
    "metrics": "#B4B4B3",     # Cool Gray
    "metrics_text": "#FAFAFA", # Near white for text
}

# Status animation frames for "Working" indicator
WORKING_FRAMES = ["●○○", "○●○", "○○●", "○●○"]
WORKING_PHASES = [
    "Analyzing query...",
    "Processing context...",
    "Generating response...",
    "Finalizing output...",
]

# At the top of the file, add display_callbacks to __all__
__all__ = [
    'error_logs',
    'register_display_callback',
    'register_approval_callback',
    'add_display_callback',  # Simplified alias
    'add_approval_callback',  # Simplified alias
    'sync_display_callbacks',
    'async_display_callbacks',
    'execute_callback',
    'approval_callback',
    # Color palette and animation constants
    'PRAISON_COLORS',
    'WORKING_FRAMES',
    'WORKING_PHASES',
    # Display functions
    'display_interaction',
    'display_instruction',
    'display_tool_call',
    'display_error',
    'display_generating',
    'display_reasoning_steps',
    'display_working_status',
    'display_self_reflection',
]

# P3/G2: Supported callback types documentation
# Standard callbacks: tool_call, interaction, error, llm_start, llm_end
# Autonomy callbacks (PraisonAI unique):
#   - autonomy_iteration: {iteration, max_iterations, stage}
#   - autonomy_stage_change: {from_stage, to_stage}
#   - autonomy_doom_loop: {iteration, recovery_action}
#   - autonomy_complete: {completion_reason, iterations, duration_seconds}
#   - retry: {attempt, max_attempts, error, retry_in_seconds}
SUPPORTED_CALLBACK_TYPES = [
    'tool_call', 'interaction', 'error', 'llm_start', 'llm_end', 'llm_content',
    'autonomy_iteration', 'autonomy_stage_change', 'autonomy_doom_loop', 'autonomy_complete',
    'retry',
]

def register_display_callback(display_type: str, callback_fn, is_async: bool = False):
    """Register a synchronous or asynchronous callback function for a specific display type.
    
    Args:
        display_type (str): Type of display event ('interaction', 'self_reflection', etc.)
        callback_fn: The callback function to register
        is_async (bool): Whether the callback is asynchronous
    """
    with _callbacks_lock:
        if is_async:
            async_display_callbacks[display_type] = callback_fn
        else:
            sync_display_callbacks[display_type] = callback_fn

def register_approval_callback(callback_fn):
    """Register a global approval callback function for dangerous tool operations.
    
    Args:
        callback_fn: Function that takes (function_name, arguments, risk_level) and returns ApprovalDecision
    """
    global approval_callback
    with _approval_callback_lock:
        approval_callback = callback_fn

# Simplified aliases (consistent naming convention)
add_display_callback = register_display_callback
add_approval_callback = register_approval_callback

def _filter_callback_kwargs(callback, kwargs):
    """Filter kwargs to what the callback accepts to maintain backward compatibility."""
    import inspect
    sig = inspect.signature(callback)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in sig.parameters}

# A verbose terminal run shows its own tool calls in its status line. It sets this
# for the run's thread instead of swapping the process-global 'tool_call' entry,
# which bled between concurrent agents and could drop the user's callback (G-23).
_tool_call_override: "contextvars.ContextVar" = contextvars.ContextVar("praisonai_tool_call_override", default=None)


def execute_sync_callback(display_type: str, **kwargs):
    """Execute synchronous callback for a given display type without displaying anything.
    
    This function is used to trigger callbacks even when verbose=False.
    Callback errors are logged and suppressed so observers cannot abort the run.
    
    Args:
        display_type (str): Type of display event
        **kwargs: Arguments to pass to the callback function
    """
    callback = _tool_call_override.get() if display_type == 'tool_call' else None
    if callback is None:
        with _callbacks_lock:
            callback = sync_display_callbacks.get(display_type)
    
    if callback:
        try:
            callback(**_filter_callback_kwargs(callback, kwargs))
        except Exception:
            logger.exception("Display callback for %r failed; ignored", display_type)

async def execute_callback(display_type: str, **kwargs):
    """Execute both sync and async callbacks for a given display type.
    
    Callback errors are logged and suppressed so observers cannot abort the run.
    
    Args:
        display_type (str): Type of display event
        **kwargs: Arguments to pass to the callback functions
    """
    with _callbacks_lock:
        sync_callback = sync_display_callbacks.get(display_type)
        async_callback = async_display_callbacks.get(display_type)
    
    if sync_callback:
        try:
            supported_kwargs = _filter_callback_kwargs(sync_callback, kwargs)
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, lambda: sync_callback(**supported_kwargs))
        except Exception:
            logger.exception("Display callback for %r failed; ignored", display_type)
    
    if async_callback:
        try:
            await async_callback(**_filter_callback_kwargs(async_callback, kwargs))
        except Exception:
            logger.exception("Async display callback for %r failed; ignored", display_type)

def _clean_display_content(content: str, max_length: int = 20000) -> str:
    """Helper function to clean and truncate content for display."""
    if not content or not str(content).strip():
        logger.debug(f"Empty content received in _clean_display_content: {repr(content)}")
        return ""
        
    content = str(content)
    # Handle base64 content
    if "base64" in content:
        content_parts = []
        for line in content.split('\n'):
            if "base64" not in line:
                content_parts.append(line)
        content = '\n'.join(content_parts)
    
    # Truncate if too long
    if len(content) > max_length:
        content = content[:max_length] + "..."
    
    return content.strip()

def _shown_task(task_description, prompt):
    """The task text for the screen: a team task's own words, not its built prompt.

    The built prompt also carries the recalled memory and earlier tasks' results.
    Those go to the model, the debug log and the callbacks, not to the screen.
    """
    return _clean_display_content(task_description) if task_description else prompt

def _sanitize_renderable(renderable, stream):
    """Replace unencodable decorative glyphs in a Rich renderable/str.

    On legacy consoles (e.g. Windows cp1252) glyphs such as ``▸`` (U+25B8)
    cannot be encoded and Rich raises ``UnicodeEncodeError``. This walks the
    common renderable types (plain ``str``, ``Text``, ``Panel``) and rewrites
    their text through :func:`safe_text` so printing never crashes.
    """
    from .output.encoding import safe_text
    try:
        from rich.text import Text
        from rich.panel import Panel
        from rich.markdown import Markdown
    except ImportError:
        return safe_text(renderable, stream) if isinstance(renderable, str) else renderable

    if isinstance(renderable, str):
        return safe_text(renderable, stream)
    if isinstance(renderable, Text):
        renderable.plain = safe_text(renderable.plain, stream)
        return renderable
    if isinstance(renderable, Markdown):
        # Rebuild from sanitized markup so the rendered body drops
        # unencodable glyphs (otherwise the LLM response would be lost).
        return Markdown(safe_text(renderable.markup, stream))
    if isinstance(renderable, Panel):
        renderable.renderable = _sanitize_renderable(renderable.renderable, stream)
        if isinstance(renderable.title, str):
            renderable.title = safe_text(renderable.title, stream)
        return renderable
    return renderable

def _renderable_to_plain(renderable, stream):
    """Best-effort plain-text extraction from a Rich renderable for the
    last-resort ``print()`` fallback, so LLM responses are never dropped.
    """
    from .output.encoding import safe_text
    if isinstance(renderable, str):
        return safe_text(renderable, stream)
    try:
        from rich.text import Text
        from rich.panel import Panel
        from rich.markdown import Markdown
    except ImportError:
        return safe_text(str(getattr(renderable, "plain", renderable)), stream)

    if isinstance(renderable, Text):
        return safe_text(renderable.plain, stream)
    if isinstance(renderable, Markdown):
        return safe_text(renderable.markup, stream)
    if isinstance(renderable, Panel):
        return _renderable_to_plain(renderable.renderable, stream)
    return safe_text(str(getattr(renderable, "plain", renderable)), stream)

def _safe_console_print(console, *renderables, **kwargs):
    """Print via Rich, falling back to ASCII-safe glyphs on encoding errors.

    Rich's legacy Windows renderer encodes with the terminal encoding
    (cp1252 by default) using strict error handling and has no fallback, so
    decorative glyphs crash the agent loop. We first try a normal print; on
    ``UnicodeEncodeError`` we retry with sanitized renderables so ``run`` and
    other display paths degrade gracefully instead of failing.
    """
    try:
        console.print(*renderables, **kwargs)
    except UnicodeEncodeError:
        stream = getattr(console, "file", None)
        sanitized = [_sanitize_renderable(r, stream) for r in renderables]
        try:
            console.print(*sanitized, **kwargs)
        except UnicodeEncodeError:
            plain = " ".join(_renderable_to_plain(r, stream) for r in sanitized)
            # Write to the console's own stream (which may be a captured or
            # redirected file), not the process-wide sys.stdout.
            print(plain, file=stream if stream is not None else None)

def display_interaction(
    message, response, markdown=True, generation_time=None, console=None,
    agent_name=None, agent_role=None, agent_tools=None, task_name=None,
    task_description=None, task_id=None, metrics=None, *, _callback_response=None,
    _display_prefix=None, _intermediate=False, _answer_follows=False,
):
    """Synchronous version of display_interaction.
    
    Displays the task/message and response in clean panels with semantic colors
    and optional metrics footer. Uses PraisonAI's unique color palette.
    
    Args:
        metrics: Optional dict with token_in, token_out, cost, model for footer display
        _answer_follows: The caller shows the task and the answer itself. Run the
            callbacks and show only a reasoning that stands before the answer
    """
    Console, Panel, Text, Markdown = _rich()
    if console is None:
        console = Console()

    if isinstance(message, list):
        text_content = next((item["text"] for item in message if item["type"] == "text"), "")
        message = text_content

    message = _clean_display_content(str(message))
    if _display_prefix and _callback_response is None:
        _callback_response = _clean_display_content(f"{_display_prefix}\n\n{response}")
    response = _clean_display_content(str(response))

    # Skip display if response is empty (common with Gemini tool calls)
    if not response or not response.strip():
        return

    # Status output can skip intermediate panels without hiding them from callbacks.
    execute_sync_callback(
        'interaction',
        message=message,
        response=response if _callback_response is None else _callback_response,
        markdown=markdown,
        generation_time=generation_time,
        agent_name=agent_name,
        agent_role=agent_role,
        agent_tools=agent_tools,
        task_name=task_name,
        task_description=task_description,
        task_id=task_id,
        metrics=metrics,
        **({"_intermediate": True} if _intermediate else {}),
    )

    if _answer_follows and not _intermediate:
        reasoning = _display_prefix and _clean_display_content(str(_display_prefix))
        if not reasoning:
            head, found, _ = response.partition("\n\nAnswer:\n")
            if found and head.startswith("Reasoning:\n"):
                reasoning = head.removeprefix("Reasoning:\n")
        if reasoning:
            _safe_console_print(console, Panel.fit(Text(reasoning), title="Reasoning", border_style="dim"))
        return

    # Build response title with time
    response_title = "Response"
    if generation_time:
        response_title = f"Response ({generation_time:.1f}s)"

    # Build response content with optional metrics footer
    response_content = response
    if metrics and isinstance(metrics, dict):
        # Add dashed separator and compact metrics line
        tokens_in = metrics.get('tokens_in', 0)
        tokens_out = metrics.get('tokens_out', 0)
        cost = metrics.get('cost', 0)
        model = metrics.get('model', '')

        metrics_line = f"\n\n─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─\n📊 {tokens_in} tokens in · {tokens_out} out"
        if cost > 0:
            metrics_line += f" · ${cost:.4f}"
        if model:
            metrics_line += f" · {model}"
        response_content = response + metrics_line

    # Limit reasoning separately so it cannot use the answer's display budget.
    if _display_prefix:
        prefix = _clean_display_content(str(_display_prefix))
        response_content = f"{prefix}\n\n{response_content}"

    message = _shown_task(task_description, message)
    # Task is inline (less visual weight), Response keeps panel (it's the main content)
    # Format: 📝 Task message
    task_prefix = "[bold #FF9B9B]📝[/]"
    if markdown:
        _safe_console_print(console, f"{task_prefix} {message}\n")
        _safe_console_print(console, Panel.fit(Markdown(response_content), title=response_title, border_style=PRAISON_COLORS["response"]))
    else:
        _safe_console_print(console, f"{task_prefix} [bold {PRAISON_COLORS['task_text']}]{message}[/]\n")
        _safe_console_print(console, Panel.fit(Text(response_content, style=f"bold {PRAISON_COLORS['response_text']}"), title=response_title, border_style=PRAISON_COLORS["response"]))

def display_self_reflection(message: str, console=None):
    if not message or not message.strip():
        return
    Console, Panel, Text, _Md = _rich()
    if console is None:
        console = Console()
    message = _clean_display_content(str(message))

    # Execute synchronous callbacks
    execute_sync_callback('self_reflection', message=message)

    _safe_console_print(console, Panel.fit(Text(message, style="bold yellow"), title="Self Reflection", border_style="magenta"))

def display_instruction(message: str, console=None, agent_name: str = None, agent_role: str = None, agent_tools: List[str] = None):
    if not message or not message.strip():
        return
    Console, Panel, Text, _Md = _rich()
    if console is None:
        console = Console()
    message = _clean_display_content(str(message))

    # Execute synchronous callbacks
    execute_sync_callback('instruction', message=message, agent_name=agent_name, agent_role=agent_role, agent_tools=agent_tools)

    # Display agent info if available
    if agent_name:
        agent_info = f"[bold #FF9B9B]👤 Agent:[/] [#FFE5E5]{agent_name}[/]"
        if agent_role:
            agent_info += f"\n[bold #B4B4B3]Role:[/] [#FFE5E5]{agent_role}[/]"
        if agent_tools:
            tools_str = ", ".join(f"[italic #B4D4FF]{tool}[/]" for tool in agent_tools)
            agent_info += f"\n[bold #86A789]Tools:[/] {tools_str}"
        _safe_console_print(console, Panel(agent_info, border_style="#D2E3C8", title="[bold]Agent Info[/]", title_align="left", padding=(1, 2)))

    # Only print if log level is DEBUG
    if get_logger().getEffectiveLevel() == logging.DEBUG:
        _safe_console_print(console, Panel.fit(Text(message, style="bold blue"), title="Instruction", border_style="cyan"))

def display_tool_call(message: str, console=None, tool_name: str = None, tool_input: dict = None, tool_output: str = None, elapsed_time: float = None, success: bool = True, notify: bool = True, agent_name: str = None):
    """Display tool call information in PraisonAI's unique timeline format.
    
    Uses ▸ prefix, inline timing [X.Xs], and status icons ✓/✗ for a clean,
    scannable tool activity display.
    
    Args:
        message: The tool call message (legacy format)
        console: Rich console for output
        tool_name: Name of the tool being called
        tool_input: Input arguments to the tool
        tool_output: Output from the tool (if available)
        elapsed_time: Time taken for tool execution in seconds
        success: Whether the tool call succeeded
        notify: False when the caller fires the ``tool_call`` callback itself
        agent_name: The agent that ran the tool, for the callback
    """
    logger.debug(f"display_tool_call called with message: {repr(message)}")
    if not message or not message.strip():
        logger.debug("Empty message in display_tool_call, returning early")
        return
    message = _clean_display_content(str(message))
    logger.debug(f"Cleaned message in display_tool_call: {repr(message)}")
    
    # Execute synchronous callbacks (always, even when console is None)
    if notify:
        execute_sync_callback(
            'tool_call',
            message=message,
            tool_name=tool_name,
            tool_input=tool_input,
            tool_output=tool_output,
            elapsed_time=elapsed_time,
            success=success,
            agent_name=agent_name,
        )
    
    # Only print if console is provided (verbose mode)
    if console is not None:
        # Build clean inline format - no panels, just prefixed lines
        if tool_name:
            # Format: ▸ tool_name(args) → result [X.Xs] ✓
            args_str = ""
            if tool_input:
                # Truncate long values for display
                args_parts = []
                for k, v in tool_input.items():
                    v_str = str(v)
                    if len(v_str) > 50:
                        v_str = v_str[:47] + "..."
                    args_parts.append(f"{k}={repr(v_str) if isinstance(v, str) else v_str}")
                args_str = ", ".join(args_parts)
            
            # Build the inline entry
            status_icon = "[green]✓[/]" if success else "[red]✗[/]"
            time_str = f"[dim][{elapsed_time:.1f}s][/]" if elapsed_time else ""
            
            # Base tool call line
            tool_line = f"[bold #86A789]▸[/] [#B4D4FF]{tool_name}[/]({args_str})"
            
            # Add output inline with arrow if available
            if tool_output:
                output_str = str(tool_output)
                if len(output_str) > 80:
                    output_str = output_str[:77] + "..."
                tool_line += f" [dim]→[/] [italic]{output_str}[/]"
            
            tool_line += f" {time_str} {status_icon}"
            _safe_console_print(console, tool_line)
        else:
            # Legacy format - simple inline
            _safe_console_print(console, f"[bold #86A789]▸[/] {message}")

def display_error(message: str, console=None):
    if not message or not message.strip():
        return
    from .llm.error_classifier import is_shutdown_error
    if is_shutdown_error(message):  # a call cut off by Ctrl-C/exit is not an error to show
        logger.debug("not shown during shutdown: %s", message)
        return
    from .secrets import redact_outbound
    # Provider errors can echo the API key (e.g. a 401 body); never render it.
    # Mask before cleaning, which can cut a long message inside the key.
    message = _clean_display_content(redact_outbound(str(message)))

    if _suppress_display_errors.get():
        logger.error("%s", message)
        execute_sync_callback('error', message=message)
        with _error_logs_lock:
            error_logs.append(message)
        return

    Console, Panel, Text, _Md = _rich()
    if console is None:
        console = Console()

    # Execute synchronous callbacks
    execute_sync_callback('error', message=message)

    # Use semantic error color
    _safe_console_print(console, Panel.fit(
        Text(message, style=f"bold {PRAISON_COLORS['error_text']}"),
        title="⚠ Error",
        border_style=PRAISON_COLORS["error"]
    ))
    with _error_logs_lock:
        error_logs.append(message)

def display_generating(content: str = "", start_time: Optional[float] = None):
    if not content or not str(content).strip():
        logger.debug("Empty content in display_generating, returning early")
        return None

    elapsed_str = ""
    if start_time is not None:
        elapsed = time.time() - start_time
        elapsed_str = f" {elapsed:.1f}s"

    content = _clean_display_content(str(content))

    # Execute synchronous callbacks
    execute_sync_callback('generating', content=content, elapsed_time=elapsed_str.strip() if elapsed_str else None)

    _Console, Panel, _Text, Markdown = _rich()
    return Panel(Markdown(content), title=f"Generating...{elapsed_str}", border_style=PRAISON_COLORS["response"])

def display_reasoning_steps(steps: List[str], console=None):
    """Display reasoning steps with unique numbered circles.

    Uses ①②③ numbered circles for a distinctive, scannable format
    that shows the agent's thought process.

    Args:
        steps: List of reasoning step descriptions
        console: Rich console for output
    """
    if not steps:
        return
    Console, Panel, Text, _Md = _rich()
    if console is None:
        console = Console()
    
    # Circle number mapping (supports up to 20 steps)
    circle_numbers = "①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳"
    
    # Build reasoning display with numbered circles
    reasoning_lines = []
    for i, step in enumerate(steps):
        circle = circle_numbers[i] if i < len(circle_numbers) else f"({i+1})"
        step_text = _clean_display_content(str(step))
        if len(step_text) > 80:
            step_text = step_text[:77] + "..."
        reasoning_lines.append(f"{circle} {step_text}")
    
    reasoning_display = "\n".join(reasoning_lines)
    
    _safe_console_print(console, Panel.fit(
        Text(reasoning_display, style=f"italic {PRAISON_COLORS['reasoning_text']}"),
        title="Reasoning",
        border_style=PRAISON_COLORS["reasoning"]
    ))

def display_working_status(phase: int = 0, status_text: str = None, console=None):
    """Display animated working status with pulsing dots.

    Shows a unique "Working ●○○" indicator with phase-specific status.
    This is PraisonAI's distinctive approach to showing processing status.

    Args:
        phase: Current animation phase (0-3)
        status_text: Optional status description
        console: Rich console for output

    Returns:
        Panel object for use with Rich.Live
    """
    Console, Panel, Text, _Md = _rich()
    if console is None:
        console = Console()
    
    # Get current frame and phase text
    frame = WORKING_FRAMES[phase % len(WORKING_FRAMES)]
    phase_text = status_text or WORKING_PHASES[phase % len(WORKING_PHASES)]
    
    # Build working status display
    working_display = f"Working {frame}  {phase_text}"
    
    return Panel.fit(
        Text(working_display, style=f"bold {PRAISON_COLORS['working_text']}"),
        title="Status",
        border_style=PRAISON_COLORS["working"]
    )

# Async versions with 'a' prefix
async def adisplay_interaction(message, response, markdown=True, generation_time=None, console=None, agent_name=None, agent_role=None, agent_tools=None, task_name=None, task_description=None, task_id=None):
    """Async version of display_interaction."""
    Console, Panel, Text, Markdown = _rich()
    if console is None:
        console = Console()
    
    if isinstance(message, list):
        text_content = next((item["text"] for item in message if item["type"] == "text"), "")
        message = text_content

    message = _clean_display_content(str(message))
    response = _clean_display_content(str(response))

    # Execute callbacks
    await execute_callback(
        'interaction',
        message=message,
        response=response,
        markdown=markdown,
        generation_time=generation_time,
        agent_name=agent_name,
        agent_role=agent_role,
        agent_tools=agent_tools,
        task_name=task_name,
        task_description=task_description,
        task_id=task_id
    )
    message = _shown_task(task_description, message)

    # Rest of the display logic...
    if generation_time:
        _safe_console_print(console, Text(f"Response generated in {generation_time:.1f}s", style="dim"))

    if markdown:
        _safe_console_print(console, Panel.fit(Markdown(message), title="Task", border_style="cyan"))
        _safe_console_print(console, Panel.fit(Markdown(response), title="Response", border_style="cyan"))
    else:
        _safe_console_print(console, Panel.fit(Text(message, style="bold green"), title="Task", border_style="cyan"))
        _safe_console_print(console, Panel.fit(Text(response, style="bold blue"), title="Response", border_style="cyan"))

async def adisplay_self_reflection(message: str, console=None):
    """Async version of display_self_reflection."""
    if not message or not message.strip():
        return
    Console, Panel, Text, _Md = _rich()
    if console is None:
        console = Console()
    message = _clean_display_content(str(message))
    
    # Execute callbacks
    await execute_callback('self_reflection', message=message)
    
    _safe_console_print(console, Panel.fit(Text(message, style="bold yellow"), title="Self Reflection", border_style="magenta"))

async def adisplay_instruction(message: str, console=None, agent_name: str = None, agent_role: str = None, agent_tools: List[str] = None):
    """Async version of display_instruction."""
    if not message or not message.strip():
        return
    Console, Panel, Text, _Md = _rich()
    if console is None:
        console = Console()
    message = _clean_display_content(str(message))
    
    # Execute callbacks
    await execute_callback('instruction', message=message, agent_name=agent_name, agent_role=agent_role, agent_tools=agent_tools)
    
    # Display agent info if available
    if agent_name:
        agent_info = f"[bold #FF9B9B]👤 Agent:[/] [#FFE5E5]{agent_name}[/]"
        if agent_role:
            agent_info += f"\n[bold #B4B4B3]Role:[/] [#FFE5E5]{agent_role}[/]"
        if agent_tools:
            tools_str = ", ".join(f"[italic #B4D4FF]{tool}[/]" for tool in agent_tools)
            agent_info += f"\n[bold #86A789]Tools:[/] {tools_str}"
        _safe_console_print(console, Panel(agent_info, border_style="#D2E3C8", title="[bold]Agent Info[/]", title_align="left", padding=(1, 2)))
    
    # Only print if log level is DEBUG
    if get_logger().getEffectiveLevel() == logging.DEBUG:
        _safe_console_print(console, Panel.fit(Text(message, style="bold blue"), title="Instruction", border_style="cyan"))

async def adisplay_tool_call(message: str, console=None):
    """Async version of display_tool_call."""
    logger.debug(f"adisplay_tool_call called with message: {repr(message)}")
    if not message or not message.strip():
        logger.debug("Empty message in adisplay_tool_call, returning early")
        return
    Console, Panel, Text, _Md = _rich()
    if console is None:
        console = Console()
    message = _clean_display_content(str(message))
    logger.debug(f"Cleaned message in adisplay_tool_call: {repr(message)}")
    
    # Execute callbacks
    await execute_callback('tool_call', message=message)
    
    _safe_console_print(console, Panel.fit(Text(message, style="bold cyan"), title="Tool Call", border_style="green"))

async def adisplay_error(message: str, console=None):
    """Async version of display_error."""
    if not message or not message.strip():
        return
    from .secrets import redact_outbound
    message = _clean_display_content(redact_outbound(str(message)))  # as display_error

    if _suppress_display_errors.get():
        logger.error("%s", message)
        await execute_callback('error', message=message)
        with _error_logs_lock:
            error_logs.append(message)
        return

    Console, Panel, Text, _Md = _rich()
    if console is None:
        console = Console()
    
    # Execute callbacks
    await execute_callback('error', message=message)
    
    _safe_console_print(console, Panel.fit(Text(message, style="bold red"), title="Error", border_style="red"))
    with _error_logs_lock:
        error_logs.append(message)

async def adisplay_generating(content: str = "", start_time: Optional[float] = None):
    """Async version of display_generating."""
    if not content or not str(content).strip():
        logger.debug("Empty content in adisplay_generating, returning early")
        return None

    elapsed_str = ""
    if start_time is not None:
        elapsed = time.time() - start_time
        elapsed_str = f" {elapsed:.1f}s"

    content = _clean_display_content(str(content))

    # Execute callbacks
    await execute_callback('generating', content=content, elapsed_time=elapsed_str.strip() if elapsed_str else None)

    _Console, Panel, _Text, Markdown = _rich()
    return Panel(Markdown(content), title=f"Generating...{elapsed_str}", border_style="green")

def clean_triple_backticks(text: str) -> str:
    """Remove triple backticks and surrounding json fences from a string."""
    cleaned = text.strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[len("```json"):].strip()
    if cleaned.startswith("```"):
        cleaned = cleaned[len("```"):].strip()
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3].strip()
    return cleaned

# Re-export the single canonical TaskOutput so main.TaskOutput and
# output.models.TaskOutput are the SAME class. Previously two near-identical
# classes both named TaskOutput existed, which broke guardrail validation
# (GuardrailResult expected one class while agents produced the other).
# Resolved on first use: a plain text task needs none of these, and pydantic is
# a large share of its first answer. Code in this module must import them itself.
if TYPE_CHECKING:
    from pydantic import BaseModel, ConfigDict
    from .output._legacy_reflection import ReflectionOutput
    from .output.models import TaskOutput
else:  # Hidden from type checkers: a visible __getattr__ makes them accept any name.
    __getattr__ = create_lazy_getattr({
        'TaskOutput': ('praisonaiagents.output.models', 'TaskOutput'),
        'ReflectionOutput': ('praisonaiagents.output._legacy_reflection', 'ReflectionOutput'),
        'BaseModel': ('pydantic', 'BaseModel'),
        'ConfigDict': ('pydantic', 'ConfigDict'),
    }, __name__, lock=False)
