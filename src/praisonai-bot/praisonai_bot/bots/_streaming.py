"""
Streaming response helpers for bot channels.

Provides live draft/streaming reply functionality that connects core SDK streaming
events to bot channel message edits, enabling progressive response delivery.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any, Dict, List, Optional, Protocol, TYPE_CHECKING

from ._chunk import _calculate_length, chunk_message, enforce_hard_cap, should_upload_as_file
from ._redact import redact_outbound_text

if TYPE_CHECKING:
    from praisonaiagents.streaming.events import StreamEvent

logger = logging.getLogger(__name__)


def _fit_prefix(text: str, limit: int, unit: str) -> str:
    """Longest prefix of *text* within *limit* in *unit*; single O(limit) pass."""
    if unit != "utf16":
        return text[:limit]
    used = 0
    for i, ch in enumerate(text):
        used += 2 if ord(ch) > 0xFFFF else 1
        if used > limit:
            return text[:i]
    return text


# Matches <think>...</think> and <reasoning>...</reasoning> spans (case-insensitive,
# spanning newlines). Also strips a trailing unclosed opening tag so partial
# reasoning never leaks while a block is still streaming.
_REASONING_TAG_RE = re.compile(
    r"<(?:think|reasoning)\b[^>]*>.*?</(?:think|reasoning)>",
    re.IGNORECASE | re.DOTALL,
)
_REASONING_OPEN_RE = re.compile(
    r"<(?:think|reasoning)\b[^>]*>.*\Z",
    re.IGNORECASE | re.DOTALL,
)


# Privacy-safe activity surface: stable mapping from tool-name substrings to a
# coarse activity *category*. Categories key the operator-configured phrase
# catalogue so a curated line ("Searching the web…") can be shown during an
# output-silent tool run WITHOUT ever interpolating tool args, command strings,
# URLs, file paths or model reasoning. Matching is substring-based on the
# lowercased tool name only; unknown tools fall back to the ``default`` phrase.
_ACTIVITY_CATEGORY_HINTS: tuple = (
    ("web", ("web", "browser", "fetch", "url", "http", "crawl", "scrape")),
    ("search", ("search", "google", "duckduckgo", "tavily", "serper", "wiki")),
    ("shell", ("shell", "bash", "command", "terminal", "exec", "subprocess")),
    ("code", ("code", "python", "interpreter", "repl", "compile", "script")),
    ("file", ("file", "read", "write", "open", "save", "load", "csv", "pdf", "doc")),
    ("mcp", ("mcp",)),
)

# Neutral line used when a curated catalogue is enabled but has no phrase for the
# current category and no ``default``. Guarantees opting in can never fall back to
# surfacing the raw tool name.
_SAFE_ACTIVITY_FALLBACK = "Working on it…"


def resolve_activity_category(tool_name: Optional[str]) -> str:
    """Map a tool name to a stable activity *category* for the phrase catalogue.

    Uses substring hints on the lowercased tool name only — never the tool's
    arguments — so the resulting category (and the phrase it selects) can never
    leak sensitive input. Returns ``"default"`` when nothing matches.
    """
    if not tool_name:
        return "default"
    lowered = str(tool_name).lower()
    for category, hints in _ACTIVITY_CATEGORY_HINTS:
        if any(hint in lowered for hint in hints):
            return category
    return "default"


# Separator between the reply body and the runtime footer line. A blank line
# then an em-dash keeps the footer visually distinct without markup that could
# break on a given platform.
_FOOTER_SEP = "\n\n— "


def build_footer_line(
    model: Optional[str] = None,
    served_model: Optional[str] = None,
    context_pct: Optional[float] = None,
    latency_s: Optional[float] = None,
) -> str:
    """Build a privacy-safe, per-reply runtime footer line.

    Renders only the fields that are available, e.g. ``gpt-4o · 38% ctx · 4.2s``.
    A missing field is omitted rather than shown as a placeholder, so a partial
    footer is always well-formed. Only the model name, context-window fill
    percentage and turn latency are surfaced — never tool args, URLs, paths or
    message content. Returns ``""`` when no field is available.

    Args:
        model: Configured model id (e.g. ``"gpt-4o"``).
        served_model: Deployment that actually served the turn, shown as
            ``model (served: X)`` when it differs from ``model`` (failover /
            routing visibility).
        context_pct: Session context-window fill, 0–100.
        latency_s: Turn latency in seconds.

    Returns:
        A single footer line (without the leading separator) or ``""``.
    """
    parts: list = []

    if model:
        model_str = str(model).strip()
        if model_str:
            served = str(served_model).strip() if served_model else ""
            if served and served != model_str:
                parts.append(f"{model_str} (served: {served})")
            else:
                parts.append(model_str)

    if context_pct is not None:
        try:
            pct = float(context_pct)
            if pct == pct and pct not in (float("inf"), float("-inf")):
                parts.append(f"{int(round(pct))}% ctx")
        except (TypeError, ValueError):
            pass

    if latency_s is not None:
        try:
            secs = float(latency_s)
            if secs == secs and secs >= 0 and secs not in (float("inf"), float("-inf")):
                parts.append(f"{secs:.1f}s")
        except (TypeError, ValueError):
            pass

    return " · ".join(parts)


def append_footer(reply: str, footer_line: str) -> str:
    """Append a footer line to a final reply, separated by a blank line.

    Returns ``reply`` unchanged when ``footer_line`` is empty. Only ever used on
    the final reply — never on partial/streamed frames.
    """
    if not footer_line:
        return reply
    return f"{reply}{_FOOTER_SEP}{footer_line}"


def strip_reasoning_tags(text: str) -> str:
    """Remove ``<think>``/``<reasoning>`` spans from streamed content.

    Complete blocks are removed entirely. A trailing *unclosed* opening tag
    (still being streamed) is also dropped so internal reasoning is never
    surfaced mid-stream.

    Args:
        text: Raw buffered content.

    Returns:
        Content with reasoning spans removed.
    """
    if not text:
        return text
    try:
        from praisonaiagents.utils.text_spans import remove_tag_spans
    except ImportError:  # Compatible with older standalone Core releases.
        return _REASONING_OPEN_RE.sub("", _REASONING_TAG_RE.sub("", text))
    return remove_tag_spans(text, r"(?:think|reasoning)\b", drop_unclosed=True)


class StreamingMode(Enum):
    """Streaming reply modes for bot channels."""
    
    OFF = "off"           # Current behavior (single final message, chunked)
    DRAFT = "draft"       # Send placeholder, edit in place with growing content
    PROGRESS = "progress" # Show compact status, then replace with final answer
    AUTO = "auto"         # DRAFT where the channel can edit, else status text, else OFF


@dataclass
class StreamingConfig:
    """Configuration for streaming bot replies."""
    
    mode: StreamingMode = StreamingMode.OFF
    min_interval: float = 1.5      # Minimum seconds between edits
    min_delta: int = 120           # Minimum characters before triggering edit
    placeholder_text: str = "🤔 Thinking..."
    progress_prefix: str = "🤔 "
    # Progress rendering style: "line" (default, single overwritten tool line)
    # or "feed" (bounded multi-line rolling status feed via the core compositor).
    progress_style: str = "line"
    progress_max_lines: int = 8    # Max trailing lines shown in feed style
    progress_max_line_chars: int = 120  # Per-line char cap in feed style
    # Flood-control / resilience for progressive edits
    disable_progressive_edits_after: int = 3  # Consecutive edit failures before giving up
    flood_backoff_factor: float = 2.0         # Multiply interval on each flood/429
    max_interval: float = 30.0                # Cap for the adaptively-widened interval
    strip_reasoning_tags: bool = True         # Strip <think>/<reasoning> from output
    # Opt-in privacy-safe activity surface (PROGRESS mode). When set, a curated
    # phrase keyed by tool *category* (see ``resolve_activity_category``) is
    # shown during an output-silent tool run instead of the raw tool name.
    # Empty/None => today's behaviour (renders "Running <tool>..."). Phrases are
    # the ONLY text surfaced; tool args/commands/URLs are never interpolated.
    activity_phrases: Optional[Dict[str, str]] = None
    show_todos: bool = False  # Show tasks added during this turn.
    # DRAFT mode: hold the first post until this many answer characters exist,
    # so fast turns send one final message and no empty "thinking" notification.
    stream_min_initial_chars: int = 0
    # Keep a posted preview visible at least this long before the final edit.
    stream_min_preview_dwell_ms: int = 0
    show_tool_progress: bool = True  # Render tool activity in progress mode.

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StreamingConfig":
        """Create config from dictionary (e.g., from YAML)."""
        mode_str = data.get("mode", "off")
        try:
            mode = StreamingMode(mode_str)
        except ValueError:
            logger.warning("Invalid streaming mode '%s', using 'off'", mode_str)
            mode = StreamingMode.OFF
        
        # Accept the curated phrase catalogue either inline as ``activity_phrases``
        # or under an ``activity_status`` block ({enabled, phrases}) matching the
        # documented bot-config shape. ``enabled: false`` disables the surface.
        activity_phrases: Optional[Dict[str, str]] = None
        raw_phrases = data.get("activity_phrases")
        activity_block = data.get("activity_status")
        if isinstance(activity_block, dict):
            if activity_block.get("enabled", True):
                raw_phrases = activity_block.get("phrases", raw_phrases)
            else:
                raw_phrases = None
        if isinstance(raw_phrases, dict) and raw_phrases:
            activity_phrases = {str(k): str(v) for k, v in raw_phrases.items()}
        
        return cls(
            mode=mode,
            min_interval=data.get("min_interval", 1.5),
            min_delta=data.get("min_delta", 120),
            placeholder_text=data.get("placeholder_text", "🤔 Thinking..."),
            progress_prefix=data.get("progress_prefix", "🤔 "),
            progress_style=data.get("progress_style", "line"),
            progress_max_lines=data.get("progress_max_lines", 8),
            progress_max_line_chars=data.get("progress_max_line_chars", 120),
            disable_progressive_edits_after=data.get("disable_progressive_edits_after", 3),
            flood_backoff_factor=data.get("flood_backoff_factor", 2.0),
            max_interval=data.get("max_interval", 30.0),
            strip_reasoning_tags=data.get("strip_reasoning_tags", True),
            activity_phrases=activity_phrases,
            show_todos=data.get("show_todos") is True,
            stream_min_initial_chars=max(0, int(data.get("stream_min_initial_chars") or 0)),
            stream_min_preview_dwell_ms=max(0, int(data.get("stream_min_preview_dwell_ms") or 0)),
            show_tool_progress=data.get("show_tool_progress", True) is True,
        )


def build_streaming_config(config: Any) -> Optional["StreamingConfig"]:
    """Derive a :class:`StreamingConfig` from a ``BotConfig``.

    Shared by every channel adapter (Telegram, Discord, Slack, …) so a
    configured ``streaming`` flag is wired to the same ``DraftStreamer`` engine
    identically everywhere, instead of each adapter re-deriving (or silently
    ignoring) the knob. Returns ``None`` when streaming is off so the caller's
    non-streaming path is unchanged.
    """
    if not getattr(config, "streaming", False):
        return None
    interval_ms = getattr(config, "stream_edit_interval_ms", 700) or 700
    return StreamingConfig(
        mode=StreamingMode.DRAFT,
        min_interval=interval_ms / 1000.0,
        min_delta=50,
    )


def channel_streaming_defaults(
    platform: str,
    streaming: Any,
    *,
    display: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Resolve the streaming defaults for a declared display tier."""
    options = {} if streaming is None else streaming
    if not isinstance(options, dict) or (display is None and "mode" in options):
        return None

    from ._registry import get_platform_descriptor

    tier = getattr(get_platform_descriptor(platform), "display_tier", None)
    if not isinstance(tier, str) or not tier:
        return None

    from praisonaiagents.bots.config import resolve_display_policy

    # Older supported core versions only accept platform and config.
    if "registered_tier" not in inspect.signature(resolve_display_policy).parameters:
        return None

    policy = resolve_display_policy(platform, display, registered_tier=tier)
    return {"mode": policy.streaming, **options, "show_tool_progress": policy.tool_progress == "inline"}


def configure_channel_streaming(
    adapter: Any, platform: str, streaming: Any, bot_config: Any,
) -> None:
    """Apply explicit streaming options or the registered channel's default."""
    if streaming is None and getattr(bot_config, "streaming", False):
        return  # The adapter already received the legacy BotConfig streaming flag.

    streaming = channel_streaming_defaults(platform, streaming) or streaming
    if isinstance(streaming, dict):
        streaming = StreamingConfig.from_dict(streaming)
    if streaming is not None:
        adapter.configure_streaming(streaming)


class BotAdapter(Protocol):
    """Protocol for bot adapters that support message editing."""
    
    @property
    def capabilities(self) -> Any:
        """Get channel capabilities."""
        ...
    
    async def send_message(self, channel_id: str, content: str) -> Any:
        """Send a new message and return message info."""
        ...
    
    async def edit_message(self, channel_id: str, message_id: str, content: str) -> Any:
        """Edit an existing message."""
        ...


class DraftStreamer:
    """
    Manages live draft updates for streaming bot replies.
    
    Subscribes to agent streaming events and progressively updates a bot message
    with growing content, respecting rate limits and coalescing updates.
    
    Usage:
        streamer = DraftStreamer(
            adapter=bot_adapter,
            channel_id="123456",
            config=StreamingConfig(mode=StreamingMode.DRAFT, min_interval=1.5)
        )
        
        # Start streaming
        message_id = await streamer.start()
        
        # Subscribe to agent events
        response = await agent.chat(
            prompt,
            stream_callback=streamer.on_event
        )
        
        # Finalize with complete response  
        await streamer.finalize(response)
    """
    
    def __init__(
        self,
        adapter: BotAdapter,
        channel_id: str,
        config: StreamingConfig,
        rate_limiter: Optional[Any] = None,
        platform: str = "",
        *,
        send_message: Optional[Callable[[str, str], Awaitable[Any]]] = None,
        send_follow_on: Optional[Callable[[str, str], Awaitable[Any]]] = None,
        thread_id: str = "",
        reply_to: str = "",
    ):
        self._adapter = adapter
        self._channel_id = channel_id
        self._send_override = send_message
        # Sends the chunks after the first one of a long answer.
        self._follow_on_override = send_follow_on
        # Where a stored answer goes that a later process sends.
        self._target = {"thread_id": str(thread_id or ""), "reply_to": str(reply_to or "")}
        self._config = config
        self._rate_limiter = rate_limiter
        self._platform = platform
        
        # State
        self._message_id: Optional[str] = None
        self._content_buffer = ""
        self._todo_labels: dict[int, str] = {}
        self._todo_lines: list[str] = []
        self._todo_dirty = False
        self._last_edit_time = 0.0
        self._last_content_length = 0
        self._current_tool: Optional[str] = None
        # Structured progress feed (feed style). Kept as a list of core
        # ProgressLine objects folded from typed stream events. ``_progress_dirty``
        # marks an unrendered advance so the rate-limit bypass fires only when the
        # feed actually changed, not for every text token thereafter.
        self._progress_lines: list = []
        self._progress_dirty = False
        self._is_finalized = False
        self._update_task: Optional[asyncio.Task] = None
        self._pending_update = False
        self._deferred = False  # First post held back by stream_min_initial_chars
        self._preview_shown_at = 0.0

        # Flood-control state for progressive edits
        self._fail_streak = 0
        self._progressive = True  # When False, fall back to a single final send
        
        # Check capabilities and degrade gracefully
        caps = getattr(adapter, 'capabilities', {})
        self._can_edit = caps.get('live_edit', True)  # Assume true for backward compat
        self._text_limit = caps.get('text_limit', 0) or 0  # 0 = unlimited
        self._edit_rate_limit = caps.get('edit_rate_limit', 0) or 0
        # Telegram measures its cap in UTF-16 units; default to codepoints.
        unit = getattr(getattr(adapter, 'platform_capabilities', None), 'length_unit', None)
        self._length_unit = unit if unit in ("codepoints", "utf16") else "codepoints"

        # Per-stream runtime interval. Adaptive backoff mutates this, NOT the
        # shared config, so a flood in one stream never leaks into others.
        self._current_min_interval = self._config.min_interval
        
        # Use the more restrictive rate limit between channel capability and config
        if self._edit_rate_limit > 0:
            self._current_min_interval = max(self._current_min_interval, self._edit_rate_limit)
        
        # Edit-less channels that declare ``supports_status_text`` (and back it
        # with ``set_status_text``) get the curated activity line as a textual
        # status instead of silence: degrade edit -> status-text -> off.
        pcaps = getattr(adapter, 'platform_capabilities', None)
        self._status_text_only = bool(
            not self._can_edit
            and self._config.mode in (StreamingMode.AUTO, StreamingMode.PROGRESS)
            and getattr(pcaps, 'supports_status_text', False) is True
            and callable(getattr(adapter, 'set_status_text', None))
        )
        self._last_status_text: Optional[str] = None
        if self._status_text_only:
            logger.info(
                "Channel %s can't edit; routing streaming mode '%s' to status text",
                channel_id, self._config.mode.value,
            )
            self._config = replace(self._config, mode=StreamingMode.PROGRESS)

        # Resolve AUTO to a concrete mode: stream where the channel can edit,
        # otherwise fall back to OFF. This makes "stream where supported" an
        # explicit, opt-in choice instead of every platform silently sitting on
        # OFF.
        if self._config.mode == StreamingMode.AUTO:
            resolved = StreamingMode.DRAFT if self._can_edit else StreamingMode.OFF
            # Degrading 'auto' to 'off' is logged at WARNING (like the explicit
            # degrade path below) so operators filtering info logs can still see
            # why a channel isn't streaming; resolving to draft stays at info.
            logger.log(
                logging.INFO if self._can_edit else logging.WARNING,
                "Channel %s streaming mode 'auto' resolved to '%s' (can_edit=%s)",
                channel_id, resolved.value, self._can_edit,
            )
            self._config = replace(self._config, mode=resolved)

        # Override config if channel doesn't support editing. Logged (not
        # silent) so operators can see why a channel isn't streaming.
        if (
            not self._can_edit
            and not self._status_text_only
            and self._config.mode != StreamingMode.OFF
        ):
            logger.warning(
                "Channel %s doesn't support live editing; degrading streaming "
                "mode '%s' to 'off'",
                channel_id, self._config.mode.value,
            )
            self._config = replace(self._config, mode=StreamingMode.OFF)
        
        logger.debug(
            "DraftStreamer initialized for channel %s, mode=%s, can_edit=%s, min_interval=%s",
            channel_id, self._config.mode, self._can_edit, self._current_min_interval
        )
    
    async def start(self) -> str:
        """Start streaming by sending initial placeholder message.
        
        Returns:
            Message ID of the placeholder message ("" when there is no
            placeholder: status-text mode or a deferred first post)
        """
        if self._config.mode == StreamingMode.OFF:
            raise ValueError("Cannot start streaming when mode is OFF")
        
        if self._status_text_only:
            # No placeholder message: the status line is the only live surface.
            self._message_id = ""
            self._last_edit_time = time.monotonic()
            try:
                await self._push_status_text(self._config.placeholder_text)
            except Exception as e:  # noqa: BLE001 - status is advisory; never break the turn
                self._handle_edit_failure(e)
            return self._message_id

        if self._config.mode == StreamingMode.DRAFT and self._config.stream_min_initial_chars > 0:
            # Defer the first post until there is something to read.
            self._deferred = True
            self._message_id = ""
            return self._message_id

        await self._post_initial(self._config.placeholder_text)
        logger.debug("DraftStreamer started, placeholder sent with message_id=%s", self._message_id)
        return self._message_id

    async def _post_initial(self, content: str, *, buffer_length: int = 0) -> None:
        """Send the first live message and record its id."""
        if self._rate_limiter:
            await self._rate_limiter.acquire(self._channel_id)
        from ._resilience import _sending_preview

        token = _sending_preview.set(True)
        try:
            message_info = await self._send_message(content)
        finally:
            _sending_preview.reset(token)

        # Extract message ID - adapt to different bot adapter formats
        if hasattr(message_info, 'message_id'):
            self._message_id = message_info.message_id
        elif isinstance(message_info, dict) and 'message_id' in message_info:
            self._message_id = message_info['message_id']
        elif hasattr(message_info, 'id'):
            self._message_id = str(message_info.id)
        else:
            # Fallback - try to extract from string representation
            self._message_id = str(message_info)

        self._deferred = False
        self._last_edit_time = self._preview_shown_at = time.monotonic()
        self._last_content_length = buffer_length

    async def _post_deferred(self) -> None:
        """Background first post once the deferred threshold is reached."""
        try:
            content, rendered_todos = self._render_content(), self._todo_lines
            if content is not None:
                await self._post_initial(content, buffer_length=len(self._content_buffer))
                self._todo_dirty = self._todo_lines != rendered_todos
        except Exception as e:  # noqa: BLE001 - finalize still delivers via fresh send
            self._handle_edit_failure(e)
        finally:
            self._pending_update = False

    async def _stop_update_task(self) -> None:
        """Stop background updates; let an in-flight first post land so it is not orphaned."""
        task = self._update_task
        if not task or task.done():
            return
        if self._deferred:
            await asyncio.gather(task, return_exceptions=True)
            return
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    async def _send_message(self, content: str, *, follow_on: bool = False) -> Any:
        override = (follow_on and self._follow_on_override) or self._send_override
        return await (override or self._adapter.send_message)(self._channel_id, content)

    async def _push_status_text(self, text: str) -> None:
        """Push a textual status line; skips unchanged lines (no API cost).

        Rate-limited like edits. Raises on adapter failure so callers apply the
        shared flood-control backoff (``_handle_edit_failure``).
        """
        text = redact_outbound_text(text, self._adapter)
        if text == self._last_status_text:
            return
        if self._rate_limiter:
            await self._rate_limiter.acquire(self._channel_id)
        await self._adapter.set_status_text(self._channel_id, text)
        self._last_status_text = text

    @property
    def _active(self) -> bool:
        """Whether a live surface (placeholder or status line) is in use."""
        return self._message_id is not None and (
            bool(self._message_id) or self._status_text_only or self._deferred
        )

    @property
    def _feed_style(self) -> bool:
        """Whether the multi-line rolling progress feed is enabled."""
        return (
            not self._status_text_only
            and self._config.mode == StreamingMode.PROGRESS
            and self._config.show_tool_progress
            and self._config.progress_style == "feed"
        )

    def _fold_progress_event(self, event: "StreamEvent") -> None:
        """Fold a stream event into the structured progress feed (feed style)."""
        from praisonaiagents.streaming.progress import merge_progress_line

        try:
            before = self._progress_lines
            self._progress_lines = merge_progress_line(before, event)
            if self._progress_lines != before:
                self._progress_dirty = True
        except Exception as e:  # never break streaming on a compositor error
            logger.debug("Progress feed merge failed: %s", e)

    async def on_event(self, event: "StreamEvent") -> None:
        """Stream event callback to handle progressive updates."""
        if self._is_finalized or not self._active:
            return
        
        # Import here to avoid circular imports
        from praisonaiagents.streaming.events import StreamEventType
        
        # The first piece of an answer comes as FIRST_TOKEN, the others as DELTA_TEXT.
        is_text = event.type in (StreamEventType.FIRST_TOKEN, StreamEventType.DELTA_TEXT)

        # Reasoning deltas are not answer text: never post them to the chat.
        if is_text and getattr(event, "is_reasoning", False):
            return

        if event.type == StreamEventType.TODO_UPDATED:
            if not self._config.show_todos or self._config.activity_phrases:
                return
            tool_name = (event.tool_call or {}).get("name")
            metadata = event.metadata or {}
            todos = metadata.get("todos", [])
            if tool_name not in ("todo_add", "todo_update") or not isinstance(todos, list):
                return
            if tool_name == "todo_add" and todos and isinstance(todos[-1], dict):
                # TodoTools appends its new row under the store lock before emitting.
                todo_id, task = todos[-1].get("id"), todos[-1].get("task")
                if type(todo_id) is int and isinstance(task, str) and task:
                    self._todo_labels[todo_id] = task
            elif tool_name == "todo_update":
                # Only the explicit rename belongs to this tool call; snapshot labels are shared.
                update = metadata.get("task_update")
                if isinstance(update, dict):
                    todo_id, task = update.get("id"), update.get("task")
                    if (
                        type(todo_id) is int and todo_id in self._todo_labels
                        and isinstance(task, str) and task
                    ):
                        self._todo_labels[todo_id] = task
            icons = {"in_progress": "⏳", "completed": "✅", "cancelled": "✕"}
            lines = [
                f"{icons.get(str(todo.get('status')), '◻️')} {self._todo_labels[todo['id']]}"
                for todo in todos
                if isinstance(todo, dict) and type(todo.get("id")) is int and todo["id"] in self._todo_labels
            ]
            if lines != self._todo_lines:
                self._todo_lines = lines
                self._todo_dirty = True
                await self._schedule_update()

        elif is_text and event.content:
            self._content_buffer += event.content
            await self._schedule_update()
            
        elif event.type in (StreamEventType.DELTA_TOOL_CALL, StreamEventType.TOOL_CALL_START) and event.tool_call:
            if self._config.mode == StreamingMode.PROGRESS and self._config.show_tool_progress:
                # Only the first delta of a streamed call carries the name; the
                # argument chunks after it have name=None and must not clear it.
                name = event.tool_call.get("name")
                if name:
                    self._current_tool = name
                elif self._current_tool is None:
                    self._current_tool = "unknown_tool"
                if self._feed_style:
                    self._fold_progress_event(event)
                await self._schedule_update()

        elif event.type in (
            StreamEventType.TOOL_CALL_END,
            StreamEventType.TOOL_CALL_RESULT,
            StreamEventType.TOOL_PROGRESS,
            StreamEventType.ERROR,
        ):
            # Completion/output/error markers only matter for the structured
            # feed; single-line style has no notion of per-step finishes. Folding
            # ERROR here is what flips a running line to the ✗ error glyph.
            if self._feed_style:
                self._fold_progress_event(event)
                await self._schedule_update()

        elif event.type == StreamEventType.STREAM_END:
            # Final update will be handled by finalize()
            pass
    
    async def _schedule_update(self) -> None:
        """Schedule a throttled update if conditions are met."""
        if (
            self._is_finalized
            or not self._active
            or not self._progressive
            or self._config.mode == StreamingMode.OFF
        ):
            return
        if self._pending_update:
            return  # Update already scheduled

        now = time.monotonic()
        elapsed = now - self._last_edit_time
        if self._deferred:
            text = self._content_buffer
            if self._config.strip_reasoning_tags:
                text = strip_reasoning_tags(text)
            if elapsed >= self._current_min_interval and (
                len(text.strip()) >= self._config.stream_min_initial_chars or self._todo_dirty
            ):
                self._pending_update = True
                self._update_task = asyncio.create_task(self._post_deferred())
            return
        content_delta = len(self._content_buffer) - self._last_content_length
        
        # Check if we should update based on time and content thresholds
        should_update = (
            elapsed >= self._current_min_interval and
            content_delta >= self._config.min_delta
        ) or self._todo_dirty or (
            # Bypass throttling for progress mode only when the display actually
            # advanced: a new tool label (line style) or an unrendered feed change
            # (feed style). Without the dirty gate, every later text token would
            # re-trigger an identical edit once any tool had run.
            self._config.mode == StreamingMode.PROGRESS
            and (
                (self._current_tool and not self._feed_style)
                or self._progress_dirty
            )
        )
        
        if not should_update:
            return
        
        self._pending_update = True
        
        # Calculate delay to respect min_interval
        delay = max(0, self._current_min_interval - elapsed)
        
        # Schedule update as background task to avoid blocking token stream
        async def _delayed_update():
            if delay > 0:
                await asyncio.sleep(delay)
            await self._perform_update()
            self._pending_update = False
            if self._todo_dirty:
                await self._schedule_update()
        
        # Schedule new update task
        self._update_task = asyncio.create_task(_delayed_update())
    
    def _activity_line(self, tool_name: str) -> str:
        """Render the progress line for a running tool.

        When a curated ``activity_phrases`` catalogue is configured, the line is
        drawn EXCLUSIVELY from that catalogue keyed by the tool's activity
        *category* (falling back to the ``default`` phrase). The raw tool name is
        never surfaced in that mode, closing the privacy footgun where tool
        identity/args could leak to chat. With no catalogue configured, behaviour
        is unchanged ("Running <tool>...").
        """
        phrases = self._config.activity_phrases
        if phrases:
            category = resolve_activity_category(tool_name)
            phrase = phrases.get(category) or phrases.get("default")
            # Opting in must NEVER silently restore the raw tool name: when a
            # partial catalogue lacks both the matched category and a ``default``
            # phrase, fall back to a safe generic line rather than the tool name.
            return f"{self._config.progress_prefix}{phrase or _SAFE_ACTIVITY_FALLBACK}"
        return f"{self._config.progress_prefix}Running {tool_name}..."

    def _render_content(self) -> Optional[str]:
        """Render the buffer for the current mode, applying reasoning stripping."""
        buffer = self._content_buffer
        if buffer and self._config.strip_reasoning_tags:
            buffer = strip_reasoning_tags(buffer)
        
        # Prepare content based on mode
        if self._config.mode == StreamingMode.DRAFT:
            content = buffer or self._config.placeholder_text
        elif self._config.mode == StreamingMode.PROGRESS:
            # When a curated catalogue is opted in, the raw feed (which folds tool
            # names/summaries/output into its lines) must not be rendered — that
            # would bypass the privacy-safe surface. Fall through to the curated
            # single-line ``_activity_line`` instead so only phrases are shown.
            if self._feed_style and self._progress_lines and not self._config.activity_phrases:
                from praisonaiagents.streaming.progress import render_progress

                content = render_progress(
                    self._progress_lines,
                    max_lines=self._config.progress_max_lines,
                    max_line_chars=self._config.progress_max_line_chars,
                )
                if not content:
                    content = self._config.placeholder_text
            elif self._current_tool:
                content = self._activity_line(self._current_tool)
            elif self._status_text_only:
                content = self._config.placeholder_text
            elif buffer:
                content = buffer
            else:
                content = self._config.placeholder_text
        else:
            return None  # Should not happen
        
        # Scrub secrets/credential-shaped tokens from the streamed draft before
        # it is edited into the live message (Issue #5055). Runs before the text
        # limit so a mask cannot be split across the truncation boundary. Passes
        # the adapter so an injected redactor / opt-out governs this seam too.
        content = redact_outbound_text(content, self._adapter)
        if self._todo_lines:
            todos = redact_outbound_text("\n".join(self._todo_lines), self._adapter)
            if self._text_limit > 0:
                # Keep most of the message budget available for the answer.
                todos = _fit_prefix(todos, max(0, self._text_limit // 2 - 2), self._length_unit)
            if todos:
                content = f"{todos}\n\n{content}"

        # Apply text limit if configured
        if self._text_limit > 0 and _calculate_length(content, self._length_unit) > self._text_limit:
            content = _fit_prefix(content, max(1, self._text_limit - 3), self._length_unit) + "..."
        
        return content
    
    async def _perform_update(self) -> None:
        """Perform the actual message edit with flood-control handling."""
        if not self._active or self._is_finalized or not self._progressive:
            return
        
        content = self._render_content()
        if content is None:
            return
        rendered_todos = self._todo_lines
        rendered_length = len(self._content_buffer)

        try:
            if self._status_text_only:
                # Same rate limiting and flood backoff as edits.
                await self._push_status_text(content)
            else:
                # Apply rate limiting
                if self._rate_limiter:
                    await self._rate_limiter.acquire(self._channel_id)

                # Perform edit
                await self._adapter.edit_message(self._channel_id, self._message_id, content)
            
            # Success - reset failure streak and update state
            self._fail_streak = 0
            self._last_edit_time = self._preview_shown_at = time.monotonic()
            self._last_content_length = rendered_length
            self._progress_dirty = False
            
            logger.debug(
                "DraftStreamer updated message %s, content_length=%d", 
                self._message_id, len(content)
            )
            
        except Exception as e:  # noqa: BLE001 - adapter boundary; classify & back off
            self._handle_edit_failure(e)
        finally:
            self._todo_dirty = self._todo_lines != rendered_todos
    
    def _handle_edit_failure(self, err: Exception) -> None:
        """Adaptively back off on recoverable edit failures.
        
        On flood/429/transient errors, widen the edit interval (capped) and
        track consecutive failures. After ``disable_progressive_edits_after``
        strikes, stop progressive editing so ``finalize`` delivers the full
        answer as a single final send.
        """
        from praisonai_bot.bots._resilience import is_recoverable_error
        
        # Mark the time so we don't immediately retry-flood
        self._last_edit_time = time.monotonic()
        
        if is_recoverable_error(err, self._platform):
            self._fail_streak += 1
            self._current_min_interval = min(
                self._current_min_interval * self._config.flood_backoff_factor,
                self._config.max_interval,
            )
            logger.warning(
                "DraftStreamer edit flood (streak=%d), widening interval to %.1fs: %s",
                self._fail_streak, self._current_min_interval, err,
            )
            if self._fail_streak >= self._config.disable_progressive_edits_after:
                self._progressive = False
                logger.info(
                    "DraftStreamer disabling progressive edits after %d failures; "
                    "falling back to final send only",
                    self._fail_streak,
                )
        else:
            logger.warning("DraftStreamer update failed (non-recoverable): %s", err)
    
    async def abort(self) -> None:
        """Stop pending updates and clear the draft without sending an answer."""
        if self._is_finalized:
            return
        self._is_finalized = True
        await self._stop_update_task()
        try:
            if self._status_text_only and self._last_status_text:
                await self._adapter.set_status_text(self._channel_id, "")
            elif self._message_id and not self._status_text_only:
                await self._adapter.delete_message(self._channel_id, self._message_id)
        except Exception as exc:
            logger.debug("DraftStreamer cleanup failed: %s", exc)

    def _stored(self, chunks: List[str]) -> Any:
        """Keep the answer in the adapter's outbound store until it is sent."""
        from ._outbound_resilience import OutboundResilienceMixin
        from ._resilience import stored_parts

        if isinstance(self._adapter, OutboundResilienceMixin):
            return self._adapter.stored_parts(chunks, channel_id=self._channel_id, **self._target)
        return stored_parts(None, self._platform, chunks)

    async def finalize(self, final_content: str) -> bool:
        """Finalize the draft and report whether all answer chunks were delivered."""
        if self._is_finalized or not self._active:
            return False
        
        self._is_finalized = True
        
        # Cancel any pending updates
        await self._stop_update_task()

        # Strip reasoning tags from the final answer too
        if final_content and self._config.strip_reasoning_tags:
            final_content = strip_reasoning_tags(final_content)
        
        # Scrub secrets before the final edit/send (Issue #5055). Idempotent, so
        # a caller that already redacted via ``fire_message_sending`` is
        # unaffected, while a caller that finalises directly (e.g. UnifiedDelivery)
        # still gets the safe-by-default guarantee. The adapter carries any
        # injected redactor / opt-out so one policy governs every outbound seam.
        final_content = redact_outbound_text(final_content, self._adapter)

        # Over-cap answers cannot be delivered as one edit/send (both fail with
        # "message too long" and the reply is lost). Edit the placeholder with
        # the first chunk and send the rest as follow-ons (Issue #6078).
        chunks = [final_content]
        if self._text_limit > 0 and _calculate_length(final_content, self._length_unit) > self._text_limit:
            chunks = enforce_hard_cap(
                chunk_message(final_content, self._text_limit, length_unit=self._length_unit),
                self._text_limit, length_unit=self._length_unit,
            )

        pcaps = getattr(self._adapter, "platform_capabilities", None)
        async with self._stored(chunks) as sent:
            # The file upload cannot preserve an explicit reply-to reference.
            if not self._target["reply_to"] and should_upload_as_file(chunks, pcaps):
                from ._outbound_media import deliver_long_reply_as_file

                if self._rate_limiter:
                    await self._rate_limiter.acquire(self._channel_id)
                caption = f"Full reply attached ({len(chunks)} parts)."
                thread_id = self._target.get("thread_id") or None
                uploaded = await deliver_long_reply_as_file(
                    self._adapter,
                    self._channel_id,
                    final_content,
                    chunks_count=len(chunks),
                    caps=pcaps,
                    caption=caption,
                    thread_id=thread_id,
                )
                if uploaded:
                    for _ in chunks:
                        await sent()
                    # Keep a posted preview readable for any remaining dwell before
                    # deleting or replacing it.
                    dwell = self._config.stream_min_preview_dwell_ms / 1000.0
                    if dwell > 0 and self._message_id and not self._status_text_only:
                        remaining = dwell - (time.monotonic() - self._preview_shown_at)
                        if remaining > 0:
                            await asyncio.sleep(remaining)
                    # Only remove or replace the interim placeholder after the file
                    # upload is confirmed so a failed upload never loses the reply.
                    if self._message_id and not self._status_text_only:
                        cleaned = False
                        if getattr(pcaps, "supports_delete", False) and callable(
                            getattr(self._adapter, "delete_message", None)
                        ):
                            try:
                                res = await self._adapter.delete_message(
                                    self._channel_id, self._message_id
                                )
                                cleaned = res is not False
                            except Exception as del_exc:  # noqa: BLE001 - best-effort cleanup
                                logger.debug(
                                    "DraftStreamer placeholder delete after file upload failed: %s",
                                    del_exc,
                                )
                        if not cleaned and callable(
                            getattr(self._adapter, "edit_message", None)
                        ):
                            try:
                                await self._adapter.edit_message(
                                    self._channel_id, self._message_id, caption
                                )
                            except Exception as edit_exc:  # noqa: BLE001 - best-effort cleanup
                                logger.debug(
                                    "DraftStreamer placeholder edit after file upload failed: %s",
                                    edit_exc,
                                )
                    if self._status_text_only and self._last_status_text:
                        try:
                            await self._adapter.set_status_text(self._channel_id, "")
                            self._last_status_text = ""
                        except Exception as e:  # noqa: BLE001 - status is advisory
                            logger.debug("DraftStreamer status clear failed: %s", e)
                    logger.debug(
                        "DraftStreamer finalized message %s as file attachment, final_length=%d, chunks=%d",
                        self._message_id, len(final_content), len(chunks),
                    )
                    return True

            # Keep a posted preview readable for the configured dwell before replacing it.
            dwell = self._config.stream_min_preview_dwell_ms / 1000.0
            if dwell > 0 and self._message_id and not self._status_text_only:
                remaining = dwell - (time.monotonic() - self._preview_shown_at)
                if remaining > 0:
                    await asyncio.sleep(remaining)

            if self._rate_limiter:
                await self._rate_limiter.acquire(self._channel_id)

            # Primary delivery: when progressive edits are still healthy, edit the
            # existing placeholder in place. When they were disabled by flooding, a
            # fresh edit is likely to fail too, so try the placeholder edit first
            # (to avoid leaving a stale "🤔 Thinking..." draft) and fall back to a
            # new send below.
            delivered = False
            # Status-text mode and a never-posted deferred draft have nothing to edit.
            if self._message_id and not self._status_text_only:
                try:
                    await self._adapter.edit_message(self._channel_id, self._message_id, chunks[0])
                    delivered = True
                    await sent()
                except Exception as e:  # noqa: BLE001 - adapter boundary; preserve final delivery
                    logger.warning("DraftStreamer final edit failed: %s", e)

            # Fallback: if the edit failed (or progressive editing was disabled by
            # flooding), deliver the full answer as a fresh send so the user ALWAYS
            # receives the completed answer regardless of the progressive path taken.
            if not delivered:
                try:
                    await self._send_message(chunks[0])
                    delivered = True
                except Exception as send_exc:  # noqa: BLE001 - last-resort delivery fallback
                    logger.warning(
                        "DraftStreamer final send fallback also failed: %s", send_exc
                    )

            # Follow-on chunks: adapters' send_message already retries and parks
            # exhausted sends in the DLQ, so do NOT wrap it again (a second retry
            # layer would re-send a chunk that is already parked -> duplicates).
            for chunk in chunks[1:]:
                if self._rate_limiter:
                    await self._rate_limiter.acquire(self._channel_id)
                try:
                    await self._send_message(chunk, follow_on=True)
                except Exception as chunk_exc:  # noqa: BLE001 - keep delivering remaining chunks
                    delivered = False
                    logger.warning("DraftStreamer follow-on chunk send failed: %s", chunk_exc)

        # Clear the status line so a finished turn no longer looks busy. Runs
        # after delivery so it can never delay or block the answer.
        if self._status_text_only and self._last_status_text:
            try:
                await self._adapter.set_status_text(self._channel_id, "")
                self._last_status_text = ""
            except Exception as e:  # noqa: BLE001 - status is advisory
                logger.debug("DraftStreamer status clear failed: %s", e)

        logger.debug(
            "DraftStreamer finalized message %s, final_length=%d, progressive=%s, delivered=%s",
            self._message_id, len(final_content), self._progressive, delivered
        )
        return delivered
    
    @property
    def is_streaming(self) -> bool:
        """Check if streaming is active."""
        return bool(self._active and not self._is_finalized)
    
    @property
    def has_content(self) -> bool:
        """Check if any content has been collected."""
        return bool(self._content_buffer.strip())
