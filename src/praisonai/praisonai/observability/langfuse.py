"""
Langfuse TraceSinkProtocol Implementation for PraisonAI.

Provides LangfuseSink adapter that implements TraceSinkProtocol from the core SDK,
enabling observability integration with Langfuse for agent traces, tool calls, and errors.

Architecture:
- Core SDK (praisonaiagents): Defines TraceSinkProtocol
- Wrapper (praisonai): Implements LangfuseSink adapter (this file)
- Pattern: Protocol-driven design per AGENTS.md §4.1
"""

import contextvars
import json
import logging
import os
import threading
import time
import uuid
import weakref
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from praisonaiagents.trace.protocol import ActionEvent, ActionEventType, TraceSinkProtocol
from praisonaiagents.trace.context_events import ContextEvent, ContextEventType, ContextTraceSinkProtocol

logger = logging.getLogger("observability.langfuse")


@dataclass
class LangfuseSinkConfig:
    """
    Configuration for Langfuse trace sink.
    
    Follows the False=disabled, True=defaults, Config=custom pattern from AGENTS.md §5.2.
    
    Fields not explicitly provided are filled from environment variables:
      LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_HOST (or LANGFUSE_BASE_URL).
    """
    public_key: str = ""
    secret_key: str = ""
    host: str = ""
    flush_at: int = 20
    flush_interval: float = 10.0
    enabled: bool = True
    
    def __post_init__(self):
        """Fill missing fields from environment variables."""
        import os
        if not self.public_key:
            self.public_key = os.getenv("LANGFUSE_PUBLIC_KEY", "")
        if not self.secret_key:
            self.secret_key = os.getenv("LANGFUSE_SECRET_KEY", "")
        if not self.host:
            self.host = os.getenv(
                "LANGFUSE_HOST",
                os.getenv("LANGFUSE_BASE_URL", "https://cloud.langfuse.com"),
            )


class LangfuseSink:
    """
    TraceSinkProtocol implementation for Langfuse.
    
    Maps PraisonAI ActionEvents to Langfuse v3+ observation API:
    - AGENT_START -> start_observation(as_type="span") for trace and root span
    - AGENT_END -> observation.update() + observation.end()
    - TOOL_START -> start_observation(as_type="span") for child span
    - TOOL_END -> observation.update() + observation.end()
    - ERROR -> start_observation(as_type="event", level="ERROR")
    - OUTPUT -> start_observation(as_type="event")
    
    Thread-safe: langfuse.Langfuse handles its own batching and thread safety.
    """
    
    __slots__ = ("_config", "_client", "_traces", "_spans", "_tool_stacks", "_lock", "_closed", "_metadata")
    
    def __init__(self, config: Optional[LangfuseSinkConfig] = None, metadata: Optional[Dict[str, Any]] = None):
        self._config = config or LangfuseSinkConfig()
        self._client: Optional[Any] = None  # Lazy-loaded langfuse.Langfuse
        self._traces: Dict[str, Any] = {}  # agent_name -> trace observation
        self._metadata = metadata or {}  # Additional metadata for traces
        self._spans: Dict[str, Any] = {}   # agent_key -> root span
        # (agent_key, tool_name) -> stack of in-flight tool spans
        self._tool_stacks: Dict[Tuple[str, str], List[Any]] = defaultdict(list)
        self._lock = threading.Lock()
        self._closed = False
        
        if self._config.enabled:
            self._initialize_client()
    
    def _initialize_client(self) -> None:
        """Lazy import and initialize Langfuse client."""
        try:
            import langfuse
            
            # Validate config
            if not (self._config.public_key and self._config.secret_key):
                raise ValueError(
                    "Langfuse credentials missing. Set LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY "
                    "environment variables or pass them to LangfuseSinkConfig."
                )
            
            self._client = langfuse.Langfuse(
                public_key=self._config.public_key,
                secret_key=self._config.secret_key,
                host=self._config.host,
                flush_at=self._config.flush_at,
                flush_interval=self._config.flush_interval,
            )
            
        except ImportError:
            raise ImportError(
                "Langfuse is not installed. Install with: pip install praisonai[langfuse]"
            )
    
    def emit(self, event: ActionEvent) -> None:
        """Emit an action event to Langfuse."""
        if not self._config.enabled or self._closed or not self._client:
            return
        
        try:
            with self._lock:
                self._handle_event(event)
        except Exception as e:
            # Don't let observability errors break agent execution
            logger.exception("LangfuseSink error")
    
    def _handle_event(self, event: ActionEvent) -> None:
        """Handle a single ActionEvent (called under lock)."""
        event_type = event.event_type
        agent_name = event.agent_name or "unknown-agent"
        
        if event_type == ActionEventType.AGENT_START.value:
            self._handle_agent_start(event, agent_name)
        elif event_type == ActionEventType.AGENT_END.value:
            self._handle_agent_end(event, agent_name)
        elif event_type == ActionEventType.TOOL_START.value:
            self._handle_tool_start(event, agent_name)
        elif event_type == ActionEventType.TOOL_END.value:
            self._handle_tool_end(event, agent_name)
        elif event_type == ActionEventType.ERROR.value:
            self._handle_error(event, agent_name)
        elif event_type == ActionEventType.OUTPUT.value:
            self._handle_output(event, agent_name)
    
    def _handle_agent_start(self, event: ActionEvent, agent_name: str) -> None:
        """Handle AGENT_START -> create trace observation and root span."""
        # Create root span observation (trace is implicit in v3+)
        trace_name = f"agent-run-{agent_name}"
        trace_input = event.metadata.get("input") if event.metadata else None
        
        # Use unique agent key combining agent_id and name for collision safety
        agent_key = f"{event.agent_id or agent_name}-{agent_name}"
        
        # Merge flow correlation metadata with agent metadata
        agent_metadata = {
            "agent_id": event.agent_id,
            "agent_name": agent_name,
            "schema_version": event.schema_version,
            **(event.metadata if event.metadata else {}),
            **self._metadata  # Include flow correlation metadata
        }
        
        span = self._client.start_observation(
            name=trace_name,
            as_type="span",
            input=trace_input,
            metadata=agent_metadata,
        )
        # Store both trace and span reference with unique key
        self._traces[agent_key] = span  # Root span serves as trace reference
        self._spans[agent_key] = span
    
    def _handle_agent_end(self, event: ActionEvent, agent_name: str) -> None:
        """Handle AGENT_END -> end root span observation."""
        agent_key = f"{event.agent_id or agent_name}-{agent_name}"
        # End and clear any dangling tool spans for this agent
        for stack_key, stack in list(self._tool_stacks.items()):
            if stack_key[0] != agent_key:
                continue
            while stack:
                try:
                    stack.pop().end()
                except Exception:
                    logger.exception("LangfuseSink: failed to close dangling tool span for %s", stack_key[1])
            self._tool_stacks.pop(stack_key, None)
        span = self._spans.get(agent_key)
        if span:
            span.update(
                output=event.metadata.get("output") if event.metadata else None,
                status_message=event.status or "completed",
                level="ERROR" if event.status == "error" else "DEFAULT",
            )
            span.end()
            # Clean up
            self._spans.pop(agent_key, None)
            self._traces.pop(agent_key, None)
    
    def _handle_tool_start(self, event: ActionEvent, agent_name: str) -> None:
        """Handle TOOL_START -> create child span observation."""
        agent_key = f"{event.agent_id or agent_name}-{agent_name}"
        parent_span = self._spans.get(agent_key)
        if not parent_span:
            return
        
        tool_name = event.tool_name or "unknown-tool"
        
        # Merge flow correlation metadata with tool metadata
        tool_metadata = {
            "tool_name": tool_name,
            "agent_name": agent_name,
            **(event.metadata if event.metadata else {}),
            **self._metadata  # Include flow correlation metadata
        }
        
        tool_span = self._client.start_observation(
            name=tool_name,
            as_type="span",
            input=event.tool_args,
            metadata=tool_metadata,
        )
        
        # Push to stack for LIFO correlation
        self._tool_stacks[(agent_key, tool_name)].append(tool_span)
    
    def _handle_tool_end(self, event: ActionEvent, agent_name: str) -> None:
        """Handle TOOL_END -> end tool span observation."""
        agent_key = f"{event.agent_id or agent_name}-{agent_name}"
        tool_name = event.tool_name or "unknown-tool"
        stack = self._tool_stacks.get((agent_key, tool_name))
        if not stack:
            return
        tool_span = stack.pop()
        if not stack:
            self._tool_stacks.pop((agent_key, tool_name), None)
        try:
            tool_span.update(
                output=event.tool_result_summary,
                status_message=event.status or "completed",
                level="ERROR" if event.status == "error" else "DEFAULT",
                metadata={
                    "duration_ms": event.duration_ms,
                    **(event.metadata if event.metadata else {}),
                }
            )
            tool_span.end()
        except Exception as e:
            # Use logging instead of print
            logger.exception("LangfuseSink: failed to finalize tool span %r", tool_name)
    
    def _handle_error(self, event: ActionEvent, agent_name: str) -> None:
        """Handle ERROR -> create error event observation."""
        agent_key = f"{event.agent_id or agent_name}-{agent_name}"
        
        # Include flow correlation metadata in error events
        error_metadata = {
            "agent_name": agent_name,
            "error_type": type(event.error_message).__name__ if hasattr(event.error_message, '__class__') else "str",
            **(event.metadata if event.metadata else {}),
            **self._metadata  # Include flow correlation metadata
        }
        
        error_event = self._client.start_observation(
            name="error",
            as_type="event",
            level="ERROR",
            status_message=event.error_message,
            input=event.tool_args,
            metadata=error_metadata,
        )
        error_event.end()
    
    def _handle_output(self, event: ActionEvent, agent_name: str) -> None:
        """Handle OUTPUT -> create output event observation."""
        # Include flow correlation metadata in output events
        output_metadata = {
            "agent_name": agent_name,
            "output_type": "agent_output",
            **(event.metadata if event.metadata else {}),
            **self._metadata  # Include flow correlation metadata
        }
        
        output_event = self._client.start_observation(
            name="output",
            as_type="event",
            output=event.tool_result_summary,
            metadata=output_metadata,
        )
        output_event.end()
    
    def flush(self) -> None:
        """Flush any buffered events."""
        if self._client and not self._closed:
            try:
                self._client.flush()
            except Exception as e:
                logger.exception("LangfuseSink flush error")
    
    def close(self) -> None:
        """Close the sink and release resources."""
        if not self._closed:
            # Flush before marking closed, so flush() guard passes
            self.flush()
            self._closed = True
            if self._client:
                try:
                    # Close any remaining spans
                    with self._lock:
                        # End any in-flight tool spans
                        for stack in self._tool_stacks.values():
                            while stack:
                                try:
                                    stack.pop().end()
                                except Exception:
                                    pass
                        self._tool_stacks.clear()
                        
                        # End root spans
                        for span in self._spans.values():
                            try:
                                span.end()
                            except Exception:
                                pass
                        self._spans.clear()
                        self._traces.clear()
                except Exception:
                    logger.exception("LangfuseSink close cleanup failed")
    
    def context_sink(self) -> "ContextTraceSinkProtocol":
        """Return a ContextTraceSinkProtocol that forwards to this sink."""
        return _ContextToActionBridge(self)


# ---------------------------------------------------------------------------
# Process-wide observability owner
# ---------------------------------------------------------------------------
# Langfuse setup (sink + context emitter) lives here so flow helpers, hooks and
# other entry points share one lazily initialised instance and one env surface.

_observability_lock = threading.Lock()
_sink: Optional[LangfuseSink] = None
_context_emitter: Optional[Any] = None
_context_bridge: Optional[Any] = None
_active_run_key_var: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "praisonai_langfuse_run_key", default=None
)
_run_key_stack_var: contextvars.ContextVar[tuple["_RunKeyInstall", ...]] = contextvars.ContextVar(
    "praisonai_langfuse_run_keys", default=()
)
_run_key_base_var: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "praisonai_langfuse_run_key_base", default=None
)
_permanent_install_var: contextvars.ContextVar[tuple["_PermanentInstall", ...]] = contextvars.ContextVar(
    "praisonai_langfuse_permanent", default=()
)
_shared_install_var: contextvars.ContextVar[tuple["_SharedLangfuseInstall", ...]] = contextvars.ContextVar(
    "praisonai_langfuse_shared_install", default=()
)
_pending_shared_resets_var: contextvars.ContextVar[tuple["_SharedLangfuseInstall", ...]] = contextvars.ContextVar(
    "praisonai_langfuse_pending_shared_resets", default=()
)
_fanout_attachments: Dict[int, Any] = {}


class _ContextSinkFanout:
    """ContextTraceSink that forwards events to several sinks.

    Used when another active emitter (for example the replay recorder) already
    owns the current context: its sink stays in place and Langfuse is attached
    alongside it so both destinations receive the same event stream. The
    owner-managed primary sink is the only one closed by :meth:`close`; the
    attached Langfuse bridge is process-wide and must stay reusable.
    """

    __slots__ = ("_sinks",)

    def __init__(self, *sinks: Any):
        self._sinks = tuple(sinks)

    def emit(self, event: Any) -> None:
        for sink in self._sinks:
            try:
                sink.emit(event)
            except Exception:  # noqa: BLE001 -- tracing must not crash agent work
                logger.debug(
                    "Context trace sink failed to emit %s",
                    getattr(event, "event_type", None),
                    exc_info=True,
                )

    def flush(self) -> None:
        for sink in self._sinks:
            try:
                sink.flush()
            except Exception:  # noqa: BLE001
                logger.debug("Context trace sink flush failed", exc_info=True)

    def close(self) -> None:
        if self._sinks:
            try:
                self._sinks[0].close()
            except Exception:  # noqa: BLE001
                logger.debug("Context trace sink close failed", exc_info=True)


def _emitter_weakref(emitter: Any):
    """Weak reference to an emitter, with a strong fallback if unsupported."""
    try:
        return weakref.ref(emitter)
    except TypeError:
        return lambda: emitter


class _FanoutAttachment:
    """Reference-counted Langfuse fanout attached to a shared active emitter."""

    __slots__ = ("_emitter_ref", "previous_sink", "fanout", "refcount", "permanent")

    def __init__(
        self,
        emitter: Any,
        previous_sink: Any,
        fanout: Any,
        *,
        permanent: bool = False,
    ) -> None:
        self._emitter_ref = _emitter_weakref(emitter)
        self.previous_sink = previous_sink
        self.fanout = fanout
        self.refcount = 1
        self.permanent = permanent

    @property
    def emitter(self) -> Any:
        return self._emitter_ref()


class _PermanentInstall:
    """A context-local permanent Langfuse installation.

    Tied to the emitter that was active when ``install_context_emitter()`` ran so
    that an outer scope resetting the context emitter (e.g. leaving ``record()``)
    invalidates the installation instead of leaving a sticky flag behind. The
    emitter reference is weak so finished recordings are not kept alive by the
    permanent marker.
    """

    __slots__ = ("_emitter_ref", "attachment")

    def __init__(self, emitter: Any, attachment: Optional["_FanoutAttachment"] = None) -> None:
        self._emitter_ref = _emitter_weakref(emitter)
        self.attachment = attachment

    @property
    def emitter(self) -> Any:
        return self._emitter_ref()


class _SharedLangfuseInstall:
    """Context-local holder for the cached Langfuse emitter's reset token.

    Multiple overlapping activations in the same context may share the cached
    emitter; the token is reset only when the last activation releases it, so
    out-of-order explicit finalization does not disable an emitter still used
    by another run.
    """

    __slots__ = ("emitter", "token", "reset_emitter", "active_ids")

    def __init__(self, emitter: Any, token: Any, reset_emitter: Any, active_ids: frozenset) -> None:
        self.emitter = emitter
        self.token = token
        self.reset_emitter = reset_emitter
        self.active_ids = active_ids


class _RunKeyInstall:
    """Context-local active run-key record.

    Tokens from ``ContextVar.set`` can only undo the latest set in LIFO order;
    an older activation finalized first would overwrite a newer run's key.
    Keeping a stack lets restore drop the finished record without touching the
    key while a newer activation is still active.
    """

    __slots__ = ("install_id", "key")

    def __init__(self, install_id: str, key: str) -> None:
        self.install_id = install_id
        self.key = key


def _install_run_key() -> str:
    """Push a fresh run key and return its activation id."""
    install_id = uuid.uuid4().hex
    records = _run_key_stack_var.get()
    if not records:
        _run_key_base_var.set(_active_run_key_var.get())
    key = uuid.uuid4().hex
    _run_key_stack_var.set((*records, _RunKeyInstall(install_id, key)))
    _active_run_key_var.set(key)
    return install_id


def _release_run_key(install_id: str) -> None:
    """Drop one run-key activation, preserving any newer active key."""
    records = list(_run_key_stack_var.get())
    found_index = None
    for index in range(len(records) - 1, -1, -1):
        if records[index].install_id == install_id:
            found_index = index
            break
    if found_index is None:
        logger.debug("Langfuse run-key activation belongs to another context")
        return
    was_top = found_index == len(records) - 1
    remaining = tuple(records[:found_index] + records[found_index + 1 :])
    _run_key_stack_var.set(remaining)
    if not was_top:
        return
    if remaining:
        _active_run_key_var.set(remaining[-1].key)
    else:
        _active_run_key_var.set(_run_key_base_var.get())
        _run_key_base_var.set(None)


def _find_permanent_install(emitter: Any) -> Optional["_PermanentInstall"]:
    if emitter is None:
        return None
    for permanent in _permanent_install_var.get():
        if permanent.emitter is emitter:
            return permanent
    return None


def _set_permanent_install(marker: "_PermanentInstall") -> None:
    """Record a permanent marker without dropping markers for other emitters."""
    existing = _permanent_install_var.get()
    kept = tuple(
        permanent
        for permanent in existing
        if permanent.emitter is not None and permanent.emitter is not marker.emitter
    )
    _permanent_install_var.set(kept + (marker,))


def _cleanup_stale_permanent_install() -> None:
    """Release permanent installs whose target emitter has been collected."""
    installs = _permanent_install_var.get()
    if not installs:
        return
    live = []
    dead = []
    for permanent in installs:
        if permanent.emitter is None:
            dead.append(permanent)
        else:
            live.append(permanent)
    if not dead:
        return
    for permanent in dead:
        if permanent.attachment is not None:
            _release_fanout_attachment(permanent.attachment)
    _permanent_install_var.set(tuple(live))


def _purge_dead_fanout_attachments_locked() -> None:
    """Remove attachment tracking for emitters that no longer exist."""
    for key in [key for key, att in _fanout_attachments.items() if att.emitter is None]:
        _fanout_attachments.pop(key, None)


def _current_context_emitter() -> Any:
    try:
        from praisonaiagents.trace.context_events import get_context_emitter

        return get_context_emitter()
    except Exception:  # noqa: BLE001 -- older core without the accessor
        return None


def _reset_shared_install_token(install: _SharedLangfuseInstall) -> Any:
    """Reset one shared-install token and return the current context emitter."""
    try:
        install.reset_emitter(install.token)
    except (LookupError, ValueError):
        logger.debug("Context emitter token belongs to another context", exc_info=True)
    return _current_context_emitter()


def _resolve_pending_shared_resets(current_emitter: Any) -> Any:
    """Apply deferred shared-install token resets once their scope is current."""
    active_records = _shared_install_var.get()
    while True:
        pending = list(_pending_shared_resets_var.get())
        match_index = None
        for index in range(len(pending) - 1, -1, -1):
            record = pending[index]
            if record.emitter is not current_emitter:
                continue
            if any(active.emitter is record.emitter for active in active_records):
                continue
            match_index = index
            break
        if match_index is None:
            return current_emitter
        record = pending.pop(match_index)
        _pending_shared_resets_var.set(tuple(pending))
        if _find_permanent_install(record.emitter) is not None:
            return current_emitter
        current_emitter = _reset_shared_install_token(record)
        active_records = _shared_install_var.get()


def _release_shared_install(install_id: str, emitter: Any, reset_emitter: Any) -> None:
    with _observability_lock:
        records = list(_shared_install_var.get())
        found_index = None
        for index in range(len(records) - 1, -1, -1):
            if install_id in records[index].active_ids:
                found_index = index
                break
        if found_index is None:
            return
        install = records[found_index]
        remaining = install.active_ids - {install_id}
        if remaining:
            records[found_index] = _SharedLangfuseInstall(
                install.emitter, install.token, install.reset_emitter, remaining
            )
            _shared_install_var.set(tuple(records))
            return
        del records[found_index]
        _shared_install_var.set(tuple(records))
        is_top_record = found_index == len(records)

    current_emitter = _current_context_emitter()
    if not is_top_record or current_emitter is not install.emitter:
        # A newer scope (recorder, or another shared install) is on top of the
        # context-var stack; resetting this token now would overwrite it.
        pending = _pending_shared_resets_var.get()
        _pending_shared_resets_var.set(pending + (install,))
        return
    if _find_permanent_install(install.emitter) is not None:
        return
    current_emitter = _reset_shared_install_token(install)
    _resolve_pending_shared_resets(current_emitter)


class ContextEmitterActivation:
    """Handle returned from a run-scoped context-emitter installation.

    ``restore()`` undoes the installation without closing any sink: it resets
    the contextvar token when Langfuse installed its own emitter, releases its
    reference to a shared fanout attachment, and restores the previous sink
    only after the last active run releases the emitter.
    """

    __slots__ = (
        "emitter",
        "_token",
        "_attachment",
        "_reset_emitter",
        "_shared_install_id",
        "_run_key_id",
    )

    def __init__(
        self,
        emitter: Any,
        *,
        token: Any = None,
        attachment: Any = None,
        reset_emitter: Any = None,
        shared_install_id: Any = None,
        run_key_id: Any = None,
    ) -> None:
        self.emitter = emitter
        self._token = token
        self._attachment = attachment
        self._reset_emitter = reset_emitter
        self._shared_install_id = shared_install_id
        self._run_key_id = run_key_id

    def restore(self) -> None:
        if self._attachment is not None:
            _release_fanout_attachment(self._attachment)
            self._attachment = None
        if self._token is not None:
            # A permanent Langfuse installation for THIS emitter must survive
            # teardown of an earlier temporary activation that installed it.
            if _find_permanent_install(self.emitter) is None:
                try:
                    self._reset_emitter(self._token)
                except (LookupError, ValueError):
                    # Finalized from a different context than the one that installed it.
                    logger.debug("Context emitter token belongs to another context", exc_info=True)
            self._token = None
        if self._shared_install_id is not None:
            _release_shared_install(self._shared_install_id, self.emitter, self._reset_emitter)
            self._shared_install_id = None
        if self._run_key_id is not None:
            _release_run_key(self._run_key_id)
            self._run_key_id = None


def _get_context_bridge(sink: Any) -> Any:
    """Return the cached ContextTraceSink bridge for ``sink``."""
    global _context_bridge
    with _observability_lock:
        if _context_bridge is None:
            _context_bridge = sink.context_sink()
        return _context_bridge


def get_sink(*, force: bool = False) -> Optional[LangfuseSink]:
    """Return the cached Langfuse sink when ``PRAISONAI_OBSERVE=langfuse``.

    Returns ``None`` when observability is disabled or the optional ``langfuse``
    package is not installed. ``force=True`` lets an explicit CLI ``--observe
    langfuse`` flag opt in without requiring the env var. The sink is created
    once per process under a lock.
    """
    if not force and os.getenv("PRAISONAI_OBSERVE", "") != "langfuse":
        return None

    global _sink
    with _observability_lock:
        if _sink is None:
            try:
                _sink = LangfuseSink()
            except ImportError:
                logger.debug(
                    "Langfuse package not installed; skipping observability setup",
                    exc_info=True,
                )
                return None
        return _sink


def _contains_sink(sink: Any, target: Any) -> bool:
    if sink is target:
        return True
    return any(_contains_sink(child, target) for child in getattr(sink, "_sinks", ()))


def _swap_emitter_sink(emitter: Any, new_sink: Any) -> None:
    lock = getattr(emitter, "_lock", None)
    if lock is not None:
        with lock:
            emitter._sink = new_sink
    else:
        emitter._sink = new_sink


def _release_fanout_attachment(attachment: _FanoutAttachment) -> None:
    with _observability_lock:
        attachment.refcount -= 1
        if attachment.refcount > 0:
            return
        emitter = attachment.emitter
        if emitter is not None and _fanout_attachments.get(id(emitter)) is attachment:
            _fanout_attachments.pop(id(emitter), None)
        if emitter is None:
            return
        lock = getattr(emitter, "_lock", None)

        def _restore_sink() -> None:
            if getattr(emitter, "_sink", None) is attachment.fanout:
                emitter._sink = attachment.previous_sink

        if lock is not None:
            with lock:
                _restore_sink()
        else:
            _restore_sink()


def _activate_context_emitter(*, run_scoped: bool, force: bool = False) -> Optional[ContextEmitterActivation]:
    sink = get_sink(force=force)
    if sink is None:
        return None

    try:
        from praisonaiagents.trace.context_events import (
            ContextTraceEmitter,
            reset_context_emitter,
            set_context_emitter,
        )
        from praisonaiagents.trace.context_events import (
            get_context_emitter as get_active_context_emitter,
        )
    except ImportError:
        logger.debug(
            "Context trace emitter unavailable; skipping Langfuse observability setup",
            exc_info=True,
        )
        return None

    bridge = _get_context_bridge(sink)
    global _context_emitter
    with _observability_lock:
        if _context_emitter is None:
            _context_emitter = ContextTraceEmitter(sink=bridge, enabled=True)
        langfuse_emitter = _context_emitter

    try:
        current = get_active_context_emitter()
    except Exception:  # noqa: BLE001 -- missing accessor on older cores
        current = None

    current = _resolve_pending_shared_resets(current)
    _cleanup_stale_permanent_install()
    with _observability_lock:
        _purge_dead_fanout_attachments_locked()

    run_key_id = None
    if run_scoped:
        # Every activation gets its own identity so overlapping runs sharing an
        # emitter (or the process-wide Langfuse sink) cannot overwrite each
        # other's agent spans. _install_run_key keeps restore order-safe: an
        # older run finalizing first must not reset a newer run's active key.
        run_key_id = _install_run_key()

    def _make_activation(emitter: Any, **kwargs: Any) -> ContextEmitterActivation:
        return ContextEmitterActivation(
            emitter,
            run_key_id=run_key_id,
            **kwargs,
        )

    permanent_marker = None
    if not run_scoped:
        # Permanent installation is context-local and tied to the emitter it
        # was paired with; leaving an outer scope that resets that emitter
        # invalidates the marker on the next activation.
        permanent_marker = _PermanentInstall(current if current is not None else langfuse_emitter)

    shared_install_id = None
    if current is langfuse_emitter:
        if permanent_marker is not None:
            _set_permanent_install(permanent_marker)
        if run_scoped:
            install_id = uuid.uuid4().hex
            with _observability_lock:
                records = list(_shared_install_var.get())
                for index in range(len(records) - 1, -1, -1):
                    install = records[index]
                    if install.emitter is langfuse_emitter:
                        records[index] = _SharedLangfuseInstall(
                            install.emitter,
                            install.token,
                            install.reset_emitter,
                            install.active_ids | {install_id},
                        )
                        _shared_install_var.set(tuple(records))
                        shared_install_id = install_id
                        break
        return _make_activation(
            langfuse_emitter,
            shared_install_id=shared_install_id,
            reset_emitter=reset_context_emitter if shared_install_id else None,
        )

    if current is None or not getattr(current, "enabled", False):
        if run_scoped:
            token = set_context_emitter(langfuse_emitter)
            install_id = uuid.uuid4().hex
            records = list(_shared_install_var.get())
            records.append(
                _SharedLangfuseInstall(
                    langfuse_emitter,
                    token,
                    reset_context_emitter,
                    frozenset({install_id}),
                )
            )
            _shared_install_var.set(tuple(records))
            return _make_activation(
                langfuse_emitter,
                reset_emitter=reset_context_emitter,
                shared_install_id=install_id,
            )
        # Permanent installation: install without a restorable token.
        set_context_emitter(langfuse_emitter)
        _set_permanent_install(_PermanentInstall(langfuse_emitter))
        return _make_activation(langfuse_emitter)

    # Another active emitter owns this context (e.g. replay recorder). Keep its
    # sequence/session state intact and attach Langfuse via a sink fanout.
    attachment = None
    with _observability_lock:
        # Read the current sink under the same lock that guards fanout
        # installation/tracking so two threads sharing one emitter cannot
        # install competing fanouts from stale sink snapshots.
        previous_sink = getattr(current, "_sink", None)
        chosen_attachment = None
        if previous_sink is not None:
            tracked = _fanout_attachments.get(id(current))
            tracked_valid = (
                tracked is not None
                and tracked.emitter is current
                and _contains_sink(previous_sink, tracked.fanout)
            )
            if not _contains_sink(previous_sink, bridge):
                fanout = _ContextSinkFanout(previous_sink, bridge)
                _swap_emitter_sink(current, fanout)
                new_attachment = _FanoutAttachment(
                    current, previous_sink, fanout, permanent=not run_scoped
                )
                _fanout_attachments[id(current)] = new_attachment
                if run_scoped:
                    attachment = new_attachment
                else:
                    chosen_attachment = new_attachment
            elif tracked_valid:
                if run_scoped:
                    tracked.refcount += 1
                    attachment = tracked
                elif not tracked.permanent:
                    # Permanent installation holds one reference that temporary
                    # run teardown never releases.
                    tracked.permanent = True
                    tracked.refcount += 1
                    chosen_attachment = tracked
                else:
                    chosen_attachment = tracked
        if permanent_marker is not None:
            permanent_marker.attachment = chosen_attachment
            _set_permanent_install(permanent_marker)
    return _make_activation(current, attachment=attachment)


def activate_context_emitter() -> Optional[ContextEmitterActivation]:
    """Install Langfuse context tracing for the current run context.

    Returns an activation handle whose ``restore()`` undoes the change, or
    ``None`` when Langfuse is disabled/unavailable. Behaviour:

    - No active emitter: install the cached Langfuse emitter (uses
      ``sink.context_sink()`` so ContextEvents are bridged to ActionEvents).
    - Our Langfuse emitter already active: reuse it, attaching this run's
      unique identity token.
    - Another enabled emitter active (e.g. the replay recorder): keep that
      emitter and its sequence/session state, fan its sink out to both the
      existing destination and the Langfuse bridge, and restore the previous
      sink only after the last overlapping run releases it.
    """
    return _activate_context_emitter(run_scoped=True)


def install_context_emitter(*, force: bool = False) -> Optional[Any]:
    """Install the process-wide Langfuse context emitter once.

    No-op unless ``PRAISONAI_OBSERVE=langfuse`` (or ``force=True``) and the
    optional dependencies are available. Repeated calls reuse the same sink and
    emitter and never replace an already-active context emitter; see
    :func:`activate_context_emitter` for the run-scoped handle used by
    observability teardown.
    """
    activation = _activate_context_emitter(run_scoped=False, force=force)
    return activation.emitter if activation is not None else None


def get_context_emitter() -> Optional[Any]:
    """Return the cached Langfuse context emitter, if one was installed."""
    with _observability_lock:
        return _context_emitter


def reset_langfuse_observability_for_tests() -> None:
    """Clear cached sink/emitter state so tests can isolate owner behavior."""
    global _sink, _context_emitter, _context_bridge
    with _observability_lock:
        _sink = None
        _context_emitter = None
        _context_bridge = None
        _fanout_attachments.clear()
    _active_run_key_var.set(None)
    _run_key_stack_var.set(())
    _run_key_base_var.set(None)
    _permanent_install_var.set(())
    _shared_install_var.set(())
    _pending_shared_resets_var.set(())


class _ContextToActionBridge:
    """
    Bridge that implements ContextTraceSinkProtocol and forwards ContextEvent → ActionEvent into LangfuseSink.
    
    Maps context-level trace events to action-level events that LangfuseSink can consume.
    This allows LangfuseSink to receive full lifecycle spans from the core runtime.
    """
    
    def __init__(self, langfuse_sink: LangfuseSink):
        self._langfuse_sink = langfuse_sink

    @staticmethod
    def _agent_identity(event: ContextEvent) -> str:
        """Return a run-scoped agent id so overlapping runs cannot share spans.

        The per-activation run key is the strongest identity; direct bridge
        users fall back to the event's run_id or session_id.
        """
        agent_name = event.agent_name or "unknown-agent"
        scope = (
            _active_run_key_var.get()
            or getattr(event, "run_id", None)
            or getattr(event, "session_id", None)
        )
        return f"{scope}:{agent_name}" if scope else agent_name

    @staticmethod
    def _event_metadata(event: ContextEvent) -> Dict[str, Any]:
        metadata = dict(event.data) if event.data else {}
        if getattr(event, "run_id", None) is not None:
            metadata.setdefault("run_id", event.run_id)
        if getattr(event, "session_id", None):
            metadata.setdefault("session_id", event.session_id)
        return metadata

    def emit(self, event: ContextEvent) -> None:
        """Convert ContextEvent to ActionEvent and forward to LangfuseSink."""
        if not event:
            return
        
        # Map ContextEventType to ActionEventType
        action_event_type = self._map_context_to_action_type(event.event_type)
        if action_event_type is None:
            return  # Skip unmappable events

        metadata = self._event_metadata(event)
        # Convert to ActionEvent
        action_event = ActionEvent(
            event_type=action_event_type,
            timestamp=event.timestamp,
            agent_id=self._agent_identity(event),
            agent_name=event.agent_name,
            metadata=metadata,
            status="completed",  # Default status for context events
            duration_ms=event.data.get("duration_ms", 0) if event.data else 0,
        )
        
        # Add context-specific fields based on event type
        if event.event_type == ContextEventType.TOOL_CALL_START:
            action_event.tool_name = event.data.get("tool_name") if event.data else None
            action_event.tool_args = event.data.get("tool_args") if event.data else None
        elif event.event_type == ContextEventType.TOOL_CALL_END:
            action_event.tool_name = event.data.get("tool_name") if event.data else None
            action_event.tool_result_summary = event.data.get("tool_result") if event.data else None
        elif event.event_type == ContextEventType.LLM_RESPONSE:
            action_event.tool_result_summary = event.data.get("response_content") if event.data else None
        elif event.event_type in [ContextEventType.AGENT_START, ContextEventType.AGENT_END]:
            action_event.metadata = {
                **metadata,
                "input": event.data.get("input") if event.data else None,
                "output": event.data.get("output") if event.data else None,
            }
        
        # Forward to LangfuseSink
        self._langfuse_sink.emit(action_event)
    
    def _map_context_to_action_type(self, context_type: ContextEventType) -> Optional[str]:
        """Map ContextEventType to ActionEventType value."""
        mapping = {
            ContextEventType.AGENT_START: ActionEventType.AGENT_START.value,
            ContextEventType.AGENT_END: ActionEventType.AGENT_END.value,
            ContextEventType.TOOL_CALL_START: ActionEventType.TOOL_START.value,
            ContextEventType.TOOL_CALL_END: ActionEventType.TOOL_END.value,
            ContextEventType.LLM_REQUEST: ActionEventType.TOOL_START.value,  # Map LLM calls as tool events
            ContextEventType.LLM_RESPONSE: ActionEventType.TOOL_END.value,
            # Skip other event types (memory, knowledge, etc.) as they don't map cleanly
        }
        return mapping.get(context_type)
    
    def flush(self) -> None:
        """Forward flush to LangfuseSink."""
        self._langfuse_sink.flush()
    
    def close(self) -> None:
        """Forward close to LangfuseSink."""
        self._langfuse_sink.close()
