"""
Langfuse TraceSinkProtocol Implementation for PraisonAI.

Provides LangfuseSink adapter that implements TraceSinkProtocol from the core SDK,
enabling observability integration with Langfuse for agent traces, tool calls, and errors.

Architecture:
- Core SDK (praisonaiagents): Defines TraceSinkProtocol
- Wrapper (praisonai): Implements LangfuseSink adapter (this file)
- Pattern: Protocol-driven design per AGENTS.md §4.1
"""

import json
import logging
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from praisonaiagents.trace.protocol import ActionEvent, ActionEventType, TraceSinkProtocol
from praisonaiagents.trace.context_events import ContextEvent, ContextEventType, ContextTraceSinkProtocol

logger = logging.getLogger("observability.langfuse")

# Event types that only the context bridge sends; ActionEventType has no model calls.
_LLM_START = "llm_start"
_LLM_END = "llm_end"

# Status words of agents ("failed", "cancelled") and of ActionEvent ("error").
_LEVELS = {"error": "ERROR", "failed": "ERROR", "cancelled": "WARNING"}


@dataclass
class _RunEvent(ActionEvent):
    """An ActionEvent that also says which run and which call it belongs to."""
    run_key: Optional[str] = None         # this run; None: use the agent's id and name
    parent_run_key: Optional[str] = None  # AGENT_START: the run that started this one
    call_key: Optional[str] = None        # this tool call; None: last in, first out by name
    run_input: Optional[Any] = None       # first model request: the user's message
    observation: Dict[str, Any] = field(default_factory=dict)  # model, input, output, usage, cost


def _agent_key(event: ActionEvent, agent_name: str) -> str:
    return getattr(event, "run_key", None) or f"{event.agent_id or agent_name}-{agent_name}"


def _call_key(event: ActionEvent, tool_name: str) -> str:
    return getattr(event, "call_key", None) or tool_name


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
    - model call (from context_sink()) -> start_observation(as_type="generation")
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
        elif event_type == _LLM_START:
            self._handle_llm_start(event, agent_name)
        elif event_type == _LLM_END:
            self._handle_llm_end(event, agent_name)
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
        agent_key = _agent_key(event, agent_name)
        
        # Merge flow correlation metadata with agent metadata
        agent_metadata = {
            "agent_id": event.agent_id,
            "agent_name": agent_name,
            "schema_version": event.schema_version,
            **(event.metadata if event.metadata else {}),
            **self._metadata  # Include flow correlation metadata
        }
        
        # An agent that another agent started belongs to that agent's trace
        parent = self._spans.get(getattr(event, "parent_run_key", None)) or self._client
        span = parent.start_observation(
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
        agent_key = _agent_key(event, agent_name)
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
                level=_LEVELS.get(event.status, "DEFAULT"),
            )
            span.end()
            # Clean up
            self._spans.pop(agent_key, None)
            self._traces.pop(agent_key, None)
    
    def _handle_tool_start(self, event: ActionEvent, agent_name: str) -> None:
        """Handle TOOL_START -> create child span observation."""
        agent_key = _agent_key(event, agent_name)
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
        
        tool_span = parent_span.start_observation(
            name=tool_name,
            as_type="span",
            input=event.tool_args,
            metadata=tool_metadata,
        )
        
        # Push to stack for LIFO correlation
        self._tool_stacks[(agent_key, _call_key(event, tool_name))].append(tool_span)
    
    def _handle_tool_end(self, event: ActionEvent, agent_name: str) -> None:
        """Handle TOOL_END -> end tool span observation."""
        agent_key = _agent_key(event, agent_name)
        tool_name = event.tool_name or "unknown-tool"
        stack_key = (agent_key, _call_key(event, tool_name))
        stack = self._tool_stacks.get(stack_key)
        if not stack:
            return
        tool_span = stack.pop()
        if not stack:
            self._tool_stacks.pop(stack_key, None)
        try:
            tool_span.update(
                output=event.tool_result_summary,
                status_message=event.error_message or event.status or "completed",
                level=_LEVELS.get(event.status, "DEFAULT"),
                metadata={
                    "duration_ms": event.duration_ms,
                    **(event.metadata if event.metadata else {}),
                }
            )
            tool_span.end()
        except Exception as e:
            # Use logging instead of print
            logger.exception("LangfuseSink: failed to finalize tool span %r", tool_name)
    
    def _handle_llm_start(self, event: "_RunEvent", agent_name: str) -> None:
        """Handle a model request -> create child generation observation."""
        agent_key = _agent_key(event, agent_name)
        parent_span = self._spans.get(agent_key)
        if not parent_span:
            return
        if event.run_input is not None:
            parent_span.update(input=event.run_input)
        model = event.observation.get("model")
        generation = parent_span.start_observation(
            name=f"llm: {model}" if model else "llm",
            as_type="generation",
            metadata={"agent_name": agent_name, **event.metadata, **self._metadata},
            **event.observation,
        )
        self._tool_stacks[(agent_key, _LLM_START)].append(generation)
    
    def _handle_llm_end(self, event: "_RunEvent", agent_name: str) -> None:
        """Handle a model response -> end the newest open generation of this run."""
        stack_key = (_agent_key(event, agent_name), _LLM_START)
        stack = self._tool_stacks.get(stack_key)
        if not stack:
            return
        generation = stack.pop()
        if not stack:
            self._tool_stacks.pop(stack_key, None)
        generation.update(
            status_message=event.error_message or event.status,
            level=_LEVELS.get(event.status, "DEFAULT"),
            metadata=event.metadata,
            **event.observation,
        )
        generation.end()
    
    def _handle_error(self, event: ActionEvent, agent_name: str) -> None:
        """Handle ERROR -> create error event observation."""
        agent_key = _agent_key(event, agent_name)
        
        # Include flow correlation metadata in error events
        error_metadata = {
            "agent_name": agent_name,
            "error_type": type(event.error_message).__name__ if hasattr(event.error_message, '__class__') else "str",
            **(event.metadata if event.metadata else {}),
            **self._metadata  # Include flow correlation metadata
        }
        
        error_event = (self._spans.get(agent_key) or self._client).start_observation(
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
        
        parent = self._spans.get(_agent_key(event, agent_name)) or self._client
        output_event = parent.start_observation(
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


class _ContextToActionBridge:
    """
    Bridge that implements ContextTraceSinkProtocol and forwards ContextEvent → ActionEvent into LangfuseSink.
    
    Maps context-level trace events to action-level events that LangfuseSink can consume.
    This allows LangfuseSink to receive full lifecycle spans from the core runtime.
    """
    
    # Event data that has its own field in Langfuse, so it is not repeated as metadata
    _NOT_METADATA = frozenset({"result", "error", "messages", "response_content"})
    
    def __init__(self, langfuse_sink: LangfuseSink):
        self._langfuse_sink = langfuse_sink
        # The emitter numbers its events and gives each one the number of the start
        # event around it (parent_seq). This keeps two runs of one agent apart. The
        # emitter calls emit() under its own lock, so these need no lock.
        self._runs: Dict[int, str] = {}              # number of an open start event -> agent run
        self._latest: Dict[Optional[str], str] = {}  # agent name -> its newest open run
        self._answers: Dict[Optional[str], Any] = {}  # agent run -> text of the last model response
        self._asked: set = set()                    # agent runs whose first request was seen
    
    def emit(self, event: ContextEvent) -> None:
        """Convert ContextEvent to ActionEvent and forward to LangfuseSink."""
        if not event:
            return
        
        kind = getattr(event.event_type, "value", event.event_type)
        name = event.agent_name
        enclosing = self._runs.get(event.parent_seq)
        run = enclosing or self._latest.get(name)
        if kind == "agent_start":
            run = self._latest[name] = f"{id(self)}-{event.sequence_num}"
        
        action = self._to_action(kind, event, run)
        if kind == "agent_start":
            action.parent_run_key = enclosing
        
        if kind == "agent_end":
            self._forget(name, run)
        elif kind.endswith("_start") or kind == "approval_requested":
            if run is not None:
                self._runs[event.sequence_num] = run
        elif kind.endswith("_end") or kind == "approval_decided":
            self._runs.pop(event.parent_seq, None)
        
        if action is not None:  # None: an event type that does not map to a span
            self._langfuse_sink.emit(action)
    
    def _forget(self, name: Optional[str], run: Optional[str]) -> None:
        """Drop what is kept about a run that has ended."""
        self._runs = {seq: key for seq, key in self._runs.items() if key != run}
        if self._latest.get(name) == run:
            self._latest.pop(name, None)
        self._answers.pop(run, None)
        self._asked.discard(run)
    
    def _to_action(self, kind: str, event: ContextEvent, run: Optional[str]) -> Optional[_RunEvent]:
        """Build the ActionEvent for a ContextEvent, or None if it has no span."""
        data = event.data or {}
        action = _RunEvent(
            event_type="",
            timestamp=event.timestamp,
            agent_id=event.agent_name,  # Use agent_name as agent_id for consistency
            agent_name=event.agent_name,
            metadata={k: v for k, v in data.items() if k not in self._NOT_METADATA},
            status="completed",  # Default status for context events
            duration_ms=data.get("duration_ms", 0),
            run_key=run,
        )
        if kind == "agent_start":
            action.event_type = ActionEventType.AGENT_START.value
            action.metadata["input"] = data.get("input")
        elif kind == "agent_end":
            action.event_type = ActionEventType.AGENT_END.value
            action.status = data.get("status") or "completed"
            action.metadata["output"] = data.get("output") or self._answers.get(run)
        elif kind == "tool_call_start":
            action.event_type = ActionEventType.TOOL_START.value
            action.tool_name = data.get("tool_name")
            action.tool_args = data.get("tool_args")
            action.call_key = f"{action.tool_name}-{event.sequence_num}"
        elif kind == "tool_call_end":
            action.event_type = ActionEventType.TOOL_END.value
            action.tool_name = data.get("tool_name")
            action.tool_result_summary = data.get("result")
            if data.get("error"):
                action.status, action.error_message = "error", data["error"]
            if event.parent_seq is not None:
                action.call_key = f"{action.tool_name}-{event.parent_seq}"
        elif kind == "llm_request":
            action.event_type = _LLM_START
            messages = data.get("messages")
            action.observation = {"model": data.get("model"), "input": messages}
            if run not in self._asked:
                self._asked.add(run)
                action.run_input = next(
                    (m.get("content") for m in reversed(messages or [])
                     if isinstance(m, dict) and m.get("role") == "user"), None)
        elif kind == "llm_response":
            action.event_type = _LLM_END
            text = data.get("response_content")
            if data.get("finish_reason") == "error":
                action.status, action.error_message, text = "error", text, None
            elif text:
                self._answers[run] = text
            action.observation = {"output": text}
            if data.get("model"):
                action.observation["model"] = data["model"]
            if event.prompt_tokens or event.completion_tokens:
                action.observation["usage_details"] = {
                    "input": event.prompt_tokens, "output": event.completion_tokens}
            if event.cost_usd:
                action.observation["cost_details"] = {"total": event.cost_usd}
        else:
            return None  # memory, knowledge and other events do not map cleanly
        return action
    
    def flush(self) -> None:
        """Forward flush to LangfuseSink."""
        self._langfuse_sink.flush()
    
    def close(self) -> None:
        """Forward close to LangfuseSink."""
        self._langfuse_sink.close()
