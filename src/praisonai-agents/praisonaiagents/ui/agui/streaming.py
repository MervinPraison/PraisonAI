"""
AG-UI Event Streaming

Provides utilities for streaming PraisonAI agent responses as AG-UI events.
"""

import asyncio
import contextvars
import json
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Dict, Iterator, List, Optional, Set

from praisonaiagents.ui.agui.types import (
    BaseEvent,
    CustomEvent,
    TextMessageStartEvent,
    TextMessageContentEvent,
    TextMessageEndEvent,
    ToolCallStartEvent,
    ToolCallArgsEvent,
    ToolCallEndEvent,
    ToolCallResultEvent,
    RunStartedEvent,
    RunFinishedEvent,
    RunErrorEvent,
    StepStartedEvent,
    StepFinishedEvent,
    StateSnapshotEvent,
)
from praisonaiagents._logging import get_logger
from praisonaiagents.ui.protocols import is_a2ui_mime_type
from praisonaiagents.streaming.events import StreamEventType as _SE
from praisonaiagents.tools.injected import get_host_metadata, set_host_metadata

logger = get_logger(__name__)

# Identifies which AG-UI run owns the current task/thread. The agent's
# stream_emitter is shared by every request served by one Agent, and its
# callbacks fire synchronously in the emitting context, so each run's callback
# only accepts events emitted while its own owner token is active.
_RUN_OWNER: contextvars.ContextVar = contextvars.ContextVar("agui_run_owner", default=None)


@dataclass
class EventBuffer:
    """Buffer to manage event ordering constraints."""
    
    active_tool_call_ids: Set[str] = field(default_factory=set)
    ended_tool_call_ids: Set[str] = field(default_factory=set)
    current_text_message_id: str = ""
    next_text_message_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    pending_tool_calls_parent_id: str = ""
    current_tool_call_id: str = ""
    # Tool calls already opened from streamed model deltas (DELTA_TOOL_CALL),
    # keyed by id and by stream index (later chunks often carry only the index).
    streamed_tool_call_ids: Set[str] = field(default_factory=set)
    streamed_index_to_id: Dict[Any, str] = field(default_factory=dict)
    # Tool calls started on the wire and not ended yet. A client rejects an end
    # for any other call, and a finished run while one is open.
    open_tool_call_ids: Set[str] = field(default_factory=set)
    # A tool result arrived: what follows belongs to a new assistant message.
    tools_answered: bool = False
    # The id a client sees for each call id of the model. Some servers use an id
    # again in a later turn, and a client puts such a call on the first message.
    wire_tool_call_ids: Dict[str, str] = field(default_factory=dict)

    def start_tool_call(self, tool_call_id: str) -> None:
        """Start a new tool call."""
        self.active_tool_call_ids.add(tool_call_id)
        self.current_tool_call_id = tool_call_id
    
    def end_tool_call(self, tool_call_id: str) -> None:
        """End a tool call."""
        self.active_tool_call_ids.discard(tool_call_id)
        self.ended_tool_call_ids.add(tool_call_id)
        if self.current_tool_call_id == tool_call_id:
            self.current_tool_call_id = ""
    
    def resolve_tool_call_id(self, provided_id: Optional[str]) -> str:
        """Resolve the tool_call_id for a delta that may omit it.

        Providers commonly send the id only on the first chunk of a tool call
        and omit it on subsequent argument deltas. Falling back to the last
        started tool call keeps every chunk correlated to one invocation instead
        of minting an orphan UUID per chunk.
        """
        if provided_id:
            return provided_id
        if self.current_tool_call_id:
            return self.current_tool_call_id
        new_id = str(uuid.uuid4())
        self.current_tool_call_id = new_id
        return new_id
    
    def start_text_message(self) -> str:
        """Start a new text message and return its ID."""
        self._new_turn_if_answered()
        self.current_text_message_id = self.next_text_message_id
        self.next_text_message_id = str(uuid.uuid4())
        return self.current_text_message_id
    
    def _new_turn_if_answered(self) -> bool:
        answered, self.tools_answered = self.tools_answered, False
        if answered:
            self.pending_tool_calls_parent_id = ""
        return answered

    def open_tool_call(self, tool_call_id: str, name: str, message_id: str) -> List[BaseEvent]:
        """Close the open text message and start a tool call under its assistant message."""
        if self._new_turn_if_answered():
            message_id = str(uuid.uuid4())
        parent_id = self.get_parent_message_id_for_tool_call() or message_id
        self.pending_tool_calls_parent_id = parent_id
        self.open_tool_call_ids.add(tool_call_id)
        used = tool_call_id in self.wire_tool_call_ids
        self.wire_tool_call_ids[tool_call_id] = str(uuid.uuid4()) if used else tool_call_id
        return self.close_text_message() + [ToolCallStartEvent(
            tool_call_id=self.wire_id(tool_call_id), tool_call_name=name, parent_message_id=parent_id,
        )]

    def wire_id(self, tool_call_id: str) -> str:
        """Return the id under which a client knows this call."""
        return self.wire_tool_call_ids.get(tool_call_id, tool_call_id)

    def close_text_message(self) -> List[BaseEvent]:
        """End the open text message, if there is one."""
        message_id, self.current_text_message_id = self.current_text_message_id, ""
        return [TextMessageEndEvent(message_id=message_id)] if message_id else []

    def close_tool_call(self, tool_call_id: str) -> List[BaseEvent]:
        """End a tool call on the wire, once."""
        if tool_call_id not in self.open_tool_call_ids:
            return []
        self.open_tool_call_ids.discard(tool_call_id)
        return [ToolCallEndEvent(tool_call_id=self.wire_id(tool_call_id))]

    def get_parent_message_id_for_tool_call(self) -> str:
        """Get the message ID to use as parent for tool calls."""
        if self.pending_tool_calls_parent_id:
            return self.pending_tool_calls_parent_id
        return self.current_text_message_id


# Event Creation Functions

def create_text_message_events(
    content: str,
    message_id: Optional[str] = None,
    role: str = "assistant"
) -> Iterator[BaseEvent]:
    """
    Create text message events for a complete message.
    
    Args:
        content: The message content
        message_id: Optional message ID (generated if not provided)
        role: Message role (default: assistant)
        
    Yields:
        TextMessageStartEvent, TextMessageContentEvent(s), TextMessageEndEvent
    """
    msg_id = message_id or str(uuid.uuid4())
    
    yield TextMessageStartEvent(message_id=msg_id, role=role)
    
    if content:
        yield TextMessageContentEvent(message_id=msg_id, delta=content)
    
    yield TextMessageEndEvent(message_id=msg_id)


def stream_text_chunks(
    chunks: Iterator[str],
    message_id: Optional[str] = None,
    role: str = "assistant"
) -> Iterator[BaseEvent]:
    """
    Stream text chunks as AG-UI events.
    
    Args:
        chunks: Iterator of text chunks
        message_id: Optional message ID
        role: Message role
        
    Yields:
        AG-UI events for the text stream
    """
    msg_id = message_id or str(uuid.uuid4())
    
    yield TextMessageStartEvent(message_id=msg_id, role=role)
    
    for chunk in chunks:
        if chunk:
            yield TextMessageContentEvent(message_id=msg_id, delta=chunk)
    
    yield TextMessageEndEvent(message_id=msg_id)


def create_tool_call_events(
    tool_call_id: str,
    tool_name: str,
    arguments: str,
    parent_message_id: Optional[str] = None
) -> Iterator[BaseEvent]:
    """
    Create tool call events.
    
    Args:
        tool_call_id: Unique ID for the tool call
        tool_name: Name of the tool being called
        arguments: JSON string of arguments
        parent_message_id: Optional parent message ID
        
    Yields:
        ToolCallStartEvent, ToolCallArgsEvent, ToolCallEndEvent
    """
    yield ToolCallStartEvent(
        tool_call_id=tool_call_id,
        tool_call_name=tool_name,
        parent_message_id=parent_message_id
    )
    
    yield ToolCallArgsEvent(
        tool_call_id=tool_call_id,
        delta=arguments
    )
    
    yield ToolCallEndEvent(tool_call_id=tool_call_id)


def create_tool_result_event(
    tool_call_id: str,
    content: str,
    message_id: Optional[str] = None
) -> ToolCallResultEvent:
    """
    Create a tool result event.
    
    Args:
        tool_call_id: ID of the tool call this is a result for
        content: Result content
        message_id: Optional message ID
        
    Returns:
        ToolCallResultEvent
    """
    return ToolCallResultEvent(
        message_id=message_id or str(uuid.uuid4()),
        tool_call_id=tool_call_id,
        content=content
    )


# Run Lifecycle Events

def create_run_started_event(thread_id: str, run_id: str) -> RunStartedEvent:
    """Create a run started event."""
    return RunStartedEvent(thread_id=thread_id, run_id=run_id)


def create_run_finished_event(
    thread_id: str,
    run_id: str,
    result: Optional[Any] = None
) -> RunFinishedEvent:
    """Create a run finished event."""
    return RunFinishedEvent(thread_id=thread_id, run_id=run_id, result=result)


def create_run_error_event(
    message: str,
    code: Optional[str] = None
) -> RunErrorEvent:
    """Create a run error event."""
    return RunErrorEvent(message=message, code=code)


def _run_failed_event(error: Any, run_id: str = "") -> RunErrorEvent:
    """The error event of a failed run. The cause can name files, hosts or keys,
    so it goes to the log and the client gets a fixed text."""
    exc_info = error if isinstance(error, BaseException) else None
    logger.error("AG-UI run %s failed: %s", run_id, error, exc_info=exc_info)
    return create_run_error_event("The agent could not finish this run.")


# Step Events

def create_step_started_event(step_name: str) -> StepStartedEvent:
    """Create a step started event."""
    return StepStartedEvent(step_name=step_name)


def create_step_finished_event(step_name: str) -> StepFinishedEvent:
    """Create a step finished event."""
    return StepFinishedEvent(step_name=step_name)


# State Events

def create_state_snapshot_event(state: Dict[str, Any]) -> StateSnapshotEvent:
    """Create a state snapshot event."""
    return StateSnapshotEvent(snapshot=state)


# Async Streaming

async def async_stream_response(
    response_stream: AsyncIterator[str],
    thread_id: str,
    run_id: str
) -> AsyncIterator[BaseEvent]:
    """
    Stream an async response as AG-UI events.
    
    Args:
        response_stream: Async iterator of response chunks
        thread_id: Thread ID
        run_id: Run ID
        
    Yields:
        AG-UI events
    """
    # Emit run started
    yield create_run_started_event(thread_id, run_id)
    
    message_id = str(uuid.uuid4())
    message_started = False
    
    try:
        async for chunk in response_stream:
            if not message_started:
                yield TextMessageStartEvent(message_id=message_id, role="assistant")
                message_started = True
            
            if chunk:
                yield TextMessageContentEvent(message_id=message_id, delta=chunk)
        
        if message_started:
            yield TextMessageEndEvent(message_id=message_id)
        
        # Emit run finished
        yield create_run_finished_event(thread_id, run_id)
        
    except Exception as e:
        if message_started:
            yield TextMessageEndEvent(message_id=message_id)
        yield _run_failed_event(e, run_id)


# --- AG-UI disposition of every StreamEventType -------------------------------
# Membership in these tables is a decision, not an omission. The adapter raises on
# any type absent from all three, so adding a StreamEventType without choosing a
# disposition fails tests/agui/test_streaming_completeness.py rather than silently
# dropping the event at runtime.

# Process-local timing and lifecycle markers with no AG-UI counterpart.
# RUN_FINISHED is emitted by the enclosing run loop, so STREAM_END would double it.
NOT_WIRE_VISIBLE = frozenset({
    _SE.REQUEST_START,
    _SE.HEADERS_RECEIVED,
    _SE.LAST_TOKEN,
    _SE.STREAM_END,
})

# The run continues, but a client that is never told cannot explain a stall or a
# silently changed model. Carried as CustomEvent, not RunErrorEvent, because
# RunErrorEvent is terminal in AG-UI and these are recovered conditions.
_RECOVERABLE_EVENTS = {
    _SE.RETRY: "praisonai.retry",
    _SE.MODEL_FALLBACK: "praisonai.model_fallback",
    _SE.STREAM_UNAVAILABLE: "praisonai.stream_unavailable",
}

# User-visible progress that AG-UI has no first-class frame for.
_PROGRESS_EVENTS = {
    _SE.TOOL_PROGRESS: "praisonai.tool_progress",
    _SE.TODO_UPDATED: "praisonai.todo_updated",
}


def stream_event_to_agui_events(
    event: Any,
    message_id: str,
    buffer: EventBuffer,
) -> List[BaseEvent]:
    """Convert a PraisonAI StreamEvent into zero or more AG-UI events."""
    from praisonaiagents.streaming.events import StreamEventType

    # Reasoning deltas are not answer text (no AG-UI text message for them).
    if event.type == StreamEventType.DELTA_TEXT and getattr(event, "is_reasoning", False):
        return []
    # The SDK sends the opening answer chunk as FIRST_TOKEN and only later chunks
    # as DELTA_TEXT, so FIRST_TOKEN content is answer text too.
    if event.type in (StreamEventType.DELTA_TEXT, StreamEventType.FIRST_TOKEN) and event.content:
        if not buffer.current_text_message_id:
            buffer.start_text_message()
            return [
                TextMessageStartEvent(message_id=buffer.current_text_message_id, role="assistant"),
                TextMessageContentEvent(
                    message_id=buffer.current_text_message_id, delta=event.content
                ),
            ]
        return [
            TextMessageContentEvent(
                message_id=buffer.current_text_message_id, delta=event.content
            )
        ]

    if event.type == StreamEventType.TOOL_CALL_START and event.tool_call:
        tool_call_id = event.tool_call.get("id") or str(uuid.uuid4())
        tool_name = event.tool_call.get("name", "tool")
        arguments = event.tool_call.get("arguments", {})
        args_str = json.dumps(arguments) if isinstance(arguments, dict) else str(arguments)
        if tool_call_id in buffer.streamed_tool_call_ids:
            # Already opened and given its arguments from the streamed deltas;
            # replaying them would duplicate the arguments on the client.
            buffer.start_tool_call(tool_call_id)
            return buffer.close_tool_call(tool_call_id)
        opened = buffer.open_tool_call(tool_call_id, tool_name, message_id)
        buffer.start_tool_call(tool_call_id)
        return [
            *opened,
            ToolCallArgsEvent(tool_call_id=buffer.wire_id(tool_call_id), delta=args_str),
            *buffer.close_tool_call(tool_call_id),
        ]

    if event.type == StreamEventType.TOOL_CALL_RESULT and event.tool_call:
        tool_call_id = buffer.resolve_tool_call_id(event.tool_call.get("id"))
        raw_result = event.tool_call.get("result")
        content = event.content if event.content is not None else ("" if raw_result is None else str(raw_result))
        buffer.end_tool_call(tool_call_id)
        buffer.tools_answered = True
        # Some servers use the same id again in the next turn: that is a new call.
        buffer.streamed_tool_call_ids.discard(tool_call_id)
        buffer.streamed_index_to_id = {
            i: c for i, c in buffer.streamed_index_to_id.items() if c != tool_call_id
        }
        # The result is a message of its own, so it needs an id of its own.
        events: List[BaseEvent] = [
            *buffer.close_tool_call(tool_call_id),
            create_tool_result_event(buffer.wire_id(tool_call_id), str(content)),
        ]
        surface = event.tool_call.get("a2ui") or raw_result  # an agent's event cuts the result
        if isinstance(surface, dict) and is_a2ui_mime_type(surface.get("mime_type")):
            events.append(
                CustomEvent(
                    name="a2ui",
                    value={
                        "mime_type": surface["mime_type"],
                        "messages": surface.get("messages", []),
                        "surface_id": _infer_a2ui_surface_id(surface),
                    },
                )
            )
        return events

    if event.type == StreamEventType.DELTA_TOOL_CALL:
        tool_call = event.tool_call or {}
        index = tool_call.get("index")
        provided_id = tool_call.get("id") or buffer.streamed_index_to_id.get(index)
        tool_call_id = buffer.resolve_tool_call_id(provided_id)
        out: List[BaseEvent] = []
        if provided_id and tool_call_id not in buffer.streamed_tool_call_ids \
                and tool_call_id not in buffer.active_tool_call_ids:
            # First delta of a streamed call: open it before any arguments.
            out += buffer.open_tool_call(tool_call_id, tool_call.get("name") or "tool", message_id)
            buffer.streamed_tool_call_ids.add(tool_call_id)
            if index is not None:
                buffer.streamed_index_to_id[index] = tool_call_id
        buffer.current_tool_call_id = tool_call_id
        delta = tool_call.get("arguments")
        if delta is None:
            delta = event.content or ""
        # Without an open call (no id was streamed) the execution event sends the arguments.
        if delta and tool_call_id in buffer.open_tool_call_ids:
            out.append(ToolCallArgsEvent(
                tool_call_id=buffer.wire_id(tool_call_id),
                delta=delta if isinstance(delta, str) else json.dumps(delta),
            ))
        return out

    if event.type == StreamEventType.TOOL_CALL_END:
        tool_call = event.tool_call or {}
        tool_call_id = tool_call.get("id") or buffer.current_tool_call_id
        buffer.end_tool_call(tool_call_id)
        # The engine sends this after the result; the client was told already.
        return buffer.close_tool_call(tool_call_id)

    if event.type == StreamEventType.ERROR:
        return [_run_failed_event(event.error or event.content or "unknown error")]

    # Recoverable conditions. These are not RunErrorEvent: the run continues, but
    # a client that is never told cannot explain a stall or a changed model.
    if event.type in _RECOVERABLE_EVENTS:
        return [
            CustomEvent(
                name=_RECOVERABLE_EVENTS[event.type],
                value={
                    "message": event.content or "",
                    # ``reason`` of a retry is the text of the provider's error.
                    "metadata": {k: v for k, v in (event.metadata or {}).items() if k != "reason"},
                },
            )
        ]

    if event.type in _PROGRESS_EVENTS:
        return [
            CustomEvent(
                name=_PROGRESS_EVENTS[event.type],
                value={
                    "content": event.content,
                    "tool_call": event.tool_call,
                    "metadata": event.metadata or {},
                },
            )
        ]

    if event.type in NOT_WIRE_VISIBLE:
        return []

    # Fail loudly rather than dropping: an unmapped type reaching here means a new
    # StreamEventType was added without deciding its disposition.
    raise ValueError(
        f"StreamEventType.{getattr(event.type, 'name', event.type)} has no AG-UI "
        "mapping and is not declared in NOT_WIRE_VISIBLE"
    )


class _SharedState:
    """The ``state`` of a run: tools change it, the client gets it back."""

    def __init__(self, state: Optional[Dict[str, Any]], forwarded_props: Any = None):
        self.metadata: Dict[str, Any] = {"state": dict(state or {})}
        if forwarded_props is not None:
            self.metadata["forwarded_props"] = forwarded_props
        self._sent = self._dump()

    @property
    def state(self) -> Dict[str, Any]:
        current = self.metadata.get("state")
        return current if isinstance(current, dict) else {}

    @state.setter
    def state(self, value: Optional[Dict[str, Any]]) -> None:
        self.metadata["state"] = dict(value) if isinstance(value, Mapping) else {}

    def _dump(self) -> str:
        return json.dumps(self.state, sort_keys=True, default=str)

    def changes(self) -> Iterator[BaseEvent]:
        """A snapshot, when the state changed since the last one."""
        now = self._dump()
        if now != self._sent:
            self._sent = now
            yield create_state_snapshot_event(json.loads(now))


def _infer_a2ui_surface_id(result: Dict[str, Any]) -> str:
    """Infer surface id from send_a2ui_messages result (inline, no UI-layer deps)."""
    for msg in result.get("messages") or []:
        if isinstance(msg, dict):
            create = msg.get("createSurface")
            if isinstance(create, dict):
                sid = create.get("surfaceId") or create.get("id")
                if sid:
                    return str(sid)
    sid = result.get("surface_id") or result.get("surfaceId")
    return str(sid) if sid else "main"


async def async_stream_agent_response(
    agent,
    user_input: str,
    thread_id: str,
    run_id: str,
    session_state: Optional[Dict[str, Any]] = None,
    messages: Optional[List[Dict[str, Any]]] = None,
    forwarded_props: Any = None,
) -> AsyncIterator[BaseEvent]:
    """
    Stream an agent's response as AG-UI events.
    
    Args:
        agent: PraisonAI Agent instance
        user_input: User input string
        thread_id: Thread ID
        run_id: Run ID
        session_state: Optional session state
        messages: Optional message history
        
    Yields:
        AG-UI events
    """
    yield create_run_started_event(thread_id, run_id)

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()
    # The client keeps the calls of earlier runs, so their ids are taken too.
    buffer = EventBuffer(wire_tool_call_ids={
        call["id"]: call["id"] for m in messages or [] for call in m.get("tool_calls") or []
    })
    message_id = str(uuid.uuid4())
    text_started = False
    errored = False
    original_emitter = getattr(agent, "stream_emitter", None)
    owner = object()
    shared = _SharedState(session_state, forwarded_props)

    def on_stream_event(event: Any) -> None:
        # Drop events emitted by another concurrent run on the same agent.
        if _RUN_OWNER.get() is not owner:
            return
        loop.call_soon_threadsafe(queue.put_nowait, ("stream", event))

    if original_emitter is not None:
        original_emitter.add_callback(on_stream_event)

    async def run_chat() -> Any:
        # Tasks run in a copy of the creator's context, so this set is local
        # to the chat task and never leaks into the caller's context.
        _RUN_OWNER.set(owner)
        set_host_metadata(shared.metadata)
        try:
            # chat()/achat() return None when the model call fails; these raise the cause.
            from praisonaiagents.agent.chat_mixin import _achat_or_raise, _chat_or_raise
            if hasattr(agent, "achat"):
                return await _achat_or_raise(agent, user_input, stream=True)
            if hasattr(agent, "chat"):
                # run_in_executor does not copy ContextVars; carry the owner.
                ctx = contextvars.copy_context()
                return await loop.run_in_executor(
                    None, lambda: ctx.run(_chat_or_raise, agent, user_input, stream=True)
                )
            raise ValueError("Agent must have 'chat' or 'achat' method")
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, ("done", None))

    chat_task = asyncio.create_task(run_chat())

    try:
        while True:
            kind, payload = await queue.get()
            if kind == "done":
                break
            if errored:  # RUN_ERROR is the last event of a run
                continue
            for agui_event in stream_event_to_agui_events(payload, message_id, buffer):
                if isinstance(agui_event, RunErrorEvent):
                    errored = True
                    for state_event in shared.changes():
                        yield state_event
                if isinstance(agui_event, TextMessageStartEvent):
                    text_started = True
                yield agui_event
                if isinstance(agui_event, ToolCallResultEvent):
                    for state_event in shared.changes():
                        yield state_event

        response = await chat_task
        if errored:
            return

        # Streamed by the model but never run (for example at a limit).
        for tool_call_id in sorted(buffer.open_tool_call_ids):
            for agui_event in buffer.close_tool_call(tool_call_id):
                yield agui_event
        for agui_event in buffer.close_text_message():
            yield agui_event
        if not text_started and response:
            for agui_event in create_text_message_events(str(response)):
                yield agui_event

        for agui_event in shared.changes():
            yield agui_event
        yield create_run_finished_event(thread_id, run_id)

    except Exception as e:
        if not errored:
            for state_event in shared.changes():
                yield state_event
            yield _run_failed_event(e, run_id)
    finally:
        if original_emitter is not None:
            original_emitter.remove_callback(on_stream_event)


async def async_stream_agents_response(
    agents,
    user_input: str,
    thread_id: str,
    run_id: str,
    session_state: Optional[Dict[str, Any]] = None,
    forwarded_props: Any = None,
) -> AsyncIterator[BaseEvent]:
    """
    Stream a Agents workflow response as AG-UI events.
    
    Args:
        agents: Agents instance
        user_input: User input string
        thread_id: Thread ID
        run_id: Run ID
        session_state: Optional session state
        
    Yields:
        AG-UI events
    """
    # Emit run started
    yield create_run_started_event(thread_id, run_id)
    
    message_id = str(uuid.uuid4())
    shared = _SharedState(session_state, forwarded_props)
    prev_metadata = get_host_metadata()
    set_host_metadata(shared.metadata)
    
    try:
        # Check if agents has async start method
        if hasattr(agents, 'astart'):
            result = await agents.astart(user_input)
        elif hasattr(agents, 'start'):
            # run_in_executor does not copy ContextVars; carry the host metadata.
            loop = asyncio.get_running_loop()
            ctx = contextvars.copy_context()
            result = await loop.run_in_executor(
                None, lambda: ctx.run(agents.start, user_input)
            )
        else:
            raise ValueError("Agents must have 'start' or 'astart' method")
        
        # A team returns this summary instead of an answer when a task failed.
        if isinstance(result, dict):
            task_status = result.get("task_status")
            if isinstance(task_status, Mapping) and "failed" in task_status.values():
                for state_event in shared.changes():
                    yield state_event
                yield _run_failed_event(result.get("task_errors") or "a task failed", run_id)
                return
        
        # Emit text message events with result
        yield TextMessageStartEvent(message_id=message_id, role="assistant")
        
        if result:
            # Handle different result types
            if isinstance(result, dict):
                content = result.get("output", str(result))
            elif hasattr(result, "raw"):
                content = result.raw
            else:
                content = str(result)
            
            yield TextMessageContentEvent(message_id=message_id, delta=content)
        
        yield TextMessageEndEvent(message_id=message_id)
        for state_event in shared.changes():
            yield state_event
        
        # Emit run finished
        yield create_run_finished_event(thread_id, run_id)
        
    except Exception as e:
        for state_event in shared.changes():
            yield state_event
        yield _run_failed_event(e, run_id)
    finally:
        set_host_metadata(prev_metadata)
