"""
Message Steering Implementation.

Core implementation of real-time message steering during agent execution.
Integrates with existing message queue infrastructure.
"""
import heapq
import time
import logging
from typing import List, Optional, Dict, Any
from .message_queue import AgentMessageQueue, MessagePriority, QueuedMessage
from .protocols import (
    MessageSteeringProtocol, 
    SteeringMessage, 
    SteeringPriority,
    AgentSteeringProtocol
)
from .turn_lock import _current_turn_id

logger = logging.getLogger(__name__)


class _ExternalEvent(str):
    """A note that ``steer(..., source=...)`` has labelled as outside data.

    The type travels with the text through any steering object, so the note is
    never presented as user guidance.
    """


def without_events(agent: Any, text: str) -> str:
    """``text`` without the events that running turns of ``agent`` got: they are not the user's words.

    Turns that overlap share the chat history, so each one also leaves out the events of the others.
    """
    own = text
    for events in list(getattr(agent, "_external_events", {}).values()):
        for event in events:
            own = own.replace(event, "")
    return text if own == text else own.strip()


class MessageSteering:
    """
    Core message steering implementation.
    
    Provides real-time message queuing and processing for agents
    during execution. Uses the existing AgentMessageQueue infrastructure.
    """
    
    def __init__(self, max_messages: int = 50):
        """
        Initialize message steering.
        
        Args:
            max_messages: Maximum number of pending messages
        """
        self._message_queue = AgentMessageQueue(max_size=max_messages)
        self._max_external = (max_messages + 1) // 2  # 0, like max_messages: unlimited
        self._enabled = True
        self._last_check = 0.0
        self._check_interval = 0.1  # Check every 100ms
        
    def _queue_event(self, event: _ExternalEvent, priority: int) -> str:
        """Queue an outside event; these fill at most half of the queue, the rest is for the user."""
        with self._message_queue._lock:  # two MCP connections may send at the same moment
            pending = sum(isinstance(m.content, _ExternalEvent) for m in self.get_pending_messages())
            if 0 < self._max_external <= pending:
                logger.warning("Dropped a message from an outside source - too many are pending")
                return ""
            return self.queue_message(event, priority)

    def queue_message(self, message: str, priority: int = 5) -> str:
        """Queue a steering message."""
        if not self._enabled:
            return ""
            
        # Convert priority to SteeringPriority
        try:
            steering_priority = SteeringPriority(priority)
        except ValueError:
            steering_priority = SteeringPriority.NORMAL
            
        steering_msg = SteeringMessage(
            content=message,
            priority=steering_priority,
            metadata={"timestamp": time.time()}
        )
        
        # Use existing message queue with priority mapping
        # Special handling for INTERRUPT - give it maximum priority
        if steering_priority == SteeringPriority.INTERRUPT:
            queue_priority = MessagePriority.URGENT.value + 1  # Higher than URGENT
        else:
            queue_priority = min(priority, MessagePriority.URGENT.value)
        success = self._message_queue.enqueue(
            content=steering_msg,
            priority=queue_priority,
            metadata={"type": "steering", "original_priority": priority}
        )
        
        if success:
            msg_id = f"steer_{int(time.time() * 1000)}"
            logger.debug(f"Queued steering message: {msg_id}")
            return msg_id
        else:
            logger.warning("Failed to queue steering message - queue full")
            return ""
    
    def get_pending_messages(self) -> List[SteeringMessage]:
        """Get all pending steering messages."""
        if not self._enabled:
            return []
            
        messages = []
        all_messages = self._message_queue.get_all()
        
        for msg in all_messages:
            if isinstance(msg, SteeringMessage):
                messages.append(msg)
                
        return messages
    
    def process_steering(self, context: Optional[Dict[str, Any]] = None) -> bool:
        """
        Process pending steering messages.
        
        This is called during agent execution to check for and process
        any steering messages. Uses rate limiting to avoid excessive checking,
        but allows INTERRUPT priority messages to bypass rate limiting.
        
        Args:
            context: Execution context that can be updated with steering info
            
        Returns:
            True if messages were processed, False otherwise
        """
        if not self._enabled:
            return False
            
        # Check if we have high priority messages that bypass rate limiting
        has_urgent_messages = False
        all_messages = self._message_queue.get_all()
        for msg in all_messages:
            if isinstance(msg, SteeringMessage) and msg.priority.value >= SteeringPriority.HIGH.value:
                has_urgent_messages = True
                break
        
        # Rate limiting - only check every 100ms unless we have urgent messages
        current_time = time.time()
        if not has_urgent_messages and current_time - self._last_check < self._check_interval:
            return False
            
        self._last_check = current_time
        
        if self._message_queue.is_empty():
            return False
            
        # Process one message per check to avoid blocking
        msg_content = self._message_queue.dequeue(timeout=0)
        if msg_content is None:
            return False
            
        if not isinstance(msg_content, SteeringMessage):
            return False
            
        # Update context with steering message
        if context is not None:
            if "steering_messages" not in context:
                context["steering_messages"] = []
            context["steering_messages"].append({
                "content": msg_content.content,
                "priority": msg_content.priority.name,
                "timestamp": msg_content.metadata.get("timestamp") if msg_content.metadata else None
            })
            
        logger.info(f"Processed steering message: {msg_content.content[:50]}...")
        return True
    
    def clear_messages(self) -> int:
        """Clear all pending messages."""
        return self._message_queue.clear()
    
    def has_pending_messages(self) -> bool:
        """Check if there are pending steering messages."""
        return not self._message_queue.is_empty()
    
    def enable(self) -> None:
        """Enable message steering."""
        self._enabled = True
        
    def disable(self) -> None:
        """Disable message steering."""
        self._enabled = False
        
    @property
    def enabled(self) -> bool:
        """Whether message steering is enabled."""
        return self._enabled


class SteeringMixin:
    """
    Mixin to add message steering capabilities to Agent class.
    
    This provides the agent interface for message steering while
    delegating implementation to MessageSteering.
    """

    def _init_message_steering(self, message_steering=False):
        """Initialize message steering if enabled."""
        if message_steering is True:
            # Use default implementation
            self._message_steering = MessageSteering()
        elif message_steering is False or message_steering is None:
            # Disabled
            self._message_steering = None
        else:
            # Custom implementation provided
            self._message_steering = message_steering
    
    def steer(self, message: str, priority: int = 5, *, source: Optional[str] = None) -> str:
        """
        Send a steering message to the agent during execution.
        
        This can be called while the agent is running to provide
        real-time guidance or course corrections.
        
        Args:
            message: The steering message
            priority: Message priority (1=low, 5=normal, 10=high, 20=urgent, 30=interrupt)
            source: Short name of the outside system the message comes from.
                The model then sees the message as external data from that
                system instead of user guidance, and the priority is at most 5,
                so it never interrupts a tool. Choose the name yourself; text
                from the outside system belongs in ``message``.

        Returns:
            Message ID for tracking, empty string if steering disabled
            
        Example:
            ```python
            agent = Agent(name="research", message_steering=True)
            
            # Start long-running task
            import threading
            def run_task():
                return agent.start("Research AI trends comprehensively")
            thread = threading.Thread(target=run_task)
            thread.start()
            
            # Send steering messages while running
            agent.steer("Focus on the business impact, not technical details")
            agent.steer("Also include information about market size", priority=10)
            ```
        """
        if self._message_steering is None:
            logger.warning("Message steering not enabled - call ignored")
            return ""
            
        if source is not None:
            from ..session.context import neutralize_untrusted_text
            from ..tools.trust import request_payload_notice, wrap_request_payload

            source = neutralize_untrusted_text(source)
            priority = min(priority, SteeringPriority.NORMAL.value)
            message = _ExternalEvent(
                f"[EXTERNAL EVENT from {source}]\n"
                f"{request_payload_notice()}\n{wrap_request_payload(message)}"
            )
            if isinstance(self._message_steering, MessageSteering):
                return self._message_steering._queue_event(message, priority)
        return self._message_steering.queue_message(message, priority)

    def get_steering_status(self) -> Dict[str, Any]:
        """Get current steering status."""
        if self._message_steering is None:
            return {"enabled": False, "pending_count": 0}
            
        return {
            "enabled": self._message_steering.enabled,
            "pending_count": len(self._message_steering.get_pending_messages()),
            "has_pending": self._message_steering.has_pending_messages()
        }
    
    @property
    def message_steering_enabled(self) -> bool:
        """Whether message steering is enabled for this agent."""
        return self._message_steering is not None and self._message_steering.enabled
    
    def _format_steering_note(self, content: str, priority: str) -> str:
        """
        Format a steering message according to its priority.

        An external event is not user guidance: ``steer`` has already labelled
        it, so it is returned as it is and remembered for the end of the turn.

        Shared by ``_check_steering_messages`` (pre-turn) and
        ``_drain_steering_messages`` (mid-run) so INTERRUPT/URGENT priority is
        preserved consistently on every injection path.
        """
        if isinstance(content, _ExternalEvent):
            turns = self.__dict__.setdefault("_external_events", {})  # turn id -> events, until that turn ends
            turns.setdefault(_current_turn_id(self), []).append(str(content))
            return str(content)
        if priority == "INTERRUPT":
            return f"\n[INTERRUPT USER GUIDANCE]: {content}\nPlease stop current work and follow this guidance immediately."
        elif priority in ("HIGH", "URGENT"):
            return f"\n[URGENT USER GUIDANCE]: {content}\nPlease acknowledge and adjust your approach accordingly."
        else:
            return f"\n[USER GUIDANCE]: {content}\nPlease consider this feedback as you continue."

    def _check_steering_messages(self) -> Optional[str]:
        """
        Check for and process steering messages.
        
        This is called during agent execution loops to process
        any pending steering messages.
        
        Returns:
            Steering message to inject into conversation, or None
        """
        spent = getattr(self, "_budget_spent", None)  # a host without budgets has none to spend
        if self._message_steering is None or (spent and spent()):
            return None  # a refused turn leaves the note for the next one
            
        # Process steering messages
        context = {}
        if self._message_steering.process_steering(context):
            steering_messages = context.get("steering_messages", [])
            if steering_messages:
                # Get the most recent message
                latest = steering_messages[-1]
                return self._format_steering_note(latest["content"], latest["priority"])
        
        return None

    def _take_interrupting_note(self) -> Optional[str]:
        """Take the next note if it has high priority; other notes stay for the model loop.

        Called before a tool runs. The caller must send a returned note to the
        model, because it has left the queue.
        """
        steering = self._message_steering
        if steering is None or not any(map(self._interrupts, steering.get_pending_messages())):
            return None
        context: Dict[str, Any] = {}
        steering.process_steering(context)
        notes = context.get("steering_messages") or []
        if not notes:
            return None
        if self._interrupts(notes[-1]):
            interrupt = self._priority_value(notes[-1]) >= SteeringPriority.INTERRUPT.value
            return self._format_steering_note(notes[-1]["content"], "INTERRUPT" if interrupt else "URGENT")
        # A parallel call took the interrupt first: this is the note behind it.
        for note in notes:
            steering.queue_message(note["content"], self._priority_value(note))
        return None

    def _steering_refusal(self, function_name: str) -> Optional[str]:
        """The answer to a tool call that an urgent note holds back, or None to run the tool."""
        try:
            note = self._take_interrupting_note()
        except Exception as e:  # noqa: BLE001 - a broken steering object never stops a tool
            logger.warning(f"Steering check failed, continuing with tool execution: {e}")
            return None
        if not note:
            return None
        logger.info(f"Tool {function_name} execution interrupted by high-priority steering")
        return f"Tool execution interrupted by user guidance: {note}"

    @staticmethod
    def _priority_value(note: Any) -> int:
        """The priority of a note as a number; a custom steering object may hold dicts, names or numbers."""
        priority = note.get("priority") if isinstance(note, dict) else getattr(note, "priority", None)
        if isinstance(priority, str):
            priority = getattr(SteeringPriority, priority.upper(), None)
        priority = getattr(priority, "value", priority)
        return priority if isinstance(priority, int) else SteeringPriority.NORMAL.value

    @classmethod
    def _interrupts(cls, note: Any) -> bool:
        """Whether a note has high priority or above."""
        return cls._priority_value(note) >= SteeringPriority.HIGH.value

    def _drain_steering_messages(self, *, _raw: Optional[List[Any]] = None) -> List[str]:
        """
        Drain all pending steering messages for mid-run injection.

        Unlike ``_check_steering_messages`` (which is rate-limited and returns a
        single formatted string for pre-turn use), this returns every pending
        steering message formatted with priority-aware guidance so it can be
        injected as ``user`` messages between tool iterations of an in-flight
        run. INTERRUPT/URGENT priority is preserved so a mid-run interrupt is
        not silently downgraded to normal guidance.

        Returns:
            List of formatted steering notes (may be empty). Never raises.
        """
        steering = getattr(self, "_message_steering", None)
        if steering is None:
            return []
        notes: List[str] = []
        try:
            while steering.has_pending_messages():
                msg = steering._message_queue.dequeue(timeout=0)
                if msg is None:
                    break
                if _raw is not None:
                    _raw.append(msg)
                content = getattr(msg, "content", None)
                if content is None:
                    # Non-SteeringMessage payload - inject raw content as-is.
                    if msg:
                        notes.append(str(msg))
                    continue
                if not content:
                    continue
                priority = getattr(getattr(msg, "priority", None), "name", "NORMAL")
                notes.append(self._format_steering_note(content, priority))
        except Exception as e:  # pragma: no cover - defensive
            logger.warning(f"Draining steering messages failed: {e}")
        return notes

    def _requeue_steering_messages(self, raw_messages: List[Any]) -> None:
        """Restore drained raw steering items at the front when a pre-call gate refuses the turn.

        Bypasses the bounded queue cap so already-accepted steering notes are
        never silently dropped if new messages arrived during ``BEFORE_LLM``.
        """
        steering = getattr(self, "_message_steering", None)
        if steering is None or not raw_messages:
            return
        queue = getattr(steering, "_message_queue", None)
        if queue is not None and hasattr(queue, "_queue") and hasattr(queue, "_not_empty"):
            items: List[tuple] = []
            for msg in raw_messages:
                if isinstance(msg, SteeringMessage):
                    if not msg.content:
                        continue
                    orig_priority = self._priority_value(msg)
                    steering_msg = msg
                else:
                    content = getattr(msg, "content", None)
                    if content is None:
                        if not msg:
                            continue
                        orig_priority = SteeringPriority.NORMAL.value
                        steering_msg = SteeringMessage(
                            content=str(msg),
                            priority=SteeringPriority.NORMAL,
                            metadata={"timestamp": time.time()},
                        )
                    elif content:
                        orig_priority = self._priority_value(msg)
                        try:
                            prio_enum = SteeringPriority(orig_priority)
                        except ValueError:
                            prio_enum = SteeringPriority.NORMAL
                        steering_msg = SteeringMessage(
                            content=content,
                            priority=prio_enum,
                            metadata={"timestamp": time.time()},
                        )
                    else:
                        continue
                if steering_msg.priority == SteeringPriority.INTERRUPT:
                    queue_priority = MessagePriority.URGENT.value + 1
                else:
                    queue_priority = min(orig_priority, MessagePriority.URGENT.value)
                items.append((steering_msg, queue_priority, orig_priority))
            if not items:
                return
            with queue._not_empty:
                base_seq = min((entry.sequence for entry in queue._queue), default=0) - len(items)
                for idx, (steering_msg, queue_priority, orig_priority) in enumerate(items):
                    ts = (
                        steering_msg.metadata.get("timestamp", time.time())
                        if isinstance(steering_msg.metadata, dict)
                        else time.time()
                    )
                    heapq.heappush(
                        queue._queue,
                        QueuedMessage(
                            priority=queue_priority,
                            timestamp=ts,
                            content=steering_msg,
                            metadata={"type": "steering", "original_priority": orig_priority},
                            sequence=base_seq + idx,
                        ),
                    )
                queue._not_empty.notify_all()
            return
        for msg in raw_messages:
            content = getattr(msg, "content", None)
            if content is None:
                if msg:
                    steering.queue_message(str(msg))
            elif content:
                steering.queue_message(content, self._priority_value(msg))