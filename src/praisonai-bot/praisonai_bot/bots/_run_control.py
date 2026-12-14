"""
Per-session run control for PraisonAI bots.

Provides busy feedback, pending message slots, interrupt support, and
optional steering for in-flight agent runs. Solves the silent lock
problem where mid-run messages queue invisibly with no user feedback.

Usage inside a bot message handler::

    # Initialize with busy mode policy
    run_ctrl = SessionRunControl(busy_mode="queue")  # or "interrupt", "steer"
    
    # Handle message with run control
    decision = await run_ctrl.submit(user_id, message_text)
    
    if decision == RunDecision.RUN_NOW:
        # Start agent.chat() with interrupt controller
        response = await session_mgr.chat(agent, user_id, text)
    elif decision == RunDecision.QUEUED:
        # Return acknowledgment, message will be processed after current run
        return "⏳ Noted - will consider this after the current task finishes"
    elif decision == RunDecision.MERGED:
        # Message was merged into pending slot
        return "⏳ Added to pending message"

Key features:
- Busy acknowledgment for mid-run messages instead of silent queuing
- Per-user pending slot that merges follow-ups received mid-run
- /stop command via InterruptController integration
- Optional steering mode to inject messages into running turns
- Run generation tracking to prevent canceled runs overwriting fresh state
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from enum import Enum
from typing import Callable, Dict, Optional, Any, TYPE_CHECKING
from .._lockmap import LockMap

if TYPE_CHECKING:
    from praisonaiagents.agent.interrupt import InterruptController

logger = logging.getLogger(__name__)


def make_approval_supersede_callback(
    manager: Optional[Any] = None,
) -> Callable[[str, int], None]:
    """Build an ``on_supersede`` callback that cancels a turn's gateway approvals.

    Bridges :class:`SessionRunControl` to the gateway's ``ExecApprovalManager``
    so a ``/stop`` (or an interrupting message) fail-closes any approval parked
    on the abandoned turn: the awaiting tool call unwinds promptly and a
    resolution that arrives after the stop is dropped.

    The returned callback maps ``user_id`` → the approval manager's
    ``session_id`` (a bot user *is* the approval session in the single-agent bot
    flow) and calls ``cancel_for_generation``. It is intentionally best-effort:
    any failure (e.g. the gateway package or manager singleton being absent in a
    lightweight deployment) is logged and swallowed so stop/interrupt handling is
    never broken.

    Args:
        manager: Optional explicit ``ExecApprovalManager``. Resolved lazily from
            the gateway singleton when ``None`` so importing this module never
            pulls in the gateway.
    """

    def _on_supersede(user_id: str, generation: int) -> None:
        mgr = manager
        try:
            if mgr is None:
                from ..gateway.exec_approval import get_exec_approval_manager
                mgr = get_exec_approval_manager()
            mgr.cancel_for_generation(user_id, generation)
        except Exception:  # noqa: BLE001 - callback must not break run control
            logger.debug(
                "Approval supersede callback no-op for user=%s generation=%s",
                user_id, generation, exc_info=True,
            )

    return _on_supersede


class RunDecision(Enum):
    """Decision for how to handle a submitted message."""
    RUN_NOW = "run_now"          # No current run, start immediately
    QUEUED = "queued"            # Current run active, message queued for next turn
    MERGED = "merged"            # Message merged into existing pending slot
    INTERRUPTED = "interrupted"  # Current run was interrupted, start new run
    STEERED = "steered"          # Message injected into the live run via steering


class BusyMode(Enum):
    """Policy for handling messages during active runs."""
    QUEUE = "queue"        # Queue message for next turn (default)
    INTERRUPT = "interrupt"  # Cancel current run and start new one
    STEER = "steer"       # Inject message into current run via steering


class SessionRunState:
    """Per-user run state tracking."""
    
    def __init__(self):
        self.is_running = False
        self.run_generation = 0  # Incremented on each run start
        self.pending_message: Optional[str] = None
        self.interrupt_controller: Optional["InterruptController"] = None
        self.start_time: Optional[float] = None
        self.last_activity: float = time.time()  # Always track activity for cleanup
        self.agent: Optional[Any] = None  # Live agent handle for STEER mode
        self.interrupt_deferred = False  # Last busy message was queued, not interrupting
        self.store_run_id: Optional[str] = None  # Claim held in the shared store
        self.queued_in_store = False  # This run queued a follow-up in the store
        self.store_handoff: Optional[str] = None  # Handed off, not yet consumed


class SessionRunControl:
    """Per-session pending slot + interrupt handle around agent runs.
    
    Manages run states, pending messages, and interrupt controllers
    for each user session to provide better UX around long-running
    agent operations.
    """

    def __init__(
        self, 
        busy_mode: str = "queue",
        busy_ack_template: str = "⏳ {action} — will be considered next",
        on_supersede: Optional[Callable[[str, int], Any]] = None,
        store: Optional[Any] = None,
    ):
        """Initialize session run control.
        
        Args:
            busy_mode: Policy for mid-run messages ("queue", "interrupt", "steer")
            busy_ack_template: Template for busy acknowledgment messages
            on_supersede: Optional callback invoked as ``(user_id, generation)``
                whenever a run is stopped or interrupted, where ``generation`` is
                the run generation being abandoned. The gateway wires this to
                cancel pending approvals bound to that turn so a ``/stop`` (or a
                superseding message) unblocks an approval-parked turn and drops
                a resolution that arrives after the turn is gone. ``None``
                (default) keeps today's behaviour (no approval cancellation).
            store: Optional ``SqliteRunControlStore`` shared by every worker.
                A run starts only after atomically claiming the user in the
                store; otherwise the message is queued in the store's pending
                slot, and the claim holder picks it up when its run finishes.
                ``None`` (default) keeps the in-process behaviour.
                Experimental and Python-only; no bot or config path sets it.
        """
        self._store = store
        try:
            self._busy_mode = BusyMode(busy_mode)
        except ValueError:
            logger.warning(f"Invalid busy_mode '{busy_mode}', using 'queue'")
            self._busy_mode = BusyMode.QUEUE
            
        self._busy_ack_template = busy_ack_template
        self._on_supersede = on_supersede
        self._sessions: Dict[str, SessionRunState] = {}
        self._locks = LockMap()

    def _notify_supersede(self, user_id: str, generation: int) -> None:
        """Best-effort notify that ``generation`` for ``user_id`` was abandoned.

        Failures in the callback must never break stop/interrupt handling, so
        exceptions are logged and swallowed.
        """
        if self._on_supersede is None:
            return
        try:
            self._on_supersede(user_id, generation)
        except Exception:  # noqa: BLE001 - callback must not break run control
            logger.exception(
                "on_supersede callback failed for user=%s generation=%s",
                user_id, generation,
            )

    def _get_lock(self, user_id: str) -> asyncio.Lock:
        """Get or create lock for user."""
        return self._locks.get(user_id)

    def _get_session(self, user_id: str) -> SessionRunState:
        """Get or create session state for user."""
        if user_id not in self._sessions:
            self._sessions[user_id] = SessionRunState()
        return self._sessions[user_id]

    async def submit(self, user_id: str, text: str) -> RunDecision:
        """Submit a message and get decision on how to handle it.
        
        Args:
            user_id: User identifier
            text: Message text
            
        Returns:
            RunDecision indicating how to proceed
        """
        lock = self._get_lock(user_id)
        async with lock:
            session = self._get_session(user_id)
            session.last_activity = time.time()  # Update activity timestamp
            
            # Resubmission of the follow-up handed off by finish_run(). The
            # text stays durable in the store until consume_handoff().
            is_handoff = self._store is not None and (
                session.store_handoff is not None and text == session.store_handoff
            )
            if is_handoff:
                session.store_handoff = None
            if is_handoff and session.is_running:
                # Another local message took the slot first; the handoff is
                # still on the claim row and comes back at that run's finish.
                session.queued_in_store = True
                session.interrupt_deferred = False
                return RunDecision.QUEUED

            if not session.is_running:
                if is_handoff:
                    held = await asyncio.to_thread(
                        self._store.consume_handoff, user_id, session.store_run_id
                    )
                    if not held:
                        # Lease lost: the new owner already re-queued the text.
                        session.store_run_id = None
                        session.interrupt_deferred = False
                        return RunDecision.QUEUED
                    session.queued_in_store = False
                elif self._store is not None:
                    # Reuse a claim kept by a handoff in finish_run().
                    run_id = session.store_run_id or uuid.uuid4().hex
                    outcome = await asyncio.to_thread(
                        self._store.claim_or_enqueue, user_id, run_id, text
                    )
                    if outcome != "run":
                        # Another worker holds the run; it will pick this up.
                        session.interrupt_deferred = False
                        return RunDecision.MERGED if outcome == "merged" else RunDecision.QUEUED
                    session.store_run_id = run_id
                    session.queued_in_store = False
                # No active run, start immediately
                session.is_running = True
                session.run_generation += 1
                session.start_time = time.time()
                
                # Create interrupt controller for this run
                try:
                    from praisonaiagents.agent.interrupt import InterruptController
                    session.interrupt_controller = InterruptController()
                except ImportError:
                    logger.warning("InterruptController not available")
                    session.interrupt_controller = None
                    
                return RunDecision.RUN_NOW
            
            # There's an active run, handle based on busy mode
            ctrl = session.interrupt_controller
            # Don't supersede a turn mid-subagent or mid-compaction: queue the
            # message instead so the in-flight work is not discarded. Once a
            # message is queued, keep merging until it runs so the queued
            # follow-up is never dropped by a later interrupt.
            session.interrupt_deferred = self._busy_mode == BusyMode.INTERRUPT and (
                session.pending_message is not None
                or session.queued_in_store
                or bool(getattr(ctrl, "is_protected", lambda: False)())
            )
            if self._busy_mode == BusyMode.INTERRUPT and not session.interrupt_deferred:
                # Cancel current run and start new one
                if session.interrupt_controller:
                    session.interrupt_controller.request("user_new_message")

                # Cancel any pending approval bound to the turn being superseded
                # so an approval-parked turn unwinds and a late resolution for it
                # is dropped, before we advance the generation.
                self._notify_supersede(user_id, session.run_generation)

                session.pending_message = None  # Clear any pending
                session.run_generation += 1
                session.start_time = time.time()
                
                # Create new interrupt controller
                try:
                    from praisonaiagents.agent.interrupt import InterruptController
                    session.interrupt_controller = InterruptController()
                except ImportError:
                    session.interrupt_controller = None
                    
                return RunDecision.INTERRUPTED
                
            elif self._busy_mode == BusyMode.STEER:
                # Inject the message into the running agent via steering so the
                # current turn folds in the new guidance (preserving partial
                # progress) instead of cancelling or waiting for the run to end.
                agent = session.agent
                if agent is not None and getattr(agent, "message_steering_enabled", False):
                    try:
                        # priority 30 == SteeringPriority.INTERRUPT (immediate)
                        msg_id = agent.steer(text, priority=30)
                    except Exception as exc:  # noqa: BLE001 - fall back safely
                        logger.warning("Steering injection failed (%s), falling back to queue", exc)
                    else:
                        if msg_id:
                            return RunDecision.STEERED
                        logger.warning("Steering returned no message id, falling back to queue")
                else:
                    logger.warning(
                        "Steer mode requested but agent has no steering enabled, falling back to queue"
                    )
                # Safe fallback: queue the message below.
                
            # Default to queue mode (or steer fallback)
            if self._store is not None:
                # The store is the single pending slot for every worker.
                merged = await asyncio.to_thread(self._store.enqueue, user_id, text)
                session.queued_in_store = True
                return RunDecision.MERGED if merged else RunDecision.QUEUED
            if session.pending_message is None:
                session.pending_message = text
                return RunDecision.QUEUED
            else:
                # Merge with existing pending message
                session.pending_message = f"{session.pending_message}\n{text}"
                return RunDecision.MERGED

    async def get_busy_ack_message(self, user_id: str, decision: RunDecision) -> str:
        """Get appropriate busy acknowledgment message.
        
        Args:
            user_id: User identifier
            decision: The decision returned by submit()
            
        Returns:
            Acknowledgment message to send to user
        """
        session = self._get_session(user_id)
        
        if decision in (RunDecision.QUEUED, RunDecision.MERGED) and session.interrupt_deferred:
            return "⏳ Finishing current work, your message is queued"
        if decision == RunDecision.QUEUED:
            action = "noted"
        elif decision == RunDecision.MERGED:
            action = "added to pending request"
        elif decision == RunDecision.INTERRUPTED:
            return "⚠️ Previous task cancelled, starting your new request"
        elif decision == RunDecision.STEERED:
            return "🧭 Steering the current task with your new guidance"
        else:
            return ""  # No ack needed for RUN_NOW
            
        # Add timing info if available
        timing = ""
        if session.start_time:
            elapsed = int(time.time() - session.start_time)
            if elapsed > 60:
                timing = f" (running for {elapsed//60}m {elapsed%60}s)"
            elif elapsed > 10:
                timing = f" (running for {elapsed}s)"
        
        return self._busy_ack_template.format(action=action) + timing

    async def stop(self, user_id: str) -> bool:
        """Stop the current run for a user.
        
        Args:
            user_id: User identifier
            
        Returns:
            True if a run was stopped, False if no active run
        """
        lock = self._get_lock(user_id)
        async with lock:
            session = self._get_session(user_id)
            
            if not session.is_running:
                return False
                
            # Request interrupt
            if session.interrupt_controller:
                session.interrupt_controller.request("user_stop_command")

            # Cancel any pending approval bound to this turn so a turn parked on
            # a blocking approval wait unwinds promptly (making /stop visible)
            # and a resolution that arrives after the stop is dropped.
            self._notify_supersede(user_id, session.run_generation)

            # Clear state
            if self._store is not None and session.store_run_id is not None:
                await asyncio.to_thread(
                    self._store.release_and_drop, user_id, session.store_run_id
                )
                session.store_run_id = None
                session.queued_in_store = False
                session.store_handoff = None
            session.is_running = False
            session.pending_message = None
            session.interrupt_controller = None
            session.start_time = None
            session.agent = None
            
            return True

    def next_pending(self, user_id: str) -> Optional[str]:
        """Get and clear the next pending message for a user.
        
        Args:
            user_id: User identifier
            
        Returns:
            Pending message if any, None otherwise
        """
        session = self._get_session(user_id)
        pending = session.pending_message
        session.pending_message = None
        return pending

    async def finish_run(self, user_id: str, run_generation: Optional[int] = None):
        """Mark a run as finished.
        
        Args:
            user_id: User identifier
            run_generation: Generation of the run that finished (for race protection)
        """
        lock = self._get_lock(user_id)
        async with lock:
            session = self._get_session(user_id)
            session.last_activity = time.time()  # Update activity timestamp
            
            # Race protection: only clear if this is the current generation
            if run_generation is None or run_generation == session.run_generation:
                if self._store is not None and session.store_run_id is not None:
                    # Atomically take pending (keeping the claim and the text
                    # durable for the follow-up) or release, so no queued text
                    # is stranded. The store copy includes any earlier
                    # unconsumed handoff, so it replaces the local slot.
                    handoff = await asyncio.to_thread(
                        self._store.release_or_handoff, user_id, session.store_run_id
                    )
                    session.queued_in_store = False
                    session.pending_message = handoff
                    session.store_handoff = handoff
                    if handoff is None:
                        session.store_run_id = None
                session.is_running = False
                session.interrupt_controller = None
                session.start_time = None
                session.agent = None

    def register_agent(self, user_id: str, agent: Any) -> None:
        """Register the live agent handle for a user's run (for STEER mode).

        The gateway calls this once the run is active so that subsequent
        mid-run messages in STEER mode can be injected into the agent's
        steering queue via ``agent.steer(...)``.

        Args:
            user_id: User identifier
            agent: The Agent instance handling this user's run
        """
        session = self._get_session(user_id)
        session.agent = agent

    def get_interrupt_controller(self, user_id: str) -> Optional["InterruptController"]:
        """Get the interrupt controller for a user's current run.
        
        Args:
            user_id: User identifier
            
        Returns:
            InterruptController if run is active, None otherwise
        """
        session = self._get_session(user_id)
        if session.is_running:
            return session.interrupt_controller
        return None

    def get_run_status(self, user_id: str) -> Dict[str, Any]:
        """Get run status for a user.
        
        Args:
            user_id: User identifier
            
        Returns:
            Dict with run status information
        """
        session = self._get_session(user_id)
        
        status = {
            "is_running": session.is_running,
            "run_generation": session.run_generation,
            "has_pending": session.pending_message is not None or session.queued_in_store,
            "busy_mode": self._busy_mode.value
        }
        
        if session.start_time:
            status["elapsed_seconds"] = int(time.time() - session.start_time)
            
        if session.pending_message:
            status["pending_preview"] = session.pending_message[:100] + "..." if len(session.pending_message) > 100 else session.pending_message
            
        return status

    @property
    def active_sessions_count(self) -> int:
        """Number of sessions with active runs."""
        return sum(1 for session in self._sessions.values() if session.is_running)

    def cleanup_stale_sessions(self, max_age_seconds: int = 3600) -> int:
        """Clean up stale sessions older than max_age_seconds.
        
        Args:
            max_age_seconds: Maximum age in seconds
            
        Returns:
            Number of sessions cleaned up
        """
        if max_age_seconds <= 0:
            return 0
            
        now = time.time()
        stale_users = []
        
        for user_id, session in self._sessions.items():
            # Clean up based on last activity instead of only active runs
            if (now - session.last_activity) > max_age_seconds:
                stale_users.append(user_id)
                
        for user_id in stale_users:
            # A shared-store claim left here expires after its lease.
            del self._sessions[user_id]
            self._locks.drop(user_id)
            
        if stale_users:
            logger.debug(f"SessionRunControl: cleaned up {len(stale_users)} stale sessions")
            
        return len(stale_users)