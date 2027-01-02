"""
Presentation-based approval system for tool executions.

Replaces the legacy text-classification approach with structured
interactive UI (buttons) for approval decisions.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections import deque
from typing import Any, Callable, Deque, Dict, Iterable, List, Optional, Set, TYPE_CHECKING

if TYPE_CHECKING:
    from praisonaiagents.bots.presentation import MessagePresentation
    from praisonaiagents.approval import ApprovalStoreProtocol

logger = logging.getLogger(__name__)

# Bound replay/audit retention so long-running bots don't grow unboundedly.
# The newest N resolved ids/audit entries are retained; older ones are evicted.
_DEFAULT_HISTORY_LIMIT = 1000

# How often a waiting approval checks that its turn was not stopped.
_LIVENESS_POLL_SECONDS = 1.0


def _duration(seconds: float) -> str:
    """``300`` as ``5 min``, ``90`` as ``90 s``."""
    minutes, rest = divmod(seconds, 60)
    return f"{seconds:g} s" if rest or not minutes else f"{minutes:g} min"


def _turn_is_live(liveness: Optional[Callable[[], bool]]) -> bool:
    """``False`` once the turn that asked was stopped or replaced."""
    try:
        return liveness is None or bool(liveness())
    except Exception:  # noqa: BLE001 - as in core, a broken probe ends nothing
        logger.debug("Approval liveness probe failed", exc_info=True)
        return True


class PresentationApprovalHandler:
    """Handles tool approvals using interactive presentations.

    When an optional :class:`ApprovalStoreProtocol` backend is supplied, pending
    approvals are persisted durably so they survive a process restart: a late
    "Allow"/"Deny" tap that arrives after the restart still resolves, and every
    decision is recorded as an audit trail.  Without a store the handler keeps
    the original in-memory, zero-dependency behaviour.
    """

    def __init__(
        self,
        store: Optional["ApprovalStoreProtocol"] = None,
        history_limit: int = _DEFAULT_HISTORY_LIMIT,
    ):
        """Initialize the approval handler.

        Args:
            store: Optional durable store implementing ``ApprovalStoreProtocol``.
                   When ``None`` (default) pending approvals are in-memory only.
            history_limit: Maximum number of resolved approval ids and audit
                entries to retain. Bounds memory for long-running bots; the
                oldest entries are evicted once the limit is exceeded. Replay
                protection still holds for the most recent ``history_limit``
                approvals, which far exceeds any realistic in-flight window.
        """
        self._pending_approvals: Dict[str, Dict[str, Any]] = {}
        self._approval_futures: Dict[str, asyncio.Future] = {}
        self._store = store
        # Audit trail of resolved approvals for replay protection and
        # accountability. Records who resolved each approval, the decision,
        # and when. A resolved id is single-use: subsequent callbacks for it
        # are treated as no-ops. Both containers are bounded (FIFO eviction)
        # to avoid unbounded memory growth in long-running bots.
        self._history_limit = max(1, int(history_limit))
        self._audit_log: Deque[Dict[str, Any]] = deque(maxlen=self._history_limit)
        self._resolved_ids: Set[str] = set()
        # Insertion-ordered queue mirroring _resolved_ids for FIFO eviction.
        self._resolved_order: Deque[str] = deque()
        # Strong references: the event loop itself only keeps weak ones.
        self._background: Set[asyncio.Task] = set()

    def _run_in_background(self, coro: Any) -> None:
        task = asyncio.get_running_loop().create_task(coro)
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    def _mark_resolved(self, approval_id: str) -> None:
        """Record an approval id as resolved with bounded FIFO retention.

        Evicts the oldest resolved id once the configured ``history_limit`` is
        exceeded so replay-protection state cannot grow without bound.
        """
        if approval_id in self._resolved_ids:
            return
        self._resolved_ids.add(approval_id)
        self._resolved_order.append(approval_id)
        while len(self._resolved_order) > self._history_limit:
            oldest = self._resolved_order.popleft()
            self._resolved_ids.discard(oldest)

    async def request_approval(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        risk_level: str = "medium",
        channel_send_func: Optional[Any] = None,
        target: Optional[str] = None,
        timeout: float = 60.0,
        allowed_actors: Optional[Iterable[str]] = None,
        approval_id: Optional[str] = None,
        agent_name: Optional[str] = None,
        session_id: Optional[str] = None,
        channel_edit_func: Optional[Any] = None,
        liveness: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        """Request approval for a tool execution using buttons.

        A request that ends without an answer (timeout, stopped turn, cancelled
        caller) shows that on its card, without buttons. For a tap, the channel
        that received it updates the card.

        Args:
            tool_name: Name of the tool requiring approval
            arguments: Tool arguments to approve
            risk_level: Risk level (low/medium/high)
            channel_send_func: Function to send the presentation. May return a
                handle of the sent message for ``channel_edit_func``. Also gets
                the outcome, as a text without buttons, if that cannot be used.
            target: Target chat/channel ID
            timeout: Timeout in seconds
            allowed_actors: Optional set of actor (user) IDs permitted to
                resolve this approval (e.g. the requesting user plus any
                configured ``owner_user_id``/``admin_users``). When provided,
                only these actors may approve/deny; any other clicker is
                rejected. When ``None``, any actor may resolve (legacy
                behaviour, backward compatible).
            approval_id: Optional stable correlation id (auto-generated when
                         omitted) used to match an inbound callback after a
                         restart.
            agent_name: Optional agent that triggered the call (persisted for
                        restart-safe audit).
            session_id: Optional session identifier (persisted for restart-safe
                        audit).
            channel_edit_func: Optional async ``(target, handle, text)`` that
                replaces a sent message, buttons included. Without it, or if it
                fails, the outcome is sent as a new message.
            liveness: Optional predicate that turns ``False`` when the turn was
                stopped or replaced, which ends the wait as a refusal.

        Returns:
            Dict with 'approved' (bool), 'reason' (str), and 'modified_args' (dict)
        """
        from praisonaiagents.bots.presentation import MessagePresentation
        
        # Generate unique approval ID (stable correlation id). Use the full
        # UUID hex — truncating risks collisions in the durable store.
        if approval_id is None:
            approval_id = uuid.uuid4().hex
        
        # Normalize the authorized actor set (str-typed for cross-platform IDs)
        normalized_actors: Optional[Set[str]] = (
            {str(a) for a in allowed_actors} if allowed_actors is not None else None
        )
        
        # Store approval context
        self._pending_approvals[approval_id] = {
            "tool_name": tool_name,
            "arguments": arguments,
            "risk_level": risk_level,
            "allowed_actors": normalized_actors,
            "target": target,
            "liveness": liveness,
        }

        # Create approval future
        future = asyncio.get_running_loop().create_future()
        self._approval_futures[approval_id] = future

        sending: Optional[asyncio.Future] = None

        def show(outcome: str) -> None:
            if sending is not None:
                # In the background, so a slow chat does not hold up the agent.
                self._run_in_background(self._settle_card(
                    target, sending, f"{outcome}\nNot run: {tool_name}",
                    channel_send_func, channel_edit_func,
                ))

        try:
            # Persist pending approval durably (survives restart) if a store exists
            await self._persist_pending(
                approval_id, tool_name, arguments, risk_level, target, timeout,
                agent_name=agent_name, session_id=session_id,
            )

            # Create approval presentation
            presentation = self._create_approval_presentation(
                approval_id, tool_name, arguments, risk_level, timeout
            )

            # Send presentation if channel function provided. If delivery fails the
            # caller can never resolve, so fail fast instead of waiting out the
            # timeout on an approval no user ever saw — and clear the durable row.
            if channel_send_func and target:
                try:
                    # Shielded, as a card that is on its way when the caller is
                    # cancelled can only be edited once its handle is known.
                    sending = asyncio.ensure_future(channel_send_func(target, presentation))
                    await asyncio.shield(sending)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.exception("Failed to send approval presentation")
                    self._pending_approvals.pop(approval_id, None)
                    self._approval_futures.pop(approval_id, None)
                    result = {
                        "approved": False,
                        "reason": "Failed to deliver approval request",
                        "modified_args": {},
                    }
                    await self._record_decision(
                        approval_id, result, approver="system", terminal="expired"
                    )
                    return result

            ended = await self._wait_for_answer(future, timeout, liveness)
        except asyncio.CancelledError:
            # A time limit of the caller, or a shutdown. The stored row stays
            # open, so a tap after a restart is still recorded.
            if self._end_unanswered(approval_id, tool_name, "cancelled", "Approval cancelled"):
                show("🛑 Closed without an answer")
            raise

        if ended is None:
            return future.result()
        result = self._end_unanswered(
            approval_id, tool_name, ended,
            f"Approval timed out after {timeout} seconds" if ended == "timeout"
            else "Approval cancelled: the turn was stopped or replaced",
        )
        if result is None:
            return await future  # A tap was first; its answer is on the way.
        show(f"⏲️ Timed out after {_duration(timeout)}" if ended == "timeout"
             else "🛑 Cancelled: the turn was stopped or replaced")
        # Record as an explicit 'expired' terminal state (not 'denied').
        await self._record_decision(
            approval_id, result, approver="system", terminal="expired"
        )
        return result

    @staticmethod
    async def _wait_for_answer(
        future: asyncio.Future,
        timeout: Optional[float],
        liveness: Optional[Callable[[], bool]],
    ) -> Optional[str]:
        """Wait for the tap. Without one, return ``"timeout"`` or ``"cancelled"``."""
        loop = asyncio.get_running_loop()
        deadline = None if timeout is None else loop.time() + timeout
        while not future.done():
            if not _turn_is_live(liveness):
                return "cancelled"
            left = None if deadline is None else deadline - loop.time()
            if left is not None and left <= 0:
                return "timeout"
            if liveness is not None:
                left = _LIVENESS_POLL_SECONDS if left is None else min(left, _LIVENESS_POLL_SECONDS)
            await asyncio.wait({future}, timeout=left)
        return None

    def _end_unanswered(
        self, approval_id: str, tool_name: str, decision: str, reason: str
    ) -> Optional[Dict[str, Any]]:
        """Close a request nobody answered, so a late tap is a no-op.

        Returns the refusal, or ``None`` if a tap or :meth:`cleanup` was first.
        """
        if self._pending_approvals.pop(approval_id, None) is None:
            return None
        self._approval_futures.pop(approval_id, None)
        self._mark_resolved(approval_id)
        self._audit_log.append({
            "approval_id": approval_id,
            "tool_name": tool_name,
            "actor": None,
            "decision": decision,
            "approved": False,
            "timestamp": time.time(),
        })
        return {"approved": False, "reason": reason, "modified_args": {}}

    async def _settle_card(
        self, target: str, sending: asyncio.Future, text: str, send: Any, edit: Optional[Any]
    ) -> None:
        """Replace a card and its buttons by *text*, or send *text* as a note."""
        try:
            handle = await sending
            if handle is not None and edit is not None:
                await edit(target, handle, text)
                return
        except Exception:  # noqa: BLE001 - the note below still tells the user
            logger.warning("Could not edit an approval card", exc_info=True)
        from praisonaiagents.bots.presentation import MessagePresentation, PresentationBlock

        try:
            await send(target, MessagePresentation(blocks=[PresentationBlock.make_text(text)]))
        except Exception:  # noqa: BLE001 - the decision stands without it
            logger.warning("Could not send the outcome of an approval", exc_info=True)

    def card_state(self, approval_id: str, actor: Optional[str] = None) -> str:
        """What a tap that was not handled means for the card.

        ``"open"``: the actor may not answer, someone else still can.
        ``"settled"``: the request has ended, and whoever ended it updates the card.
        ``"stale"``: anything else, such as a request from before a restart.
        """
        context = self._pending_approvals.get(approval_id, {})
        if approval_id in self._resolved_ids or not _turn_is_live(context.get("liveness")):
            return "settled"
        if context and not self.is_authorized(approval_id, actor):
            return "open"
        return "stale"

    async def _persist_pending(
        self,
        approval_id: str,
        tool_name: str,
        arguments: Dict[str, Any],
        risk_level: str,
        target: Optional[str],
        timeout: float,
        agent_name: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> None:
        """Persist a pending approval to the durable store, if configured."""
        if self._store is None:
            return
        try:
            from praisonaiagents.approval import ApprovalRequest

            context: Dict[str, Any] = {"target": target} if target else {}
            actors = self._pending_approvals.get(approval_id, {}).get("allowed_actors")
            if actors is not None:
                context["allowed_actors"] = sorted(actors)
            request = ApprovalRequest(
                tool_name=tool_name,
                arguments=arguments,
                risk_level=risk_level,
                agent_name=agent_name,
                session_id=session_id,
                context=context,
                approval_id=approval_id,
            )
            await self._store.persist(
                approval_id, request, expires_at=time.time() + timeout
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Failed to persist pending approval %s", approval_id)

    async def _record_decision(
        self,
        approval_id: str,
        result: Dict[str, Any],
        approver: Optional[str] = None,
        terminal: Optional[str] = None,
    ) -> Optional[bool]:
        """Record a resolved decision to the durable store, if configured.

        ``terminal`` optionally pins the durable status (``"approved"`` /
        ``"denied"`` / ``"expired"``) so a timeout is audited distinctly from a
        user denial.

        Returns:
            ``None`` when no store is configured (nothing to record).
            Otherwise the store's ``resolve()`` result: ``True`` when a still
            -pending durable row was updated, ``False`` when the row was already
            resolved/expired (a stale callback). A persistence error also yields
            ``False`` so callers can detect that the decision was not durably
            recorded.
        """
        if self._store is None:
            return None
        try:
            from praisonaiagents.approval import ApprovalDecision

            metadata = {"terminal": terminal} if terminal else {}
            decision = ApprovalDecision(
                approved=bool(result.get("approved")),
                reason=result.get("reason", ""),
                modified_args=result.get("modified_args", {}),
                **{k: result[k] for k in ("removed_args",) if k in result},
                approver=approver,
                metadata=metadata,
            )
            return bool(await self._store.resolve(approval_id, decision))
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Failed to record approval decision %s", approval_id)
            return False

    async def rehydrate(
        self,
        allowed_actors: Optional[Iterable[str]] = None,
    ) -> int:
        """Re-hydrate outstanding pending approvals from the durable store.

        Called on startup so a late "Allow"/"Deny" tap that arrives after a
        restart can still be resolved by :meth:`handle_approval_command`.

        Args:
            allowed_actors: Optional actor allowlist to re-apply to every
                rehydrated approval. Without it, each keeps the actor set stored
                with its request. Pass the backend's configured allowlist here to keep
                rehydrated approvals fail-closed. When ``None`` the legacy
                unrestricted behaviour is preserved.

        Returns:
            Number of pending approvals re-hydrated.  ``0`` when no store is
            configured.
        """
        if self._store is None:
            return 0
        normalized_actors: Optional[Set[str]] = (
            {str(a) for a in allowed_actors} if allowed_actors is not None else None
        )
        count = 0
        try:
            lister = getattr(self._store, "list_pending", None) or self._store.load_pending
            pending = await lister()
        except Exception:
            logger.exception("Failed to load pending approvals from store")
            return 0
        loop = asyncio.get_running_loop()
        for approval_id, request in pending:
            if approval_id in self._pending_approvals:
                continue
            # With no configured list, keep the one this request was made with.
            actors = normalized_actors
            stored = (request.context or {}).get("allowed_actors")
            if actors is None and stored is not None:
                actors = {str(a) for a in stored}
            self._pending_approvals[approval_id] = {
                "tool_name": request.tool_name,
                "arguments": request.arguments,
                "risk_level": request.risk_level,
                "target": (request.context or {}).get("target"),
                # A rehydrated approval keeps its actor authorisation.
                "allowed_actors": actors,
                # Flag so handle_approval_command treats the durable store as
                # the source of truth and ignores a stale tap on an already
                # expired/resolved row.
                "rehydrated": True,
            }
            self._approval_futures[approval_id] = loop.create_future()
            count += 1
        return count
    
    def _create_approval_presentation(
        self,
        approval_id: str,
        tool_name: str,
        arguments: Dict[str, Any],
        risk_level: str,
        timeout: Optional[float] = None,
    ) -> "MessagePresentation":
        """Create an approval presentation with buttons.

        Args:
            approval_id: Unique approval ID
            tool_name: Name of the tool
            arguments: Tool arguments
            risk_level: Risk level
            timeout: Seconds the user has to answer, shown on the card

        Returns:
            MessagePresentation with approval buttons
        """
        from praisonaiagents.bots.presentation import (
            MessagePresentation,
            PresentationBlock,
            PresentationButton,
            PresentationAction,
            ActionType,
            ButtonStyle,
        )
        
        # Show the arguments in full. Do not clip them here: the channel
        # renderer's ``adapt_presentation`` removes the Approve buttons when the
        # card exceeds the channel limit, so a clipped card is deny-only.
        import json
        args_str = json.dumps(arguments, indent=2, default=str)

        # Create prompt text
        risk_emoji = {"low": "🟢", "medium": "🟡", "high": "🔴"}.get(risk_level, "⚠️")
        expiry = "" if timeout is None else f"\nExpires in {_duration(timeout)}"
        prompt = f"{risk_emoji} **Tool Approval Required**\n\nTool: `{tool_name}`\nRisk: {risk_level}{expiry}\n\nArguments:\n```\n{args_str}\n```"
        
        # Create approval buttons
        buttons = [
            PresentationButton(
                label="✅ Approve",
                action=PresentationAction(
                    type=ActionType.COMMAND,
                    command=f"/approve {approval_id} allow"
                ),
                style=ButtonStyle.SUCCESS,
                priority=10,
            ),
            PresentationButton(
                label="❌ Deny",
                action=PresentationAction(
                    type=ActionType.COMMAND,
                    command=f"/approve {approval_id} deny"
                ),
                style=ButtonStyle.DANGER,
                priority=9,
            ),
        ]
        
        # Add "Always Allow" for low-risk tools
        if risk_level == "low":
            buttons.insert(1, PresentationButton(
                label="✅ Always Allow",
                action=PresentationAction(
                    type=ActionType.COMMAND,
                    command=f"/approve {approval_id} always"
                ),
                style=ButtonStyle.PRIMARY,
                priority=8,
            ))
        
        # Create presentation
        return MessagePresentation(blocks=[
            PresentationBlock.make_text(prompt),
            PresentationBlock.make_buttons(buttons),
            PresentationBlock.make_context(f"Approval ID: {approval_id}"),
        ])
    
    def is_authorized(self, approval_id: str, actor: Optional[str]) -> bool:
        """Check whether ``actor`` may resolve the given pending approval.

        Args:
            approval_id: The approval ID
            actor: The resolving user's ID (may be ``None`` if the channel
                could not determine it)

        Returns:
            True if the approval has no actor restriction, or ``actor`` is in
            the approval's ``allowed_actors`` set. False otherwise (including
            when the approval is unknown/already resolved).
        """
        context = self._pending_approvals.get(approval_id)
        if context is None:
            return False
        allowed_actors = context.get("allowed_actors")
        if allowed_actors is None:
            return True
        return actor is not None and str(actor) in allowed_actors

    async def handle_approval_command(
        self,
        approval_id: str,
        decision: str,
        modified_args: Optional[Dict[str, Any]] = None,
        actor: Optional[str] = None,
        approver: Optional[str] = None,
        removed_args: Optional[List[str]] = None,
    ) -> bool:
        """Handle an approval command from a button click.
        
        Args:
            approval_id: The approval ID
            decision: The decision (allow/deny/always)
            modified_args: Optional changed arguments; one left out keeps its value
            actor: ID of the user resolving the approval. When the approval
                was created with ``allowed_actors``, the actor must be a member
                of that set or the callback is rejected (and the pending
                approval is left intact for an authorized actor to resolve).
            approver: Optional identity of who approved (for the durable audit
                trail). Defaults to ``actor`` when omitted.
            removed_args: Optional names of arguments to remove from the call
            
        Returns:
            True if handled, False if the approval is unknown, already
            resolved (replay), or the actor is not authorized.
        """
        # Replay protection: an already-resolved id is single-use.
        if approval_id in self._resolved_ids:
            logger.warning(
                f"Approval {approval_id} already resolved; ignoring duplicate "
                f"callback from actor '{actor}'"
            )
            return False

        # Check if approval exists
        if approval_id not in self._pending_approvals:
            logger.warning(f"Approval {approval_id} not found or already processed")
            return False
        
        # Enforce actor authorization. Do NOT pop the pending approval on an
        # unauthorized attempt, so the legitimate actor can still resolve it.
        if not self.is_authorized(approval_id, actor):
            logger.warning(
                f"Actor '{actor}' not authorized for approval {approval_id}; "
                f"rejecting"
            )
            self._audit_log.append({
                "approval_id": approval_id,
                "tool_name": self._pending_approvals[approval_id].get("tool_name"),
                "actor": str(actor) if actor is not None else None,
                "decision": decision,
                "approved": False,
                "authorized": False,
                "timestamp": time.time(),
            })
            return False
        
        # Peek at context without committing to resolution yet. A rehydrated
        # approval may already be expired/resolved in the durable store, in
        # which case this is a stale tap and must not look handled.
        context = self._pending_approvals[approval_id]
        if not _turn_is_live(context.get("liveness")):
            logger.info("Approval %s ignored: its turn was stopped or replaced", approval_id)
            return False  # The waiter is about to close it.
        is_rehydrated = self._approval_futures.get(approval_id) is None or context.get(
            "rehydrated", False
        )

        both = set(modified_args or ()) & set(removed_args or ())
        if both:
            logger.warning("Approval %s stays open: %s both changed and removed", approval_id, sorted(both))
            return False

        # Create result
        result = {
            "approved": decision in ("allow", "always"),
            "reason": f"User clicked {decision} button",
            "modified_args": modified_args or {},
        }
        if removed_args:  # only then, as an older praisonaiagents has no such field
            result["removed_args"] = removed_args

        # Add always-allow flag if applicable
        if decision == "always":
            result["always_allow"] = True
            result["reason"] = "User granted permanent approval for this tool"

        # Record the decision durably (audit trail + survives the waiter).
        # Default the durable approver to the resolving actor when not given.
        recorded = await self._record_decision(
            approval_id, result, approver=approver or actor
        )

        # For a rehydrated approval (no original waiter), the durable store is
        # the source of truth. If resolve() matched no pending row (already
        # expired/resolved), this is a stale tap: do not mark it handled, and
        # leave state untouched so the audit trail stays accurate.
        if recorded is False and is_rehydrated:
            logger.warning(
                "Ignoring stale callback for approval %s from actor '%s' "
                "(durable row already resolved or expired)",
                approval_id,
                actor,
            )
            return False

        # Commit the resolution (single-use from here on), unless the turn or the
        # request ended, or another tap won, while the decision was being stored.
        if (not _turn_is_live(context.get("liveness"))
                or self._pending_approvals.pop(approval_id, None) is None):
            return False
        future = self._approval_futures.pop(approval_id, None)
        self._mark_resolved(approval_id)

        # Record the resolution for audit (who/what/when/decision)
        self._audit_log.append({
            "approval_id": approval_id,
            "tool_name": context.get("tool_name"),
            "actor": str(actor) if actor is not None else None,
            "decision": decision,
            "approved": result["approved"],
            "authorized": True,
            "timestamp": time.time(),
        })

        # Complete the future (may be absent after a restart re-hydration)
        if future is not None:
            def answer() -> None:
                if not future.done():
                    future.set_result(result)

            loop = future.get_loop()
            if loop is asyncio.get_running_loop():
                answer()
            elif not loop.is_closed():
                # set_result() from another thread does not wake the waiting loop.
                loop.call_soon_threadsafe(answer)

        return True
    
    @property
    def audit_log(self) -> List[Dict[str, Any]]:
        """Return the immutable-ish audit trail of resolved approvals.

        Each entry records ``approval_id``, ``tool_name``, ``actor``,
        ``decision``, ``approved``, and ``timestamp``. Entries are copied so
        callers cannot mutate the handler's internal audit trail.
        """
        return [dict(entry) for entry in self._audit_log]
    
    def parse_approval_callback(self, callback_data: str) -> Optional[Dict[str, str]]:
        """Parse approval callback data from button clicks.
        
        Args:
            callback_data: Callback data from button click
            
        Returns:
            Dict with 'approval_id' and 'decision' if valid, None otherwise
        """
        # Handle command-style callbacks (cmd:/approve <id> <decision>)
        if callback_data.startswith("cmd:"):
            parts = callback_data[4:].split()
            if len(parts) >= 3 and parts[0] == "/approve":
                return {
                    "approval_id": parts[1],
                    "decision": parts[2],
                }
        
        # Handle direct approval callbacks
        if callback_data.startswith("approve:"):
            parts = callback_data[8:].split(":", 1)
            if len(parts) == 2:
                return {
                    "approval_id": parts[0],
                    "decision": parts[1],
                }
        
        return None
    
    def cleanup(self) -> None:
        """Clean up in-memory pending approvals.

        In-memory futures are cancelled, but when a durable store is configured
        the persisted pending rows remain on disk so a late tap after a restart
        is still resolvable via :meth:`rehydrate`.
        """
        # Cancel all pending futures
        for future in self._approval_futures.values():
            if not future.done():
                future.cancel()
        
        self._pending_approvals.clear()
        self._approval_futures.clear()


# Global instance for convenience
_global_handler = None


def get_approval_handler(
    store: Optional["ApprovalStoreProtocol"] = None,
) -> PresentationApprovalHandler:
    """Get the global approval handler instance.

    Args:
        store: Optional durable store. Applied to the global handler when it is
               first created, or attached to an existing handler that has none.
    """
    global _global_handler
    if _global_handler is None:
        _global_handler = PresentationApprovalHandler(store=store)
    elif store is not None and _global_handler._store is None:
        _global_handler._store = store
    return _global_handler