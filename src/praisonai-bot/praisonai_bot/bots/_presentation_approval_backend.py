"""
Durable, actor-authorised :class:`ApprovalProtocol` backend.

Wires the otherwise-orphaned :class:`PresentationApprovalHandler` (+ optional
:class:`ApprovalStore`) into the standard ``ApprovalProtocol`` contract used by
``Agent(approval=...)`` and every chat channel.

Unlike the bespoke per-channel backends (``TelegramApproval``,
``SlackApproval``, ``DiscordApproval``, …) this path:

* **Authorises** the approver against an ``allowed_actors`` set, so a stranger
  or unrelated group member cannot approve a privileged tool/exec call.
* **Persists** pending approvals to SQLite and **rehydrates** them on restart,
  so an in-flight decision survives a process restart.
* Carries an **unguessable approval id** in the button callback payload, so a
  decision binds to a specific request instead of being matched by message id.
* Does **not** route the allow/deny decision through an LLM classifier.

The backend is transport-agnostic: a channel supplies an async
``channel_send_func(target, presentation)`` that renders the approval
presentation (buttons) on the wire, and feeds button taps back in via
:meth:`handle_callback`.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Iterable, Optional, Set

from ._approval_base import NO_APPROVAL_CHAT, origin_chat, turn_approvers
from ._presentation_approval import PresentationApprovalHandler

logger = logging.getLogger(__name__)

# A worker thread waits this much longer than the approval, so it gets the
# "timed out" decision instead of an exception.
_RESULT_GRACE_SECONDS = 5.0


class PresentationApprovalBackend:
    """``ApprovalProtocol`` backend backed by :class:`PresentationApprovalHandler`.

    Satisfies :class:`praisonaiagents.approval.protocols.ApprovalProtocol`
    (structural ``request_approval(request) -> ApprovalDecision``) while adding
    actor-authorisation, durable persistence and replay protection.

    Args:
        store: Optional durable store implementing ``ApprovalStoreProtocol``
            (e.g. :class:`ApprovalStore`). When supplied, pending approvals are
            persisted and survive a restart.
        allowed_actors: Optional set of actor (user) IDs permitted to resolve an
            approval (owner / operator scope). When ``None``, an approval asked
            in the chat of the turn is resolved by that turn's sender only;
            any other one by any actor.
        channel_send_func: Optional async callable ``(target, presentation)``
            used to render the approval presentation on a chat channel.
        target: Optional default channel/chat id passed to ``channel_send_func``.
        timeout: Seconds to wait for a decision before failing closed.
        channel_edit_func: Optional async callable ``(target, handle, text)``
            that replaces a card once its request ended without an answer.
            ``handle`` is what ``channel_send_func`` returned. Without it the
            outcome is sent as a new message.
        follow_origin: A platform such as ``"telegram"``. A turn on it whose
            sender is in ``allowed_actors`` is asked in the turn's own chat
            instead of ``target``.
    """

    def __init__(
        self,
        store: Optional[Any] = None,
        allowed_actors: Optional[Iterable[str]] = None,
        channel_send_func: Optional[Any] = None,
        target: Optional[str] = None,
        timeout: float = 300.0,
        channel_edit_func: Optional[Any] = None,
        follow_origin: Optional[str] = None,
    ) -> None:
        self._handler = PresentationApprovalHandler(store=store)
        self._allowed_actors: Optional[Set[str]] = (
            {str(a) for a in allowed_actors} if allowed_actors is not None else None
        )
        self._channel_send_func = channel_send_func
        self._channel_edit_func = channel_edit_func
        self._target = target
        # The platform whose turns are asked in their own chat; ``target`` is for the rest.
        self._follow_origin = follow_origin
        self._timeout = timeout
        # The loop the channel runs on: taps arrive there, and the bot's HTTP
        # client belongs to it.
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self.bind_loop()

    def bind_loop(self) -> None:
        """Remember the running loop as the channel's loop (no-op without one)."""
        try:
            self._loop = asyncio.get_running_loop()
        except RuntimeError:
            pass

    def has_pending(self) -> bool:
        """Whether a turn waits for a tap on one of the cards."""
        return any(not f.done() for f in self._handler._approval_futures.values())

    @property
    def handler(self) -> PresentationApprovalHandler:
        """The underlying durable, authorised approval handler."""
        return self._handler

    @property
    def audit_log(self):
        """Audit trail of resolved approvals (who/what/decision/when)."""
        return self._handler.audit_log

    async def rehydrate(self) -> int:
        """Restore outstanding pending approvals from the durable store.

        Call once on startup so a late "Allow"/"Deny" tap that arrives after a
        restart still resolves. The backend's configured ``allowed_actors`` are
        re-applied to every rehydrated approval so a restart does not silently
        drop the actor authorisation that secured the original request.
        Returns the number re-hydrated (0 with no store).
        """
        self.bind_loop()
        return await self._handler.rehydrate(allowed_actors=self._allowed_actors)

    async def handle_callback(
        self,
        approval_id: str,
        decision: str,
        actor: Optional[str] = None,
        approver: Optional[str] = None,
        modified_args: Optional[dict] = None,
        removed_args: Optional[list] = None,
    ) -> bool:
        """Resolve a pending approval from an inbound button tap.

        The ``approval_id`` is the unguessable id carried in the button's
        callback payload. Only an actor in ``allowed_actors`` may resolve.
        Returns ``True`` when handled, ``False`` when unknown, already resolved
        (replay), or the actor is not authorised.
        """
        self.bind_loop()
        return await self._handler.handle_approval_command(
            approval_id,
            decision,
            modified_args=modified_args,
            removed_args=removed_args,
            actor=actor,
            approver=approver,
        )

    def card_state(self, approval_id: str, actor: Optional[str] = None) -> str:
        """See :meth:`PresentationApprovalHandler.card_state`."""
        return self._handler.card_state(approval_id, actor)

    # ── ApprovalProtocol ────────────────────────────────────────────────
    async def request_approval(self, request) -> Any:
        """Request approval for a tool execution (``ApprovalProtocol``).

        Authorises against ``allowed_actors``, persists durably, and waits for a
        decision carrying the request's unguessable ``approval_id``.
        """
        from praisonaiagents.approval.protocols import ApprovalDecision

        target = (request.context or {}).get("target")
        if not target and self._follow_origin:
            target = origin_chat(self._follow_origin, self._allowed_actors) or self._target
            if not target:
                return ApprovalDecision(approved=False, reason=NO_APPROVAL_CHAT)
        target = target or self._target

        result = await self._handler.request_approval(
            tool_name=request.tool_name,
            arguments=request.arguments,
            risk_level=request.risk_level,
            channel_send_func=self._channel_send_func,
            target=target,
            timeout=self._timeout,
            allowed_actors=turn_approvers(self._allowed_actors, target),
            approval_id=request.approval_id,
            agent_name=request.agent_name,
            session_id=request.session_id,
            channel_edit_func=self._channel_edit_func,
            liveness=getattr(request, "liveness", None),
        )

        return ApprovalDecision(
            approved=bool(result.get("approved")),
            reason=result.get("reason", ""),
            modified_args=result.get("modified_args", {}),
            **{k: result[k] for k in ("removed_args",) if k in result},
            metadata={"approval_id": request.approval_id},
        )

    def request_approval_sync(self, request) -> Any:
        """Synchronous :meth:`request_approval`, for a turn in a worker thread.

        Runs on the channel's own loop, so the buttons are sent there and the
        tap wakes the waiter.
        """
        from .._async_bridge import run_sync

        wait = self._timeout + _RESULT_GRACE_SECONDS
        loop = self._loop
        try:
            on_loop = asyncio.get_running_loop() is loop
        except RuntimeError:
            on_loop = False
        if loop is None or not loop.is_running() or on_loop:
            return run_sync(self.request_approval(request), timeout=wait)
        future = asyncio.run_coroutine_threadsafe(self.request_approval(request), loop)
        try:
            return future.result(timeout=wait)
        except BaseException:
            future.cancel()
            raise


__all__ = ["PresentationApprovalBackend"]
