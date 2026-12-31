"""
Gateway-backed approval backend for PraisonAI.

Routes tool-execution approval requests through the PraisonAI gateway's
:class:`ExecApprovalManager`.  Implements
:class:`praisonaiagents.approval.protocols.ApprovalProtocol` so it can be
used as a drop-in replacement for ``ConsoleBackend`` or ``AutoApproveBackend``.

This is a *heavy implementation* and lives in the wrapper, not the core SDK.

Design:
  - Fail-closed: if the gateway is unreachable or times out, the tool is DENIED.
  - Async-safe: uses ``asyncio.wait_for`` for timeout management.
  - Thread-safe: safe to share across agents.
"""

from __future__ import annotations

import asyncio
import json
import logging
from concurrent.futures import Future
from threading import Lock
from typing import Optional

from praisonaiagents.approval.protocols import (
    ApprovalDecision,
    ApprovalRequest,
)

from .exec_approval import (
    ExecApprovalManager,
    Resolution,
    get_exec_approval_manager,
)

logger = logging.getLogger(__name__)


class GatewayApprovalBackend:
    """Approval backend that delegates to the gateway's approval queue.

    When an agent calls a dangerous tool, this backend:
    1. Registers a pending request with :class:`ExecApprovalManager`.
    2. Waits (with timeout) for a human to resolve it via the gateway API.
    3. Returns :class:`ApprovalDecision` to the agent.

    If the timeout is reached, the request is **denied** (fail-closed).
    Concurrent identical requests in one Agent turn share a prompt. An
    approval for one call covers only the first request.

    Args:
        manager: Optional :class:`ExecApprovalManager` instance.
                 Falls back to the global singleton.
        timeout: Seconds to wait for a human decision (default 120).
        notify_url: Optional HTTP endpoint to POST a notification when
                    a request is pending (e.g. a push relay). Values that
                    look like secrets are masked, as far as they can be
                    recognised. In ``gateway.yaml`` it is
                    ``approval_notify_url`` of a channel.

    Example::

        from praisonai_bot.gateway.gateway_approval import GatewayApprovalBackend
        from praisonaiagents import Agent, ApprovalConfig

        backend = GatewayApprovalBackend(timeout=60)
        agent = Agent(
            name="deployer",
            approval=ApprovalConfig(backend=backend, all_tools=True),
        )
    """

    def __init__(
        self,
        manager: Optional[ExecApprovalManager] = None,
        timeout: float = 120.0,
        notify_url: Optional[str] = None,
    ) -> None:
        self._manager = manager
        self._timeout = timeout
        self._notify_url = notify_url
        self._inflight: dict[tuple[int, str], Future[Optional[ApprovalDecision]]] = {}
        self._inflight_lock = Lock()

    @property
    def manager(self) -> ExecApprovalManager:
        if self._manager is None:
            self._manager = get_exec_approval_manager()
        return self._manager

    async def request_approval(self, request: ApprovalRequest) -> ApprovalDecision:
        """Route the approval request through the gateway.

        Satisfies :class:`praisonaiagents.approval.protocols.ApprovalProtocol`.
        """
        key = self._pending_key(request)
        if key is None:
            return await self._request_approval(request)

        with self._inflight_lock:
            pending = self._inflight.get(key)
            leader = pending is None
            if leader:
                pending = self._inflight[key] = Future()

        if not leader:
            try:
                decision = await asyncio.wait_for(
                    asyncio.shield(asyncio.wrap_future(pending)), self._timeout,
                )
            except asyncio.TimeoutError:
                decision = None
            if decision is None:
                return ApprovalDecision(approved=False, reason="Approval request did not complete")
            if decision.approved:
                if self.manager._is_always_allowed(
                    request.tool_name, request.arguments, request.agent_name or "",
                ):
                    return ApprovalDecision(
                        approved=True, reason="allow-always", approver="gateway:human",
                    )
                return ApprovalDecision(
                    approved=False,
                    reason="Matching pending request handled by the first call. Do not retry the duplicate.",
                )
            return ApprovalDecision(approved=False, reason=decision.reason, approver=decision.approver)

        decision = None
        try:
            decision = await self._request_approval(request)
            return decision
        finally:
            with self._inflight_lock:
                del self._inflight[key]
            pending.set_result(decision)

    def _pending_key(self, request: ApprovalRequest) -> Optional[tuple[int, str]]:
        try:
            from praisonaiagents.approval.utils import get_active_approval_turn
        except ImportError:
            # Older supported core SDKs do not expose the per-turn context.
            return None

        turn = get_active_approval_turn(self)
        if turn is None:
            return None
        try:
            identity = json.dumps(
                (
                    request.tool_name, request.arguments, request.risk_level,
                    request.agent_name, request.session_id,
                    sorted(set(request.authorized_reviewers or ())), request.context,
                ),
                sort_keys=True, allow_nan=False,
            )
        except (TypeError, ValueError, RecursionError):
            return None
        return turn, identity

    async def _request_approval(self, request: ApprovalRequest) -> ApprovalDecision:
        # Bind this pending approval to the originating turn's liveness when the
        # caller stamped a session id / run generation (the latter travels in
        # ``context`` to avoid widening the core contract). Both optional and a
        # no-op when absent, preserving today's unbound behaviour.
        run_generation = None
        if isinstance(request.context, dict):
            run_generation = request.context.get("run_generation")

        request_id, future = await self.manager.register(
            tool_name=request.tool_name,
            arguments=request.arguments,
            agent_name=request.agent_name or "",
            risk_level=request.risk_level,
            authorized_reviewers=request.authorized_reviewers,
            session_id=request.session_id,
            run_generation=run_generation,
        )

        # Fire optional notification (fire-and-forget). A request that is settled
        # already (allow-always, superseded turn) has nothing to answer.
        pending_notify = None
        if self._notify_url and not future.done():
            pending_notify = asyncio.create_task(self._notify(request_id, request))

        # Wait for resolution (fail-closed on timeout)
        try:
            resolution: Resolution = await asyncio.wait_for(
                future, timeout=self._timeout,
            )
        except asyncio.CancelledError:
            # Settle the durable row before re-raising so a cancelled turn does
            # not leave a permanently pending approval in the store.
            self.manager.resolve(
                request_id,
                Resolution(approved=False, reason="cancelled",
                           resolver="gateway:cancel"),
                system=True,
            )
            await self.manager.flush()
            raise
        except asyncio.TimeoutError:
            # Settle the durable row as a terminal denial (fail-closed) so a
            # restart cannot resurrect a timed-out approval.
            self.manager.resolve(
                request_id,
                Resolution(approved=False, reason="timeout",
                           resolver="gateway:timeout"),
                system=True,
            )
            await self.manager.flush()
            logger.warning(
                "Approval timeout for request %s (tool=%s) — DENIED",
                request_id, request.tool_name,
            )
            # Settle the notified channel so a stale "pending" card is not
            # left looking actionable: tell it the action did NOT run.
            if pending_notify is not None:
                asyncio.create_task(
                    self._notify_timed_out(pending_notify, request_id, request),
                )
            return ApprovalDecision(
                approved=False,
                reason=f"Approval timed out after {self._timeout}s",
                approver="gateway:timeout",
            )

        return ApprovalDecision(
            approved=resolution.approved,
            reason=resolution.reason,
            approver="gateway:human",
        )

    async def _notify_timed_out(
        self, pending: asyncio.Task, request_id: str, request: ApprovalRequest,
    ) -> None:
        """Send ``timed_out`` only after ``pending`` lands, so the receiver
        never sees the settle before the card it settles."""
        await asyncio.gather(pending, return_exceptions=True)
        await self._notify(request_id, request, status="timed_out")

    async def _notify(
        self, request_id: str, request: ApprovalRequest, status: str = "pending",
    ) -> None:
        """POST a notification to the configured webhook (fire-and-forget).

        ``status`` is ``"pending"`` when the request is created and
        ``"timed_out"`` when it expires unanswered (the tool was not run).
        """
        try:
            import aiohttp
            from praisonaiagents.context.artifacts import redact_content

            payload = {
                "request_id": request_id,
                "status": status,
                "tool_name": request.tool_name,
                # The URL may be a third-party relay. The gateway API has the full request.
                "arguments": redact_content(request.arguments),
                "agent_name": request.agent_name,
                "risk_level": request.risk_level,
            }
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    self._notify_url, json=payload, timeout=aiohttp.ClientTimeout(total=10),
                    # The request goes to the configured host only. A followed 301
                    # or 302 would also turn into a GET without the notice.
                    allow_redirects=False,
                ) as resp:
                    if resp.status >= 300:
                        logger.warning("Notify webhook returned %d", resp.status)
        except ImportError:
            logger.debug("aiohttp not installed — skipping notify webhook")
        except Exception as exc:
            # Not the message: it can hold the URL, and that can hold a token.
            logger.warning("Notify webhook failed: %s", type(exc).__name__)
