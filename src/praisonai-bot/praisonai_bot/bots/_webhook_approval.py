"""
Webhook Approval Backend for PraisonAI Agents.

Implements the ApprovalProtocol by POSTing approval requests to an external
webhook URL and polling a status endpoint (or the same URL with GET) for the
decision.  Ideal for enterprise integrations, custom dashboards, and CI/CD
pipelines.

Usage::

    from praisonaiagents import Agent
    from praisonai_bot.bots import WebhookApproval

    agent = Agent(
        name="assistant",
        tools=[execute_command],
        approval=WebhookApproval(
            webhook_url="https://my-app.com/api/approvals",
        ),
    )
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
import uuid
from typing import Any, Dict, Iterable, Optional

from ._approval_base import (
    DEFAULT_APPROVAL_TIMEOUT,
    DurableApprovalMixin,
    explicit_approval,
    is_authorized_actor,
    normalize_approvers,
    reply_edits,
)

logger = logging.getLogger(__name__)


class WebhookApproval(DurableApprovalMixin):
    """Approval backend that sends HTTP webhook requests and polls for decisions.

    Posts a JSON payload to ``webhook_url`` with the approval request details,
    then polls ``status_url`` (defaults to ``webhook_url/{request_id}``) for
    the decision.

    The answer is a JSON object: ``approved`` (or a ``status`` such as
    ``"approved"`` or ``"denied"``), and optionally ``reason``, ``approver``,
    ``modified_args`` and ``removed_args``. ``modified_args`` is an object with
    the arguments to change, ``removed_args`` a list of names to leave out; all
    other arguments stay as they are. An approval whose changes cannot be read
    refuses the call.

    Satisfies :class:`praisonaiagents.approval.protocols.ApprovalProtocol`.

    Args:
        webhook_url: URL to POST approval requests to.  Falls back to
            ``APPROVAL_WEBHOOK_URL`` env var.
        status_url: URL template to GET decision status.  Use ``{request_id}``
            placeholder.  Defaults to ``webhook_url/{request_id}``.
        headers: Extra HTTP headers (e.g. auth tokens).
        timeout: Max seconds to wait for a response (default 300).
        poll_interval: Seconds between status polls (default 5.0).
        allowed_approvers: Optional allowlist of approver IDs permitted to
            resolve an approval. When provided, a decision whose ``approver``
            is not in the allowlist is dropped (polling continues) so an
            unauthorised responder to the status endpoint cannot resolve a
            gated tool. When ``None`` (default) any responder may decide
            (legacy behaviour, backward compatible). Falls back to a
            comma-separated ``WEBHOOK_APPROVERS`` env var when not passed.

    Example::

        from praisonai_bot.bots import WebhookApproval
        agent = Agent(
            name="bot",
            approval=WebhookApproval(
                webhook_url="https://hooks.example.com/approve",
                headers={"Authorization": "Bearer sk-xxx"},
            ),
        )
    """

    def __init__(
        self,
        webhook_url: Optional[str] = None,
        status_url: Optional[str] = None,
        headers: Optional[Dict[str, str]] = None,
        timeout: float = DEFAULT_APPROVAL_TIMEOUT,
        poll_interval: float = 5.0,
        allowed_approvers: Optional[Iterable[str]] = None,
        store: Optional[Any] = None,
    ):
        self._webhook_url = webhook_url or os.environ.get("APPROVAL_WEBHOOK_URL", "")
        if not self._webhook_url:
            raise ValueError(
                "Webhook URL is required. Pass webhook_url= or set APPROVAL_WEBHOOK_URL env var."
            )
        self._status_url = status_url
        self._headers = headers or {}
        self._timeout = timeout
        self._poll_interval = poll_interval
        self._allowed_approvers = normalize_approvers(allowed_approvers, "WEBHOOK_APPROVERS")
        self._init_store(store)

    def __repr__(self) -> str:
        return f"WebhookApproval(webhook_url={self._webhook_url!r})"

    def _approver_authorized(self, approver: Any) -> bool:
        """Return whether *approver* may resolve an approval.

        No-op (always ``True``) when no allowlist is configured (legacy
        behaviour). Otherwise the responder's ``approver`` must be in the
        allowlist, so an unauthorised party that can reach the status endpoint
        cannot resolve a gated tool.
        """
        return is_authorized_actor(
            None if approver is None else str(approver),
            self._allowed_approvers,
        )

    @staticmethod
    def _decision(data: Dict[str, Any], approved: bool, reason: str, request_id: str) -> Any:
        """The decision in *data*, an answer of the webhook. *reason* is the default."""
        from praisonaiagents.approval.protocols import ApprovalDecision

        fields = {
            "reason": data.get("reason", reason),
            "approver": data.get("approver"),
            "metadata": {"platform": "webhook", "request_id": request_id},
        }
        if not approved:
            return ApprovalDecision(approved=False, **fields)
        edits = {k: data[k] for k in ("modified_args", "removed_args") if data.get(k) is not None}
        changed, removed = edits.get("modified_args", {}), edits.get("removed_args", [])
        try:
            if not isinstance(changed, dict):
                raise ValueError(f"modified_args must be an object, not {type(changed).__name__}")
            if not isinstance(removed, list) or not all(isinstance(name, str) for name in removed):
                raise ValueError("removed_args must be a list of names")
            return ApprovalDecision(approved=True, **fields, **reply_edits(edits))
        except (TypeError, ValueError) as e:  # TypeError: a praisonaiagents without removed_args
            fields["reason"] = f"Webhook answer cannot be used: {e}"
            return ApprovalDecision(approved=False, **fields)

    # ── Internal HTTP helper ───────────────────────────────────────────

    async def _http_request(
        self,
        method: str,
        url: str,
        payload: Optional[Dict[str, Any]] = None,
        session: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Make an HTTP request. Override in tests for mocking."""
        import aiohttp

        headers = {"Content-Type": "application/json"}
        headers.update(self._headers)

        async def _do(s):
            if method.upper() == "GET":
                async with s.get(
                    url, headers=headers,
                    timeout=aiohttp.ClientTimeout(total=15),
                ) as resp:
                    if resp.content_type == "application/json":
                        return await resp.json()
                    text = await resp.text()
                    return {"status": resp.status, "body": text}
            else:
                async with s.post(
                    url, headers=headers, json=payload or {},
                    timeout=aiohttp.ClientTimeout(total=15),
                ) as resp:
                    if resp.content_type == "application/json":
                        return await resp.json()
                    text = await resp.text()
                    return {"status": resp.status, "body": text}

        if session is not None:
            return await _do(session)
        else:
            async with aiohttp.ClientSession() as _session:
                return await _do(_session)

    # ── ApprovalProtocol implementation ─────────────────────────────────

    async def request_approval(self, request) -> Any:
        """POST approval request to webhook and poll for decision."""
        from praisonaiagents.approval.protocols import ApprovalDecision
        import aiohttp

        await self._persist_pending(request, self._timeout)

        request_id = str(uuid.uuid4())

        payload = {
            "request_id": request_id,
            "tool_name": request.tool_name,
            "arguments": request.arguments,
            "risk_level": request.risk_level,
            "agent_name": request.agent_name,
            "session_id": request.session_id,
            "context": request.context,
        }

        async with aiohttp.ClientSession() as session:
            try:
                # 1. POST the approval request
                post_data = await self._http_request(
                    "POST", self._webhook_url, payload, session=session,
                )

                # Check for immediate decision
                if isinstance(post_data, dict):
                    if "approved" in post_data and self._approver_authorized(
                        post_data.get("approver")
                    ):
                        decision = self._decision(
                            post_data, explicit_approval(post_data["approved"]),
                            "Webhook immediate response", request_id,
                        )
                        await self._resolve_pending(request, decision)
                        return decision
                    if "approved" in post_data:
                        logger.warning(
                            "Dropping webhook immediate decision from unauthorised "
                            "approver %r", post_data.get("approver"),
                        )

                # 2. Poll for decision
                status_url = self._status_url or f"{self._webhook_url}/{request_id}"
                if "{request_id}" in status_url:
                    status_url = status_url.replace("{request_id}", request_id)

                decision = await self._poll_for_decision(
                    status_url, request_id, session=session,
                )
                await self._resolve_pending(request, decision)
                return decision

            except Exception as e:
                logger.error(f"WebhookApproval error: {e}")
                decision = ApprovalDecision(
                    approved=False,
                    reason=f"Webhook approval error: {e}",
                )
                await self._resolve_pending(request, decision)
                return decision

    def request_approval_sync(self, request) -> Any:
        """Synchronous wrapper — delegates to the shared async bridge."""
        from .._async_bridge import run_sync
        # run_sync raises RuntimeError if called from a running loop, so callers
        # in async contexts get a clear error instead of a silent thread cold-start.
        return run_sync(
            self.request_approval(request),
            timeout=self._timeout + 10,
        )

    # ── Polling ─────────────────────────────────────────────────────────

    async def _poll_for_decision(
        self,
        status_url: str,
        request_id: str,
        session: Optional[Any] = None,
    ) -> Any:
        """Poll the status endpoint for a decision."""
        from praisonaiagents.approval.protocols import ApprovalDecision

        deadline = time.monotonic() + self._timeout

        while time.monotonic() < deadline:
            await asyncio.sleep(self._poll_interval)

            try:
                data = await self._http_request("GET", status_url, session=session)

                if not isinstance(data, dict):
                    continue

                # Check if decision is available
                # (status may be int from HTTP status when response isn't JSON)
                status = data.get("status", "")
                status = str(status).lower() if status is not None else ""
                if status == "pending":
                    continue

                has_decision = (
                    "approved" in data
                    or status in ("approved", "approve", "yes", "denied", "deny", "rejected", "no")
                )
                if has_decision and not self._approver_authorized(data.get("approver")):
                    logger.warning(
                        "Dropping webhook decision from unauthorised approver %r "
                        "for %s", data.get("approver"), request_id,
                    )
                    continue

                if "approved" in data:
                    return self._decision(
                        data, explicit_approval(data["approved"]),
                        f"Webhook decision for {request_id}", request_id,
                    )

                if status in ("approved", "approve", "yes"):
                    return self._decision(data, True, "Approved via webhook", request_id)
                if status in ("denied", "deny", "rejected", "no"):
                    return self._decision(data, False, "Denied via webhook", request_id)

            except Exception as e:
                logger.warning(f"Webhook poll exception: {e}")

        return ApprovalDecision(
            approved=False,
            reason=f"Timed out waiting for webhook approval ({int(self._timeout)}s)",
            metadata={"platform": "webhook", "request_id": request_id, "timeout": True},
        )
