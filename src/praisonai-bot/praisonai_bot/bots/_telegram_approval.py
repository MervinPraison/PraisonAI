"""
Telegram Approval Backend for PraisonAI Agents.

Implements the ApprovalProtocol by sending messages with inline keyboard
buttons to Telegram and polling ``getUpdates`` for callback_query responses.

Uses raw aiohttp HTTP calls to the Telegram Bot API and runs its **own**
``getUpdates`` loop, so only use it when no TelegramBot/gateway channel is
polling the same token (Telegram allows one poller per token). With a running
adapter, use ``PresentationApprovalBackend`` via ``register_approval_backend``.

Usage::

    from praisonaiagents import Agent
    from praisonai_bot.bots import TelegramApproval

    agent = Agent(
        name="assistant",
        tools=[execute_command],
        approval=TelegramApproval(chat_id="123456789"),  # token from TELEGRAM_BOT_TOKEN env
    )
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from typing import Any, Dict, Iterable, Optional

from ._approval_base import (
    DEFAULT_APPROVAL_TIMEOUT,
    DurableApprovalMixin,
    classify_keyword,
    finalize_chat_approval_decision,
    classify_with_llm,
    is_authorized_actor,
    normalize_approvers,
    sync_wrapper,
)

logger = logging.getLogger(__name__)


class TelegramApproval(DurableApprovalMixin):
    """Approval backend that sends Telegram messages with inline buttons.

    Posts a formatted message with Approve/Deny inline keyboard buttons,
    then polls ``getUpdates`` for ``callback_query`` matching the message.

    Satisfies :class:`praisonaiagents.approval.protocols.ApprovalProtocol`.

    Args:
        token: Telegram bot token. Falls back to ``TELEGRAM_BOT_TOKEN`` env var.
        chat_id: Telegram chat ID (user or group) to send approval requests to.
        timeout: Max seconds to wait for a response (default 300 = 5 min).
        poll_interval: Seconds between polls (default 2.0).
        allowed_approvers: Optional set of Telegram user IDs permitted to
            approve/deny. When provided, a button tap or keyword reply from any
            other user is ignored, so an unauthorised member of a shared group
            cannot resolve a gated tool. When ``None`` (default) any user may
            respond (legacy behaviour, backward compatible). Falls back to a
            comma-separated ``TELEGRAM_APPROVERS`` env var when not passed.

    Example::

        from praisonai_bot.bots import TelegramApproval
        agent = Agent(
            name="bot",
            approval=TelegramApproval(chat_id="123456789", allowed_approvers=["999"]),
        )
    """

    def __init__(
        self,
        token: Optional[str] = None,
        chat_id: Optional[str] = None,
        timeout: float = DEFAULT_APPROVAL_TIMEOUT,
        poll_interval: float = 2.0,
        allowed_approvers: Optional[Iterable[str]] = None,
        store: Optional[Any] = None,
    ):
        self._token = token or os.environ.get("TELEGRAM_BOT_TOKEN", "")
        if not self._token:
            raise ValueError(
                "Telegram bot token is required. Pass token= or set TELEGRAM_BOT_TOKEN env var."
            )
        self._chat_id = chat_id or os.environ.get("TELEGRAM_CHAT_ID", "")
        self._timeout = timeout
        self._poll_interval = poll_interval
        if allowed_approvers is None:
            _env = os.environ.get("TELEGRAM_APPROVERS", "").strip()
            if _env:
                allowed_approvers = [a.strip() for a in _env.split(",") if a.strip()]
        self._allowed_approvers = normalize_approvers(allowed_approvers)
        # Optional: set PRAISONAI_TELEGRAM_SSL_VERIFY=false to skip SSL verify
        # (e.g. corporate proxy / CA issues)
        _v = os.environ.get("PRAISONAI_TELEGRAM_SSL_VERIFY", "true").lower()
        self._ssl_verify = _v not in ("false", "0", "no")
        self._init_store(store)

    def __repr__(self) -> str:
        masked = f"...{self._token[-4:]}" if len(self._token) > 4 else "***"
        return f"TelegramApproval(chat_id={self._chat_id!r}, token={masked!r})"

    # ── Internal Telegram API helper ───────────────────────────────────

    async def _telegram_api(
        self,
        method: str,
        payload: Dict[str, Any],
        session: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Call a Telegram Bot API method. Override in tests for mocking."""
        import aiohttp

        url = f"https://api.telegram.org/bot{self._token}/{method}"
        if session is not None:
            async with session.post(
                url, json=payload,
                timeout=aiohttp.ClientTimeout(total=15),
            ) as resp:
                return await resp.json()
        else:
            async with aiohttp.ClientSession(
                connector=aiohttp.TCPConnector(ssl=self._ssl_verify),
            ) as _session:
                async with _session.post(
                    url, json=payload,
                    timeout=aiohttp.ClientTimeout(total=15),
                ) as resp:
                    return await resp.json()

    # ── ApprovalProtocol implementation ─────────────────────────────────

    async def request_approval(self, request) -> Any:
        """Send a Telegram message with inline buttons and poll for response."""
        from praisonaiagents.approval.protocols import ApprovalDecision
        import aiohttp

        await self._persist_pending(request, self._timeout)

        try:
            from praisonaiagents.approval.utils import annotate_approval_display_context

            self._approval_preview = annotate_approval_display_context(request)
        except ImportError:
            self._approval_preview = None

        chat_id = self._chat_id
        if not chat_id:
            decision = ApprovalDecision(
                approved=False,
                reason="No Telegram chat_id configured",
            )
            await self._resolve_pending(request, decision)
            return decision

        async with aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(ssl=self._ssl_verify),
        ) as session:
            # 1. Send approval message with inline keyboard
            text = self._build_message_text(request)
            keyboard = self._build_inline_keyboard(request)

            try:
                post_data = await self._telegram_api("sendMessage", {
                    "chat_id": chat_id,
                    "text": text,
                    "parse_mode": "Markdown",
                    "reply_markup": keyboard,
                }, session=session)

                if not post_data.get("ok"):
                    decision = ApprovalDecision(
                        approved=False,
                        reason=f"Failed to send Telegram message: {post_data.get('description', 'unknown')}",
                    )
                    await self._resolve_pending(request, decision)
                    return decision

                message_id = post_data["result"]["message_id"]

                # 2. Poll for callback_query response
                decision = await self._poll_for_callback(
                    chat_id, message_id, request=request, session=session,
                )

                # 3. Update original message with result
                await self._update_message(
                    chat_id, message_id, request, decision, session=session,
                )

                await self._resolve_pending(request, decision)
                return decision

            except Exception as e:
                logger.error(f"TelegramApproval error: {e}")
                decision = ApprovalDecision(
                    approved=False,
                    reason=f"Telegram approval error: {e}",
                )
                await self._resolve_pending(request, decision)
                return decision

    def request_approval_sync(self, request) -> Any:
        """Synchronous wrapper — runs async method in a new event loop."""
        return sync_wrapper(self.request_approval(request), self._timeout)

    # ── Message Builder ────────────────────────────────────────────────

    def _build_message_text(self, request) -> str:
        """Build formatted message text for Telegram."""
        risk_emoji = {
            "critical": "🔴",
            "high": "🟠",
            "medium": "🟡",
            "low": "🟢",
        }
        emoji = risk_emoji.get(request.risk_level, "⚪")

        try:
            from praisonaiagents.approval.utils import build_approval_argument_preview

            preview = build_approval_argument_preview(request.arguments)
        except ImportError:
            preview = None

        if preview is not None:
            args_text = "\n".join(preview.lines)
            truncated_note = ""
            if preview.truncated:
                truncated_note = (
                    f"\n\n⚠️ _Arguments shortened — Approve disabled. "
                    f"Digest `{preview.args_digest}`_"
                )
        else:
            args_text = "  _(none)_"
            truncated_note = ""

        agent_line = f"\n*Agent:* {request.agent_name}" if request.agent_name else ""

        return (
            f"🔒 *Tool Approval Required*\n\n"
            f"*Tool:* `{request.tool_name}`\n"
            f"*Risk:* {emoji} {request.risk_level.upper()}{agent_line}\n"
            f"*Arguments:*\n{args_text}{truncated_note}\n\n"
            f"_Timeout: {int(self._timeout)}s_"
        )

    def _build_inline_keyboard(self, request) -> Dict[str, Any]:
        """Build Telegram InlineKeyboardMarkup JSON."""
        truncated = bool((getattr(request, "context", None) or {}).get("approval_display_truncated"))
        if truncated:
            return {
                "inline_keyboard": [
                    [{"text": "❌ Deny (args not fully shown)", "callback_data": "deny"}],
                ]
            }
        return {
            "inline_keyboard": [
                [
                    {"text": "✅ Approve", "callback_data": "approve"},
                    {"text": "❌ Deny", "callback_data": "deny"},
                ]
            ]
        }

    # ── Polling ─────────────────────────────────────────────────────────

    async def _poll_for_callback(
        self,
        chat_id: str,
        message_id: int,
        request: Optional[Any] = None,
        session: Optional[Any] = None,
    ) -> Any:
        """Poll getUpdates for callback_query matching our message."""
        from praisonaiagents.approval.protocols import ApprovalDecision

        deadline = time.monotonic() + self._timeout
        offset = 0

        while time.monotonic() < deadline:
            await asyncio.sleep(self._poll_interval)

            try:
                data = await self._telegram_api("getUpdates", {
                    "offset": offset,
                    "timeout": 1,
                    "allowed_updates": ["callback_query", "message"],
                }, session=session)

                if not data.get("ok"):
                    logger.warning(f"Telegram poll error: {data.get('description')}")
                    continue

                for update in data.get("result", []):
                    update_id = update.get("update_id", 0)
                    if update_id >= offset:
                        offset = update_id + 1

                    # Check callback_query (button press)
                    cb = update.get("callback_query")
                    if cb:
                        cb_msg = cb.get("message", {})
                        # Bind the tap to both message *and* chat so a button
                        # with the same message_id in a different chat cannot
                        # resolve this approval. When the callback carries no
                        # chat id (older payloads), fall back to message-only
                        # matching for backward compatibility.
                        cb_chat_id = str(cb_msg.get("chat", {}).get("id", ""))
                        if cb_msg.get("message_id") == message_id and (
                            not cb_chat_id or cb_chat_id == str(chat_id)
                        ):
                            cb_data = cb.get("data", "")
                            user = cb.get("from", {})
                            user_id = str(user.get("id", "unknown"))
                            username = user.get("username", user_id)

                            # Authorization boundary: an unauthorised presser
                            # must not resolve a gated tool. Answer the callback
                            # with an alert and ignore the tap (keep polling).
                            if not is_authorized_actor(user_id, self._allowed_approvers):
                                logger.warning(
                                    "Ignoring Telegram approval tap from "
                                    "unauthorized user %s", user_id,
                                )
                                await self._telegram_api("answerCallbackQuery", {
                                    "callback_query_id": cb.get("id"),
                                    "text": "You are not authorized to approve this action.",
                                    "show_alert": True,
                                }, session=session)
                                continue

                            # Answer the callback to remove loading state
                            await self._telegram_api("answerCallbackQuery", {
                                "callback_query_id": cb.get("id"),
                            }, session=session)

                            if cb_data == "approve":
                                return finalize_chat_approval_decision(
                                    request,
                                    ApprovalDecision(
                                        approved=True,
                                        reason=f"Approved via Telegram by @{username}",
                                        approver=user_id,
                                        metadata={"platform": "telegram", "message_id": message_id},
                                    ),
                                )
                            else:
                                return ApprovalDecision(
                                    approved=False,
                                    reason=f"Denied via Telegram by @{username}",
                                    approver=user_id,
                                    metadata={"platform": "telegram", "message_id": message_id},
                                )

                    # Check text reply as fallback
                    msg = update.get("message")
                    if msg:
                        reply_to = msg.get("reply_to_message", {})
                        msg_chat_id = str(msg.get("chat", {}).get("id", ""))
                        if (
                            msg_chat_id == str(chat_id)
                            and reply_to.get("message_id") == message_id
                        ):
                            text = msg.get("text", "").strip()
                            user = msg.get("from", {})
                            user_id = str(user.get("id", "unknown"))

                            # Authorization boundary for keyword/free-text
                            # replies: ignore replies from unauthorised users.
                            if not is_authorized_actor(user_id, self._allowed_approvers):
                                logger.warning(
                                    "Ignoring Telegram approval reply from "
                                    "unauthorized user %s", user_id,
                                )
                                continue

                            kw = classify_keyword(text)

                            if kw == "approve":
                                return finalize_chat_approval_decision(
                                    request,
                                    ApprovalDecision(
                                        approved=True,
                                        reason=f"Approved via Telegram by user {user_id}",
                                        approver=user_id,
                                        metadata={"platform": "telegram", "message_id": message_id},
                                    ),
                                )
                            if kw == "deny":
                                return ApprovalDecision(
                                    approved=False,
                                    reason=f"Denied via Telegram by user {user_id}",
                                    approver=user_id,
                                    metadata={"platform": "telegram", "message_id": message_id},
                                )

                            # Not a simple keyword — use LLM to classify
                            if kw is None and text and request is not None:
                                try:
                                    llm_result = await classify_with_llm(
                                        text=text,
                                        tool_name=request.tool_name,
                                        arguments=request.arguments,
                                        risk_level=request.risk_level,
                                    )
                                    return finalize_chat_approval_decision(
                                        request,
                                        ApprovalDecision(
                                            approved=llm_result["approved"],
                                            reason=llm_result["reason"],
                                            approver=user_id,
                                            modified_args=llm_result.get("modified_args", {}),
                                            metadata={
                                                "platform": "telegram",
                                                "message_id": message_id,
                                                "llm_classified": True,
                                                "original_text": text,
                                            },
                                        ),
                                    )
                                except Exception as llm_err:
                                    logger.warning(f"LLM classification failed: {llm_err}")

            except Exception as e:
                logger.warning(f"Telegram poll exception: {e}")

        return ApprovalDecision(
            approved=False,
            reason=f"Timed out waiting for Telegram approval ({int(self._timeout)}s)",
            metadata={"platform": "telegram", "timeout": True},
        )

    # ── Message Update ──────────────────────────────────────────────────

    async def _update_message(
        self,
        chat_id: str,
        message_id: int,
        request,
        decision,
        session: Optional[Any] = None,
    ) -> None:
        """Update the original approval message with the decision."""
        if decision.approved:
            status_emoji = "✅"
            status_text = "Approved"
        elif (decision.metadata or {}).get("timeout"):
            # Unanswered: make it explicit nothing ran, not a human denial.
            status_emoji = "⌛"
            status_text = "Timed out — not run"
        else:
            status_emoji = "❌"
            status_text = "Denied"

        approver = decision.approver or "system"
        reason = decision.reason or ""

        new_text = (
            f"{status_emoji} *Tool {status_text}*\n\n"
            f"*Tool:* `{request.tool_name}`\n"
            f"*Decision:* {status_text}"
            + (f" by user {approver}" if decision.approver else "")
            + (f"\n*Reason:* {reason}" if reason else "")
        )

        try:
            data = await self._telegram_api("editMessageText", {
                "chat_id": chat_id,
                "message_id": message_id,
                "text": new_text,
                "parse_mode": "Markdown",
            }, session=session)
            if not data.get("ok"):
                logger.warning(f"Failed to update Telegram message: {data.get('description')}")
        except Exception as e:
            logger.warning(f"Failed to update Telegram message: {e}")
