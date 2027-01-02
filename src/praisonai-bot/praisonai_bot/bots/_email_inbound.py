"""What the Email and the AgentMail channel do with one received mail."""

from __future__ import annotations

import asyncio
import logging
from typing import Optional

from praisonaiagents.bots import BotMessage

from ._unknown_user import is_sender_allowed


class EmailInboundMixin:
    """Takes one received mail through hook, sender check, command, handlers and agent.

    Expects the host class to set ``config``, ``_agent``, ``_session``,
    ``_command_handlers`` and ``_message_handlers``, to have ``send_message``,
    and to use the chat adapter mixins.
    """

    # Each adapter sets its module's logger, so log lines keep the channel's name.
    _inbound_logger = logging.getLogger(__name__)

    def _inbound_reply_to(self, message: BotMessage) -> Optional[str]:
        """The Message-ID that a reply to *message* answers."""
        return message.message_id

    def _inbound_body(self, message: BotMessage) -> str:
        """The text of *message* for the agent."""
        return message.content

    async def _handle_message(self, message: BotMessage) -> None:
        """Handle an incoming email message."""
        # The order is fixed: hook, sender check, command access, and only then
        # a handler or the agent.
        # Fire message hooks (inbound gate: may drop or redact)
        if (await self.afire_message_received(message)).get("drop"):
            self._inbound_logger.debug("Message dropped by MESSAGE_RECEIVED hook")
            return

        # The same sender allow-list as every other channel: allowed_users, an
        # existing pairing, or unknown_user_policy="allow". Email has no
        # pairing prompt, so an unknown sender is dropped (and logged).
        sender = message.sender.user_id if message.sender else ""
        if not is_sender_allowed(self, sender, sender):
            self._inbound_logger.warning("Dropped email from %s: sender not allowed", sender)
            return

        # Check command prefix in subject
        subject = message.metadata.get("subject") or ""
        if subject.startswith(self.config.command_prefix):
            command = "".join(subject[len(self.config.command_prefix):].split()[:1]).lower()
            if command and command in self._command_handlers:
                try:
                    if denial := self.command_denial(sender, command):
                        await self.send_message(
                            channel_id=sender,
                            content={"subject": f"Re: {subject}", "body": denial},
                            reply_to=self._inbound_reply_to(message),
                            thread_id=message.thread_id,
                        )
                        return
                    await self._command_handlers[command](message)
                except Exception as e:
                    self._inbound_logger.error(f"Command handler error: {e}")
                return

        # Call registered message handlers
        for handler in self._message_handlers:
            try:
                result = handler(message)
                if asyncio.iscoroutine(result):
                    await result
            except Exception as e:
                self._inbound_logger.error(f"Message handler error: {e}")

        # Process with agent if available
        if self._agent:
            sender_id = message.sender.user_id if message.sender else "unknown"
            try:
                response = await self._session.chat(
                    self._agent,
                    sender_id,
                    self._inbound_body(message),
                    chat_id=sender_id,
                    chat_type="dm",
                    user_name=(message.sender.display_name or "") if message.sender else "",
                    message_id=message.message_id,
                    account=getattr(self.config, "account", "default"),
                )

                if response and not self._is_narrated_silence(response):
                    # Reply to sender
                    await self.send_message(
                        channel_id=sender_id,
                        content={
                            "subject": f"Re: {subject}" if subject else "Re: Your message",
                            "body": response,
                        },
                        reply_to=self._inbound_reply_to(message),
                        thread_id=message.thread_id,
                    )
            except Exception as e:
                self._inbound_logger.error(f"Agent processing error: {e}")
