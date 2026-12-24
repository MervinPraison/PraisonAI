"""
Unknown user handler for bot pairing approval system.

Handles incoming messages from unknown users and orchestrates the pairing
approval process with owner DM notifications.
"""

import logging
from typing import Any, Dict, Optional, Protocol

from praisonaiagents.bots import BotMessage
from praisonaiagents.bots.pairing_types import PairingReply, UnknownUserPolicy
from praisonai_bot.gateway.pairing import PairingStore

from ._channel_access import access_setting, is_listed, is_sender_blocked

logger = logging.getLogger(__name__)


class BotAdapter(Protocol):
    """Protocol for bot adapters that can send messages and approval DMs."""
    
    async def send_approval_dm(
        self, 
        owner_user_id: str, 
        user_name: str, 
        code: str, 
        channel: str,
        user_id: str
    ) -> Optional[str]:
        """Send approval DM to owner with inline buttons.
        
        Returns:
            Message ID if sent successfully, None if failed.
        """
        ...
    
    async def reply(self, chat_id: str, text: str) -> None:
        """Reply to a chat/DM with a text message."""
        ...


class BotContext:
    """Context object containing bot configuration and pairing store."""
    
    def __init__(
        self, 
        config: Any,  # BotConfig
        pairing_store: Optional[PairingStore] = None,
        adapter: Optional[BotAdapter] = None
    ):
        self.config = config
        self.pairing_store = pairing_store or PairingStore()
        self.adapter = adapter


def is_chat_allowed(adapter: Any, user_id: Any, channel_id: Any) -> bool:
    """Whether ``allowed_channels`` admits the chat. The owner may write in any chat."""
    config, platform = adapter.config, getattr(adapter, "platform", "")
    if config.is_channel_allowed(str(channel_id or "")):
        return True
    if platform in ("whatsapp", "signal") and is_listed(channel_id, config.allowed_channels, platform):
        return True
    return is_listed(user_id, [getattr(config, "owner_user_id", None)], platform)


def is_sender_allowed(adapter: Any, user_id: Any, channel_id: Any = "") -> bool:
    """Silent form of the inbound allow-list, for button taps and slash commands.

    Makes the decision the message pipeline makes (channel allow-list,
    ``allowed_users``, an existing pairing, ``unknown_user_policy="allow"``)
    without starting a pairing flow, so an interactive callback never reaches
    further than a message from the same user. The configured owner is always
    allowed: pairing-approval buttons are sent to the owner's DM. A user on the
    channel ``blocklist`` never is.
    """
    config = adapter.config
    uid = str(user_id or "")
    platform = getattr(adapter, "platform", "")
    if not uid or is_sender_blocked(config, uid, platform):
        return False
    owner = getattr(config, "owner_user_id", None)
    if owner and is_listed(uid, [owner], platform):
        return True
    if not is_chat_allowed(adapter, uid, channel_id):
        return False
    if config.is_explicitly_allowed(uid):
        return True
    if platform in ("whatsapp", "signal") and is_listed(uid, [*config.allowed_users, owner], platform):
        return True
    store = getattr(getattr(adapter, "_bot_context", None), "pairing_store", None)
    store = store or getattr(adapter, "_pairing_store", None) or PairingStore()
    if store.is_paired(uid, platform):
        return True
    return getattr(config, "unknown_user_policy", "deny") == "allow"


def is_open_channel_sender_allowed(adapter: Any, user_id: Any, channel_id: Any = "") -> bool:
    """``is_sender_allowed`` for a channel that is open until the operator restricts it.

    ``allowed_users`` or a written ``unknown_user_policy: deny`` restricts who may
    write, ``allowed_channels`` restricts where.
    """
    if adapter.config.allowed_users or access_setting(adapter.config, "deny_unknown_users"):
        return is_sender_allowed(adapter, user_id, channel_id)
    if is_sender_blocked(adapter.config, user_id, getattr(adapter, "platform", "")):
        return False
    return is_chat_allowed(adapter, user_id, channel_id)


class UnknownUserHandler:
    """Handles unknown user messages and orchestrates pairing approval."""
    
    @classmethod
    async def handle(cls, message: BotMessage, bot_ctx: BotContext) -> bool:
        """Handle message from unknown user.
        
        Args:
            message: The incoming bot message
            bot_ctx: Bot context with config and adapters
            
        Returns:
            True if message was handled (user was processed), False if it should be dropped
        """
        if not message.sender:
            return False
            
        user_id = message.sender.user_id
        user_name = message.sender.display_name or message.sender.username or user_id
        channel = message.channel.channel_id if message.channel else "dm"
        
        # Determine channel type from message or context
        # This would be set by the specific bot implementation
        channel_type = getattr(message, '_channel_type', 'unknown')
        
        # Check if user is already paired
        if bot_ctx.pairing_store.is_paired(user_id, channel_type):
            return True  # User is approved, let message through
        
        unknown_policy = getattr(bot_ctx.config, 'unknown_user_policy', 'deny')
        
        if unknown_policy == "allow":
            # Auto-approve without creating a persistent pair
            # Users with "allow" policy don't need to be paired permanently
            return True
            
        elif unknown_policy == "deny":
            # Drop the message, but no longer silently: a dropped DM must leave
            # a trace so an operator can tell a misconfigured allowlist from a
            # broken bot (Issue #5092).
            logger.warning(
                "Dropped message from unknown user_id=%s platform=%s "
                "conversation=%s: unknown_user_policy=deny and user is not in "
                "allowed_users. Set unknown_user_policy=allow (or add the user "
                "to allowed_users) to let this user through.",
                user_id,
                channel_type,
                channel,
            )
            return False
            
        elif unknown_policy == "pair":
            return await cls._handle_pairing_request(
                message, bot_ctx, user_id, user_name, channel, channel_type
            )
            
        return False
    
    @classmethod
    async def _handle_pairing_request(
        cls, 
        message: BotMessage, 
        bot_ctx: BotContext, 
        user_id: str,
        user_name: str, 
        channel: str,
        channel_type: str
    ) -> bool:
        """Handle the pairing request workflow."""
        # Generate pairing code
        try:
            code = bot_ctx.pairing_store.generate_code(channel_type=channel_type, channel_id=user_id)
        except RuntimeError as e:
            logger.error(f"Failed to generate pairing code: {e}")
            if bot_ctx.adapter:
                await bot_ctx.adapter.reply(
                    channel, 
                    "Sorry, the system is busy. Please try again later."
                )
            return False
        
        # Check if owner is configured for inline approval
        owner_user_id = getattr(bot_ctx.config, 'owner_user_id', None)
        
        if owner_user_id and bot_ctx.adapter:
            # Send approval DM to owner with inline buttons
            try:
                message_id = await bot_ctx.adapter.send_approval_dm(
                    owner_user_id=owner_user_id,
                    user_name=user_name,
                    code=code,
                    channel=channel_type,
                    user_id=user_id
                )
                
                if message_id:
                    # Notify user that request was sent
                    await bot_ctx.adapter.reply(
                        channel, 
                        "Your request has been sent to the owner for approval."
                    )
                else:
                    # Fallback to CLI instruction
                    await cls._send_cli_fallback(bot_ctx, channel, code, channel_type)
                    
            except Exception as e:
                logger.error(f"Failed to send approval DM: {e}")
                await cls._send_cli_fallback(bot_ctx, channel, code, channel_type)
        else:
            # No owner configured, fallback to CLI
            await cls._send_cli_fallback(bot_ctx, channel, code, channel_type)
        
        return False  # Don't process the message until approved
    
    @classmethod
    async def _send_cli_fallback(
        cls, 
        bot_ctx: BotContext, 
        channel: str, 
        code: str, 
        channel_type: str
    ) -> None:
        """Send CLI fallback instructions."""
        if bot_ctx.adapter:
            await bot_ctx.adapter.reply(
                channel,
                f"Your pairing code: {code}. "
                f"Ask the owner to run: praisonai pairing approve {channel_type} {code}"
            )