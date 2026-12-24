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

from ._channel_access import (
    access_setting,
    bare_id,
    chat_key,
    is_direct_chat,
    is_listed,
    is_sender_blocked,
    split_ids,
    user_key,
)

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


def _is_restricted(config: Any) -> bool:
    """Whether the operator chose who may write: a user list or a written ``deny``.

    ``pair`` counts too: the channels that ask here have no pairing prompt, so
    they admit the owner and users who are already paired.
    """
    return bool(
        config.allowed_users or access_setting(config, "deny_unknown_users")
        or getattr(config, "unknown_user_policy", None) == "pair")


def _is_paired(adapter: Any, user_id: str) -> bool:
    store = getattr(getattr(adapter, "_bot_context", None), "pairing_store", None)
    store = store or getattr(adapter, "_pairing_store", None) or PairingStore()
    return store.is_paired(user_id, getattr(adapter, "platform", ""))


def is_chat_allowed(adapter: Any, user_id: Any, channel_id: Any) -> bool:
    """Whether ``allowed_channels`` admits the chat. The owner may write in any chat.

    On WhatsApp and Signal a direct chat has the user's own id, so there a user
    list decides: listed and paired users need no second entry for their chat.
    """
    config, platform = adapter.config, getattr(adapter, "platform", "")
    if config.is_channel_allowed(str(channel_id or "")):
        return True
    if is_listed(user_id, [getattr(config, "owner_user_id", None)], platform):
        return True
    if platform not in ("whatsapp", "signal"):
        return False
    chat = chat_key(channel_id, platform)
    if chat and any(chat == chat_key(c, platform) for c in config.allowed_channels):
        return True
    return (
        _is_restricted(config)
        and is_direct_chat(user_id, channel_id, platform)
        and (is_listed(user_id, config.allowed_users or [], platform) or _is_paired(adapter, str(user_id)))
    )


def is_sender_allowed(
    adapter: Any, user_id: Any, channel_id: Any = "", username: Any = None
) -> bool:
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
    if not uid or is_sender_blocked(config, uid, platform, username):
        return False
    owner = getattr(config, "owner_user_id", None)
    if owner and is_listed(uid, [owner], platform):
        return True
    if not is_chat_allowed(adapter, uid, channel_id):
        return False
    if config.is_explicitly_allowed(uid):
        return True
    if is_listed(uid, split_ids(getattr(config, "allowed_users", None)), platform):
        return True
    if getattr(config, "unknown_user_policy", "deny") == "allow":
        return True
    if platform == "signal" and any(user_key(i, platform) for i in config.allowed_users or []):
        return False  # a Signal user list is complete: pairing adds nobody
    return _is_paired(adapter, uid)


def is_open_channel_sender_allowed(adapter: Any, user_id: Any, channel_id: Any = "") -> bool:
    """``is_sender_allowed`` for a channel that is open until the operator restricts it.

    ``allowed_users`` or a written ``unknown_user_policy`` of ``deny`` or ``pair``
    restricts who may write, ``allowed_channels`` restricts where.
    """
    if _is_restricted(adapter.config):
        return is_sender_allowed(adapter, user_id, channel_id)
    if is_sender_blocked(adapter.config, user_id, getattr(adapter, "platform", "")):
        return False
    return is_chat_allowed(adapter, user_id, channel_id)


def is_signal_sender_allowed(adapter: Any, user_ids: Any, group_id: str = "") -> bool:
    """Whether Signal answers an account, named by its number, its UUID or both.

    The user list gates direct messages; in a group, membership does.
    """
    if any(is_sender_blocked(adapter.config, i, "signal") for i in user_ids):
        return False
    if group_id:
        return any(is_chat_allowed(adapter, i, group_id) for i in user_ids)
    return any(is_open_channel_sender_allowed(adapter, i, i) for i in user_ids)


def is_web_sender_allowed(adapter: Any, user_id: Any, channel_id: Any) -> bool:
    """Whether WhatsApp Web mode answers what *user_id* writes in a chat.

    Written access settings admit the same senders as in Cloud mode. Without
    any, only ``allowed_numbers``, ``allowed_groups`` and ``respond_to_all`` open
    the account to others.
    """
    config = adapter.config
    if is_sender_blocked(config, user_id, "whatsapp"):
        return False
    direct = is_direct_chat(user_id, channel_id, "whatsapp")
    if direct and is_listed(user_id, adapter._allowed_numbers, "whatsapp"):
        return True
    if not is_chat_allowed(adapter, user_id, channel_id):
        return False
    if adapter._respond_to_all:
        return True
    if not direct:  # a group
        if adapter._allowed_groups:
            return bool({channel_id, str(channel_id).split("@")[0]} & {*adapter._allowed_groups})
        return bool(config.allowed_channels) and is_open_channel_sender_allowed(
            adapter, user_id, channel_id)
    if config.allowed_channels or _is_restricted(config):
        return is_open_channel_sender_allowed(adapter, user_id, channel_id)
    opened = getattr(config, "owner_user_id", None) or config.unknown_user_policy == "allow"
    return bool(opened) and is_sender_allowed(adapter, user_id, channel_id)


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
        
        # ``allowed_users`` entries that are not a plain id (``telegram:1``).
        allowed = split_ids(getattr(bot_ctx.config, 'allowed_users', None))
        if is_listed(user_id, allowed, channel_type):
            return True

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
                    owner_user_id=bare_id(owner_user_id, channel_type),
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