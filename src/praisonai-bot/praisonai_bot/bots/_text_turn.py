"""One admitted text message, from the inbound hook to the reply.

Shared by the Local, Signal and WhatsApp Web channels. Each adapter decides
whether the sender is answered at all *before* it calls :func:`run_text_turn`.
"""

from __future__ import annotations

import logging
from typing import Any, Awaitable, Callable, Optional

from praisonaiagents.bots import BotMessage

from ._failure import failure_reply_text

logger = logging.getLogger(__name__)


async def run_text_turn(
    bot: Any,
    message: BotMessage,
    *,
    session: Any,
    user_id: str,
    chat_id: str,
    user_name: str,
    send: Callable[[str], Awaitable[Any]],
    label: str,
    command_denial: Callable[[str], Optional[str]],
    after_send: Optional[Callable[[str], Awaitable[Any]]] = None,
) -> None:
    """Take one admitted text message through hooks, handlers, commands and the agent.

    ``command_denial(name)`` is the refusal to send instead of running the
    command ``name``, or ``None`` when the sender may run it. ``send`` writes to
    the chat the message came from. ``after_send`` gets each delivered agent
    reply (Signal speaks it). ``label`` names the channel in the logs.
    """
    content = message.content
    decision = await bot.afire_message_received(message)
    if decision.get("drop"):
        logger.debug("%s message dropped by MESSAGE_RECEIVED hook", label)
        return
    content = decision.get("content", content)

    for handler in bot._message_handlers:
        try:
            await handler(message)
        except Exception as e:  # noqa: BLE001
            logger.error("%s message handler error: %s", label, e)

    text = content.strip()
    if text.startswith("/"):
        cmd_name = text.split()[0][1:].lower()
        cmd_handler = bot._command_handlers.get(cmd_name)
        if cmd_handler:
            try:
                response = command_denial(cmd_name) or await cmd_handler(message)
                if response:
                    await send(response)
            except Exception as e:  # noqa: BLE001
                logger.error("%s command '%s' error: %s", label, cmd_name, e)
                await send(f"Error: {e}")
            return

    if bot._agent and content:
        try:
            response = await session.chat(
                bot._agent, user_id, bot._with_quote(message, content),
                chat_id=chat_id,
                chat_type=message.channel.channel_type,
                user_name=user_name,
                message_id=message.message_id,
                account=getattr(bot.config, "account", "default"),
            )
            if response:
                send_result = await bot.afire_message_sending(chat_id, str(response))
                if not send_result["cancel"]:
                    await send(send_result["content"])
                    if after_send:
                        await after_send(send_result["content"])
                    await bot.afire_message_sent(chat_id, send_result["content"])
        except Exception as e:  # noqa: BLE001
            logger.error("%s agent chat error: %s", label, e)
            await send(failure_reply_text(e))
