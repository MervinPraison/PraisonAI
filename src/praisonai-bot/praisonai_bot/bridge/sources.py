"""Bridge interception happens inside the existing platform adapter."""

from __future__ import annotations

import logging
import re

from . import SessionBridge

logger = logging.getLogger(__name__)


def from_config(source, value):
    if isinstance(value, dict):
        value = SessionBridge(source=source, **value)
    if not isinstance(value, SessionBridge) or value.source != source:
        raise ValueError("session_bridge must match its channel platform")
    return value


async def intercept(bot, message, *, workspace, attachment=False):
    """Consume the entire bound channel, including filtered messages, before agent dispatch."""
    bridge = bot._session_bridge
    if not message.channel or bridge.channel != message.channel.channel_id:
        return False
    user = message.sender.user_id if message.sender else ""
    if (
        workspace == bridge.workspace
        and user in bridge.authors
        and bot.config.is_channel_allowed(bridge.channel)
        and (
            bot.config.is_explicitly_allowed(user)
            or bot.config.unknown_user_policy == "allow"
        )
    ):
        decision = bot.fire_message_received(message)
        if not decision.get("drop"):
            message.content = decision.get("content", message.content)
            await bridge.receive(message, workspace=workspace, attachment=attachment)
    return True


def slack_middleware(bot, bridge):
    """Bolt authenticates first. Only acknowledge matching envelopes after local commit."""
    from slack_bolt.response import BoltResponse

    async def route(body, next):
        event = body.get("event") or {}
        if (
            body.get("type") != "event_callback"
            or event.get("channel") != bridge.channel
            or event.get("type") not in ("message", "app_mention")
        ):
            return await next()
        # app_mention is a second copy, never a way around the exclusive channel.
        if (
            event.get("type") == "message"
            and event.get("subtype") in (None, "", "file_share")
            and not any(
                event.get(k) for k in ("bot_id", "bot_profile", "app_id", "hidden")
            )
            and isinstance(event.get("ts"), str)
            and re.fullmatch(r"[0-9]{10,12}\.[0-9]{6}", event["ts"])
        ):
            try:
                message = bot._convert_event_to_message(event)
                message._channel_type = "slack"
                await intercept(
                    bot,
                    message,
                    workspace=body.get("team_id"),
                    attachment=bool(
                        event.get("files") or event.get("subtype") == "file_share"
                    ),
                )
            except Exception as exc:  # noqa: BLE001 - fail closed without logging event data
                logger.warning("Session bridge intake failed (%s)", type(exc).__name__)
                return BoltResponse(status=503, body="")
        return BoltResponse(status=200, body="")

    return route
