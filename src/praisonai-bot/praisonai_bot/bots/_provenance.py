"""Mark proactive messages by confirmed platform delivery ID."""

from contextvars import ContextVar
from functools import wraps
import logging

logger = logging.getLogger(__name__)
_proactive_delivery = ContextVar("proactive_delivery", default=False)


def is_proactive_delivery() -> bool:
    return _proactive_delivery.get()


def delivery_sender(bot, source):
    """Send proactive content literally and record receipts when supported."""
    send = bot.send_message
    record = getattr(bot, "_record_delivery_source", None)

    @wraps(send)
    async def send_and_record(channel_id, text, **kwargs):
        token = _proactive_delivery.set(True)
        try:
            message = await send(channel_id, text, **kwargs)
        finally:
            _proactive_delivery.reset(token)
        if not source or not callable(record):
            return message
        message_id = getattr(message, "message_id", None)
        if message_id and getattr(message, "status", None) != "failed":
            try:
                await record(channel_id, message_id, source)
            except Exception:
                # The platform already accepted the message. Never retry a
                # completed send just because receipt storage was unavailable.
                logger.warning("Could not record delivery provenance", exc_info=True)
        return message

    return send_and_record
