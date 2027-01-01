"""Mark proactive messages by confirmed platform delivery ID."""

from functools import wraps
import logging

logger = logging.getLogger(__name__)


def delivery_sender(bot, source):
    """Return the adapter send method, recording receipts when supported."""
    send = bot.send_message
    record = getattr(bot, "_record_delivery_source", None)
    if not source or not callable(record):
        return send

    async def _record_receipt(channel_id, message):
        message_id = getattr(message, "message_id", None) or getattr(message, "id", None)
        if message_id and getattr(message, "status", None) != "failed":
            try:
                await record(channel_id, str(message_id), source)
            except Exception:
                # The platform already accepted the message. Never retry a
                # completed send just because receipt storage was unavailable.
                logger.warning("Could not record delivery provenance", exc_info=True)

    @wraps(send)
    async def send_and_record(channel_id, text, **kwargs):
        message = await send(channel_id, text, **kwargs)
        await _record_receipt(channel_id, message)
        return message

    send_and_record._record_receipt = _record_receipt  # type: ignore[attr-defined]
    return send_and_record
