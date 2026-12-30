"""The secret filter that every outgoing bot text passes through."""

import logging
from typing import Any

logger = logging.getLogger(__name__)

HELD_BACK = "This reply could not be checked for secrets and was not sent."


def redact_outbound_text(text: Any, adapter: Any = None) -> Any:
    """Mask registered secrets and credential-shaped tokens in a text for a chat user.

    An ``_outbound_redactor`` of ``adapter`` (such as one with a policy for personal
    data) takes the place of the core filter, and ``_redact_secrets_outbound = False``
    turns the filter off. When the filter fails, a short notice is sent instead of the text.
    """
    if not text or not isinstance(text, str) or not getattr(adapter, "_redact_secrets_outbound", True):
        return text
    detail = ""
    try:
        redactor = getattr(adapter, "_outbound_redactor", None)
        if redactor is not None:
            masked = redactor.redact(text)
            if not isinstance(masked, str):  # an async filter gives a coroutine, which nothing awaits here
                getattr(masked, "close", lambda: None)()
                detail = f": redact() must return text, not {type(masked).__name__}"
                raise TypeError
            return masked
        from praisonaiagents.secrets import redact_outbound

        return redact_outbound(text)
    except Exception as exc:
        # Never the error's own message: a filter may quote the text in it.
        logger.error("The secret filter failed (%s%s), so a reply was held back.", type(exc).__name__, detail)
        return HELD_BACK
