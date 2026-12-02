"""Small helpers shared by ``llm.py``, ``openai_client.py`` and ``agent/tool_execution.py``.

Each had its own copy (G-30); this keeps one. Stdlib only, so importing it is free.
"""

from asyncio import CancelledError
from contextlib import contextmanager
from contextvars import ContextVar
import logging
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


class _RequestLimitCancelled(CancelledError):
    """Cancellation while waiting for a model request permit."""


_captured_tool_turns = ContextVar("praisonai_captured_tool_turns", default=None)


@contextmanager
def _capture_tool_turns(enabled=True):
    """Collect tool turns for one completion without modifying the response."""
    captured = []
    token = _captured_tool_turns.set(captured if enabled else None)
    try:
        yield captured
    finally:
        _captured_tool_turns.reset(token)


def _tool_turns_for_response(captured, response):
    # A nested model call or a replaced response must not supply this transcript.
    return next((turns for result, turns in reversed(captured) if result is response), [])


def inject_steering(msgs: List[Dict[str, Any]], steering_drain: Optional[Callable[[], Any]]) -> None:
    """Append queued steering notes as user messages; a failing drain is ignored."""
    if steering_drain is None:
        return
    try:
        for note in (steering_drain() or []):
            if note:
                msgs.append({"role": "user", "content": f"[steering] {note}"})
    except Exception as err:  # noqa: BLE001 - steering must never break a turn
        logger.debug("Steering drain failed (ignored): %s", err)


def usage_value(usage: Any, *names: str) -> int:
    """First non-None token count under any of *names*, from a dict or an object."""
    for name in names:
        value = usage.get(name) if isinstance(usage, dict) else getattr(usage, name, None)
        if value is not None:
            return int(value or 0)
    return 0


def usage_detail(usage: Any, detail_names: tuple, name: str) -> int:
    """*name* inside the first present ``*_tokens_details`` block, from a dict or an object."""
    for detail_name in detail_names:
        details = usage.get(detail_name) if isinstance(usage, dict) else getattr(usage, detail_name, None)
        if details:
            value = details.get(name) if isinstance(details, dict) else getattr(details, name, None)
            if value is not None:
                return int(value or 0)
    return 0


def tool_parse_error_message(function_name: str, tool_call_id: str) -> Dict[str, str]:
    """Build a tool-role message telling the model its arguments were lost.

    Surfacing this instead of dispatching with {} converts a silent
    wrong-action-reported-as-success into a visible, retryable error.
    """
    return {
        "role": "tool",
        "tool_call_id": tool_call_id,
        "content": (
            f"Error: arguments for tool '{function_name}' could not be parsed "
            f"(the argument string was invalid or truncated). "
            f"The tool was NOT executed. Please re-emit the tool call with "
            f"complete, valid JSON arguments."
        ),
    }
