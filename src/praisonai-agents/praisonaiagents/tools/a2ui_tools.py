"""
A2UI tools — optional declarative UI via Google's a2ui-agent-sdk.

Usage:
    from praisonaiagents import Agent
    from praisonaiagents.tools.a2ui_tools import send_a2ui_messages

    agent = Agent(name="assistant", tools=[send_a2ui_messages])
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Union

from praisonaiagents.tools.decorator import tool
from praisonaiagents.ui.protocols import a2ui_mime_type_for

# Message keys models often emit as top-level tool kwargs instead of ``messages``.
_A2UI_MSG_KEYS: tuple[str, ...] = (
    "createSurface",
    "updateComponents",
    "updateDataModel",
    "deleteSurface",
    "beginRendering",
    "surfaceUpdate",
    "dataModelUpdate",
)

_A2UI_MSG_KEY_ORDER: tuple[str, ...] = (
    "createSurface",
    "beginRendering",
    "updateComponents",
    "surfaceUpdate",
    "updateDataModel",
    "dataModelUpdate",
    "deleteSurface",
)


def _messages_from_tool_args(
    messages: Union[List[Dict[str, Any]], Dict[str, Any], str, None],
    kwargs: Dict[str, Any],
) -> Union[List[Dict[str, Any]], Dict[str, Any], str]:
    """Accept ``messages`` or top-level A2UI message keys (LLM tool-call shape)."""
    if messages is not None:
        if (
            isinstance(messages, list)
            and not messages
            and any(k in kwargs for k in _A2UI_MSG_KEYS)
        ):
            # Some providers send ``messages: []`` alongside message-key kwargs.
            pass
        else:
            return messages
    if not kwargs:
        raise ValueError(
            "messages is required (a list of A2UI message dicts, a JSON string, "
            "or pass createSurface/updateComponents/… as keyword arguments)",
        )
    keys = [k for k in _A2UI_MSG_KEY_ORDER if k in kwargs]
    keys.extend(k for k in kwargs if k in _A2UI_MSG_KEYS and k not in keys)
    if not keys:
        extra = ", ".join(sorted(kwargs))
        raise TypeError(
            f"send_a2ui_messages() got unexpected keyword argument(s): {extra}",
        )
    if len(keys) == 1:
        return [{keys[0]: kwargs[keys[0]]}]
    return [{k: kwargs[k]} for k in keys]


def _unwrap_messages(messages: Union[List[Dict[str, Any]], Dict[str, Any], str]) -> List[Dict[str, Any]]:
    """Minimal unwrap for common LLM arg shapes (not full UI normalisation)."""
    if isinstance(messages, str):
        try:
            messages = json.loads(messages)
        except json.JSONDecodeError as exc:
            raise ValueError(f"messages JSON string is not valid JSON: {exc}") from exc

    if isinstance(messages, dict):
        if "messages" in messages:
            messages = messages["messages"]
        else:
            messages = [messages]

    if not isinstance(messages, list):
        raise ValueError("messages must be a list of A2UI message dicts or a JSON string")

    return messages


@tool
def send_a2ui_messages(
    messages: Union[List[Dict[str, Any]], Dict[str, Any], str, None] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """
    Send validated A2UI JSON messages to a connected A2UI renderer client.

    Pass a list of A2UI message dicts (createSurface, updateComponents, etc.),
    a JSON string, or the same keys as top-level keyword arguments (common
    LLM tool-call shape). Requires: pip install praisonaiagents[a2ui]

    Args:
        messages: A2UI message list or JSON string from the model.
        **kwargs: Optional ``createSurface``, ``updateComponents``, etc.

    Returns:
        Dict with mime_type and serialised messages for A2A/AG-UI clients.
    """
    from praisonaiagents.ui.a2ui.adapter import create_a2ui_part

    messages = _unwrap_messages(_messages_from_tool_args(messages, kwargs))

    create_a2ui_part({"messages": messages})  # raises when the SDK is missing

    return {
        # Not the SDK's value: it differs between releases for the same messages.
        "mime_type": a2ui_mime_type_for(messages),
        "messages": messages,
        "a2ui_part": {"messages": messages},
    }
