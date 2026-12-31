"""
UI protocol types — lightweight contracts for agent-to-UI integration.

Zero runtime cost: TypedDict and constants only. No optional dependencies.
"""

from __future__ import annotations

from typing import Any, Dict, List, TypedDict, Union

# MIME type of A2UI payloads since A2UI v0.9 (A2A transport).
A2UI_MIME_TYPE = "application/a2ui+json"
# The name A2UI v0.8 used. Still read, and still sent for v0.8 messages.
A2UI_LEGACY_MIME_TYPE = "application/json+a2ui"

# Message keys that exist only in A2UI v0.8.
_V0_8_KEYS = ("beginRendering", "surfaceUpdate", "dataModelUpdate")


def is_a2ui_mime_type(mime_type: Any) -> bool:
    """Return True for the current and the v0.8 A2UI MIME type."""
    return mime_type in (A2UI_MIME_TYPE, A2UI_LEGACY_MIME_TYPE)


def a2ui_mime_type_for(messages: Any) -> str:
    """Return the MIME type that belongs to the A2UI version of ``messages``."""
    legacy = isinstance(messages, list) and any(
        isinstance(m, dict) and any(key in m for key in _V0_8_KEYS) for m in messages
    )
    return A2UI_LEGACY_MIME_TYPE if legacy else A2UI_MIME_TYPE


class A2UIToolResultProtocol(TypedDict, total=False):
    """
    Output shape from ``send_a2ui_messages`` — the integrator contract for any UI.

    Example:
        if is_a2ui_mime_type(result.get("mime_type")):
            render(result["messages"])
    """

    mime_type: str
    messages: List[Dict[str, Any]]
    a2ui_part: Union[Dict[str, Any], List[Any]]
