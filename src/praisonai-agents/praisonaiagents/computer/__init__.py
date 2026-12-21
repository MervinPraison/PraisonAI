"""Computer Use Tier 1 protocols and data models (lazy exports)."""

from __future__ import annotations

_PROTOCOL_EXPORTS = frozenset({
    "NORM_SCALE",
    "DEFAULT_UNTRUSTED_A11Y_HEADER",
    "NormPoint",
    "NormRect",
    "DisplayGeometry",
    "FrameEnvelope",
    "A11yNode",
    "A11yTree",
    "ComputerAction",
    "ActionChunk",
    "ActionResult",
    "OverlayAnnotation",
    "ConfirmPillRequest",
    "ConfirmPillResult",
    "RealtimeEvent",
    "ComputerDriverProtocol",
    "VisualOverlayProtocol",
})

__all__ = [
    "NORM_SCALE",
    "DEFAULT_UNTRUSTED_A11Y_HEADER",
    "NormPoint",
    "NormRect",
    "DisplayGeometry",
    "FrameEnvelope",
    "A11yNode",
    "A11yTree",
    "ComputerAction",
    "ActionChunk",
    "ActionResult",
    "OverlayAnnotation",
    "ConfirmPillRequest",
    "ConfirmPillResult",
    "RealtimeEvent",
    "ComputerDriverProtocol",
    "VisualOverlayProtocol",
]


def __getattr__(name: str):
    if name in _PROTOCOL_EXPORTS:
        from . import protocols
        return getattr(protocols, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
