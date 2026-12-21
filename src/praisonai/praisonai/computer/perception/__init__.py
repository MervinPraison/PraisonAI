"""Perception utilities: pure-stdlib PNG codec, tile budgeting, AX diffing, and trigger policy."""

from __future__ import annotations

from praisonai.computer.perception.ax_diff import (
    AXDiffEngine,
    AXDiffResult,
    ActiveApplicationHistory,
    ScreenshotTriggerPolicy,
    format_diff,
)
from praisonai.computer.perception.image_codec import (
    JPEG_SOI,
    PNG_SIGNATURE,
    TileBudgetScaler,
    crop_norm_rect,
    downscale_raw,
    encode_raw_to_png,
    ensure_png_or_jpeg,
)

__all__ = [
    "PNG_SIGNATURE",
    "JPEG_SOI",
    "encode_raw_to_png",
    "ensure_png_or_jpeg",
    "crop_norm_rect",
    "downscale_raw",
    "TileBudgetScaler",
    "AXDiffResult",
    "AXDiffEngine",
    "format_diff",
    "ScreenshotTriggerPolicy",
    "ActiveApplicationHistory",
]
