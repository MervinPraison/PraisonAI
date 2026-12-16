"""Pure-stdlib PNG encoder, VLM image normalization, tile budget scaling, and ROI crops.

Zero required third-party dependencies (no Pillow required). Ensures Vision LLMs
(Ollama, Gemini, OpenAI, Anthropic) always receive valid PNG or JPEG bytes and
never raw pixel buffers.
"""

from __future__ import annotations

import logging
import math
import struct
import zlib
from typing import Dict, Optional, Tuple

from praisonaiagents.computer.protocols import NORM_SCALE, FrameEnvelope, NormRect

logger = logging.getLogger(__name__)

PNG_SIGNATURE: bytes = b"\x89PNG\r\n\x1a\n"
JPEG_SOI: bytes = b"\xff\xd8"

# pixel_format -> (channels, png_color_type, swap_rb)
_FORMAT_SPECS: Dict[str, Tuple[int, int, bool]] = {
    "rgb": (3, 2, False),
    "bgr": (3, 2, True),
    "rgba": (4, 6, False),
    "bgra": (4, 6, True),
    "l": (1, 0, False),
    "gray": (1, 0, False),
    "grey": (1, 0, False),
}

_MIME_TO_PIXEL_FORMAT: Dict[str, str] = {
    "image/x-raw-rgb": "rgb",
    "image/x-raw-bgr": "bgr",
    "image/x-raw-rgba": "rgba",
    "image/x-raw-bgra": "bgra",
    "image/x-raw-l": "l",
    "image/x-raw-gray": "gray",
    "image/x-raw-grey": "gray",
}


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type)
    crc = zlib.crc32(data, crc) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def encode_raw_to_png(
    raw_bytes: bytes | bytearray | memoryview,
    width: int,
    height: int,
    pixel_format: str = "rgb",
    *,
    compression_level: int = 6,
) -> bytes:
    """Encode a raw pixel buffer into a valid PNG image using pure stdlib.

    Supports ``"rgb"``, ``"bgr"``, ``"rgba"``, ``"bgra"`` (swapping B<->R),
    and ``"l"`` / ``"gray"`` (8-bit grayscale).
    """
    fmt = (pixel_format or "rgb").strip().lower()
    if fmt not in _FORMAT_SPECS:
        raise ValueError(
            f"Unsupported pixel_format {pixel_format!r}; "
            f"expected one of {sorted(_FORMAT_SPECS)}"
        )
    w = int(width)
    h = int(height)
    if w <= 0 or h <= 0:
        raise ValueError(f"width and height must be positive, got ({w}, {h})")

    channels, color_type, swap_rb = _FORMAT_SPECS[fmt]
    row_bytes = w * channels
    expected = row_bytes * h
    mv = memoryview(raw_bytes)
    if len(mv) < expected:
        raise ValueError(
            f"raw_bytes too short for {w}x{h} {fmt}: got {len(mv)}, need {expected}"
        )

    src = bytes(mv[:expected])
    if swap_rb:
        swapped = bytearray(src)
        swapped[0::channels] = src[2::channels]
        swapped[2::channels] = src[0::channels]
        src = bytes(swapped)

    # Prepend PNG filter byte 0 (None) to each scanline.
    scanlines = bytearray((row_bytes + 1) * h)
    dst_stride = row_bytes + 1
    src_mv = memoryview(src)
    for y in range(h):
        d_off = y * dst_stride
        s_off = y * row_bytes
        scanlines[d_off] = 0
        scanlines[d_off + 1 : d_off + dst_stride] = src_mv[s_off : s_off + row_bytes]

    ihdr = struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0)
    compressed = zlib.compress(scanlines, level=max(0, min(9, int(compression_level))))
    return (
        PNG_SIGNATURE
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", compressed)
        + _png_chunk(b"IEND", b"")
    )


def _infer_raw_pixel_format(frame: FrameEnvelope) -> str:
    mime = (frame.mime_type or "").strip().lower()
    if mime in _MIME_TO_PIXEL_FORMAT:
        return _MIME_TO_PIXEL_FORMAT[mime]
    if "bgra" in mime:
        return "bgra"
    if "rgba" in mime:
        return "rgba"
    if "bgr" in mime:
        return "bgr"
    if "gray" in mime or "grey" in mime:
        return "l"
    if "rgb" in mime:
        return "rgb"

    pixels = int(frame.width) * int(frame.height)
    if pixels > 0:
        nbytes = len(frame.image_bytes)
        if nbytes >= pixels * 4:
            return "rgba"
        if nbytes >= pixels * 3:
            return "rgb"
        if nbytes >= pixels:
            return "l"
    return "rgb"


def ensure_png_or_jpeg(frame: FrameEnvelope) -> Tuple[bytes, str]:
    """Guarantee ``(image_bytes, mime_type)`` is valid PNG or JPEG for VLM consumption.

    - Passes valid PNG (``\\x89PNG``) and JPEG (``\\xff\\xd8``) payloads through untouched.
    - Converts raw RGB/BGR/RGBA/BGRA/grayscale buffers into valid PNG bytes via
      :func:`encode_raw_to_png`.
    """
    data = frame.image_bytes
    if not data:
        raise ValueError("FrameEnvelope.image_bytes is empty")

    if data.startswith(PNG_SIGNATURE) or data[:4] == b"\x89PNG":
        return data, "image/png"
    if data[:2] == JPEG_SOI:
        return data, "image/jpeg"

    fmt = _infer_raw_pixel_format(frame)
    png = encode_raw_to_png(data, frame.width, frame.height, pixel_format=fmt)
    return png, "image/png"


def crop_norm_rect(
    raw_bytes: bytes | bytearray | memoryview,
    width: int,
    height: int,
    rect: NormRect,
    pixel_format: str = "rgb",
) -> Tuple[bytes, int, int]:
    """Crop a ``NormRect`` ROI from a raw pixel buffer for high-res inspect/zoom.

    Returns ``(cropped_bytes, crop_width, crop_height)`` in the same ``pixel_format``.
    """
    fmt = (pixel_format or "rgb").strip().lower()
    if fmt not in _FORMAT_SPECS:
        raise ValueError(f"Unsupported pixel_format: {pixel_format!r}")
    w = int(width)
    h = int(height)
    if w <= 0 or h <= 0:
        raise ValueError(f"width and height must be positive, got ({w}, {h})")

    channels = _FORMAT_SPECS[fmt][0]
    stride = w * channels
    expected = stride * h
    mv = memoryview(raw_bytes)
    if len(mv) < expected:
        raise ValueError(
            f"raw_bytes too short for {w}x{h} {fmt}: got {len(mv)}, need {expected}"
        )

    r = rect.clamped()
    x0 = max(0, min(w - 1, int(math.floor((r.x / NORM_SCALE) * w))))
    y0 = max(0, min(h - 1, int(math.floor((r.y / NORM_SCALE) * h))))
    x1 = max(x0 + 1, min(w, int(math.ceil(((r.x + r.width) / NORM_SCALE) * w))))
    y1 = max(y0 + 1, min(h, int(math.ceil(((r.y + r.height) / NORM_SCALE) * h))))

    crop_w = x1 - x0
    crop_h = y1 - y0
    crop_row_bytes = crop_w * channels
    out = bytearray(crop_row_bytes * crop_h)
    row_start = x0 * channels
    row_end = x1 * channels
    for idx, row in enumerate(range(y0, y1)):
        s_base = row * stride
        d_base = idx * crop_row_bytes
        out[d_base : d_base + crop_row_bytes] = mv[s_base + row_start : s_base + row_end]
    return bytes(out), crop_w, crop_h


def downscale_raw(
    raw_bytes: bytes | bytearray | memoryview,
    width: int,
    height: int,
    target_w: int,
    target_h: int,
    pixel_format: str = "rgb",
) -> Tuple[bytes, int, int]:
    """Pure-stdlib nearest-center downscaler for raw pixel buffers."""
    fmt = (pixel_format or "rgb").strip().lower()
    if fmt not in _FORMAT_SPECS:
        raise ValueError(f"Unsupported pixel_format: {pixel_format!r}")
    w, h = int(width), int(height)
    tw, th = int(target_w), int(target_h)
    if w <= 0 or h <= 0 or tw <= 0 or th <= 0:
        raise ValueError("Dimensions must be positive")
    channels = _FORMAT_SPECS[fmt][0]
    expected = w * h * channels
    mv = memoryview(raw_bytes)
    if len(mv) < expected:
        raise ValueError(f"raw_bytes too short: got {len(mv)}, need {expected}")
    if tw == w and th == h:
        return bytes(mv[:expected]), w, h

    stride = w * channels
    out = bytearray(tw * th * channels)
    xs = [min(w - 1, ((c * 2 + 1) * w) // (2 * tw)) * channels for c in range(tw)]
    ys = [min(h - 1, ((r * 2 + 1) * h) // (2 * th)) * stride for r in range(th)]
    dst = 0
    for row_base in ys:
        for x_off in xs:
            p = row_base + x_off
            out[dst : dst + channels] = mv[p : p + channels]
            dst += channels
    return bytes(out), tw, th


class TileBudgetScaler:
    """Computes aspect-preserving target image dimensions for vision token budgets.

    Each vision token corresponds to a ``patch_size x patch_size`` tile
    (default 32x32). Supports low-cost cruising vs high-detail ``inspect``
    modes while enforcing ``hard_cap_tokens``.
    """

    def __init__(
        self,
        patch_size: int = 32,
        cruise_max_tokens: int = 768,
        inspect_max_tokens: int = 2048,
        hard_cap_tokens: int = 4096,
    ) -> None:
        if patch_size <= 0:
            raise ValueError(f"patch_size must be positive, got {patch_size!r}")
        if cruise_max_tokens <= 0 or inspect_max_tokens <= 0 or hard_cap_tokens <= 0:
            raise ValueError("Token budgets must be positive")
        self.patch_size = int(patch_size)
        self.cruise_max_tokens = int(cruise_max_tokens)
        self.inspect_max_tokens = int(inspect_max_tokens)
        self.hard_cap_tokens = int(hard_cap_tokens)

    def estimate_tokens(self, width: int, height: int) -> int:
        """Estimate patch-tile token count for an image of size ``(width, height)``."""
        w = max(1, int(width))
        h = max(1, int(height))
        p = self.patch_size
        return math.ceil(w / p) * math.ceil(h / p)

    def target_size(
        self,
        width: int,
        height: int,
        *,
        inspect: bool = False,
        max_tokens: Optional[int] = None,
    ) -> Tuple[int, int]:
        """Compute target ``(target_w, target_h)`` within the mode's token budget.

        Never upscales an image already within budget, preserves aspect ratio,
        and guarantees ``estimate_tokens(tw, th) <= budget``.
        """
        w = int(width)
        h = int(height)
        if w <= 0 or h <= 0:
            raise ValueError(f"width and height must be positive, got ({w}, {h})")

        raw_budget = (
            int(max_tokens)
            if max_tokens is not None
            else (self.inspect_max_tokens if inspect else self.cruise_max_tokens)
        )
        budget = max(1, min(raw_budget, self.hard_cap_tokens))

        if self.estimate_tokens(w, h) <= budget:
            return (w, h)

        # Solve for scale s such that ceil(w*s / p) * ceil(h*s / p) <= budget.
        p = self.patch_size
        aspect = w / float(h)
        # Continuous upper bound on tile count along each axis.
        max_area_px = float(budget) * float(p * p)
        scale = math.sqrt(max_area_px / float(w * h))
        tw = max(1, min(w, int(math.floor(w * scale))))
        th = max(1, min(h, int(math.floor(h * scale))))

        # Snap downward until discrete ceiling tiles strictly fit within budget.
        while self.estimate_tokens(tw, th) > budget:
            tiles_w = math.ceil(tw / p)
            tiles_h = math.ceil(th / p)
            if tiles_w == 1 and tiles_h == 1:
                break
            # Prefer reducing the dimension that keeps aspect ratio closest.
            if tiles_w > 1 and (tiles_h == 1 or (tw / float(max(1, th))) >= aspect):
                tw = max(1, (tiles_w - 1) * p)
            else:
                th = max(1, (tiles_h - 1) * p)
        return (tw, th)


__all__ = [
    "PNG_SIGNATURE",
    "JPEG_SOI",
    "encode_raw_to_png",
    "ensure_png_or_jpeg",
    "crop_norm_rect",
    "downscale_raw",
    "TileBudgetScaler",
]
