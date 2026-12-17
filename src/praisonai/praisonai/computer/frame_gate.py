"""256x160 cell-center luma FrameGate with sticky baseline and ROI digest.

Drops redundant frames before vision/LLM encoding while preserving gradual
changes (sticky baseline), excluding menu-bar / own-HUD regions, emitting
periodic heartbeats, and suppressing busy animated banners when the
accessibility tree is unchanged.
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence, Tuple

from praisonaiagents.computer.protocols import NORM_SCALE, NormRect

logger = logging.getLogger(__name__)

_PIXEL_OFFSETS = {
    # pixel_format -> (channels, r_offset, g_offset, b_offset)
    "rgb": (3, 0, 1, 2),
    "bgr": (3, 2, 1, 0),
    "rgba": (4, 0, 1, 2),
    "bgra": (4, 2, 1, 0),
    "l": (1, 0, 0, 0),
    "gray": (1, 0, 0, 0),
}


@dataclass(frozen=True)
class FrameGateDecision:
    """Result of evaluating a single frame against ``FrameGate``."""

    emit: bool
    reason: str
    changed_cells: int = 0
    changed_rects: Tuple[NormRect, ...] = ()
    dirty_bbox: Optional[NormRect] = None
    max_luma_delta: int = 0


def _try_import_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]

        return np
    except ImportError:
        return None


def _try_import_xxhash() -> Any:
    try:
        import xxhash  # type: ignore[import-not-found]

        return xxhash
    except ImportError:
        return None


def _extract_raw_buffer(
    frame: Any,
    width: Optional[int],
    height: Optional[int],
    pixel_format: str,
) -> Tuple[bytes | bytearray, int, int, str]:
    """Normalize raw bytes, PIL Image, or numpy ndarray into ``(bytes, w, h, fmt)``."""
    fmt = pixel_format.lower()
    if isinstance(frame, (bytes, bytearray, memoryview)):
        if width is None or height is None:
            raise ValueError("width and height are required when passing raw bytes")
        raw = bytes(frame) if isinstance(frame, memoryview) else frame
        return raw, int(width), int(height), fmt

    # PIL.Image duck typing (no module-level Pillow import).
    if hasattr(frame, "tobytes") and hasattr(frame, "size") and hasattr(frame, "mode"):
        w, h = frame.size
        mode = str(frame.mode).upper()
        if mode == "RGB":
            return frame.tobytes(), int(w), int(h), "rgb"
        if mode == "RGBA":
            return frame.tobytes(), int(w), int(h), "rgba"
        if mode == "L":
            return frame.tobytes(), int(w), int(h), "l"
        converted = frame.convert("RGB")
        return converted.tobytes(), int(w), int(h), "rgb"

    # numpy ndarray duck typing.
    if hasattr(frame, "shape") and hasattr(frame, "tobytes"):
        shape = frame.shape
        if len(shape) == 2:
            h, w = int(shape[0]), int(shape[1])
            return frame.tobytes(), w, h, "l"
        if len(shape) == 3:
            h, w, c = int(shape[0]), int(shape[1]), int(shape[2])
            if c == 1:
                fmt = "l"
            elif c == 4:
                if fmt == "rgb" or fmt not in ("rgba", "bgra"):
                    fmt = "bgra" if fmt == "bgr" else "rgba"
            elif c == 3:
                if fmt not in ("rgb", "bgr"):
                    fmt = "rgb"
            elif fmt not in _PIXEL_OFFSETS:
                fmt = "rgb"
            return frame.tobytes(), w, h, fmt

    raise TypeError(f"Unsupported frame type for FrameGate: {type(frame).__name__}")


def roi_digest(
    raw_bytes: bytes | bytearray | memoryview,
    width: int,
    height: int,
    rect: Optional[NormRect] = None,
    *,
    channels: int = 3,
) -> str:
    """Compute a fast 64-bit digest of a ``NormRect`` ROI (xxh3_64 or blake2b)."""
    if width <= 0 or height <= 0 or channels <= 0:
        raise ValueError("width, height, and channels must be positive")
    mv = memoryview(raw_bytes)
    stride = width * channels
    expected = stride * height
    if len(mv) < expected:
        raise ValueError(
            f"raw_bytes too small: got {len(mv)}, need at least {expected}"
        )

    if rect is None:
        x0, y0, x1, y1 = 0, 0, width, height
    else:
        r = rect.clamped()
        x0 = max(0, min(width, int((r.x / NORM_SCALE) * width)))
        y0 = max(0, min(height, int((r.y / NORM_SCALE) * height)))
        x1 = max(x0, min(width, int(((r.x + r.width) / NORM_SCALE) * width)))
        y1 = max(y0, min(height, int(((r.y + r.height) / NORM_SCALE) * height)))

    xx = _try_import_xxhash()
    hasher = xx.xxh3_64() if xx is not None else hashlib.blake2b(digest_size=8)

    if x0 == 0 and x1 == width:
        hasher.update(mv[y0 * stride : y1 * stride])
    else:
        row_start = x0 * channels
        row_end = x1 * channels
        for row in range(y0, y1):
            base = row * stride
            hasher.update(mv[base + row_start : base + row_end])
    return hasher.hexdigest()


class FrameGate:
    """256x160 cell-center luma change detector with sticky baseline.

    Key properties:
    - Computes ``luma = (B * 29 + G * 150 + R * 77) >> 8`` at each cell center.
    - Uses a sticky baseline that updates ONLY when a frame is emitted, so
      gradual sub-threshold changes accumulate until they cross ``luma_threshold``.
    - Excludes row 0 (menu bar) when ``exclude_top_row=True`` and any own-HUD
      ``excluded_rects``.
    - Emits a periodic heartbeat after ``heartbeat_s`` even on static screens.
    - Suppresses busy animated regions once ``busy_rect_suppress_count``
      consecutive updates stay within the same dirty region AND ``a11y_hash``
      is unchanged.
    """

    def __init__(
        self,
        grid_w: int = 256,
        grid_h: int = 160,
        luma_threshold: int = 6,
        heartbeat_s: float = 1.0,
        exclude_top_row: bool = True,
        excluded_rects: Sequence[NormRect] = (),
        busy_rect_suppress_count: int = 4,
        *,
        clock: Callable[[], float] = time.monotonic,
        use_numpy: bool = True,
    ) -> None:
        if grid_w <= 0 or grid_h <= 0:
            raise ValueError("grid_w and grid_h must be positive")
        self.grid_w = int(grid_w)
        self.grid_h = int(grid_h)
        self.luma_threshold = int(luma_threshold)
        self.heartbeat_s = float(heartbeat_s)
        self.exclude_top_row = bool(exclude_top_row)
        self.busy_rect_suppress_count = max(1, int(busy_rect_suppress_count))
        self._clock = clock
        self._np = _try_import_numpy() if use_numpy else None

        self._excluded_rects: Tuple[NormRect, ...] = tuple(
            r.clamped() for r in excluded_rects
        )
        self._mask: bytearray = self._build_exclusion_mask()
        self._baseline: Optional[bytes] = None
        self._last_emit_ts: Optional[float] = None
        self._busy_bbox: Optional[Tuple[int, int, int, int]] = None
        self._busy_a11y_hash: Optional[str] = None
        self._busy_streak: int = 0

    @property
    def excluded_rects(self) -> Tuple[NormRect, ...]:
        """Currently excluded HUD rectangles."""
        return self._excluded_rects

    def set_excluded_rects(self, rects: Sequence[NormRect]) -> None:
        """Update excluded HUD rectangles and rebuild cell mask."""
        self._excluded_rects = tuple(r.clamped() for r in rects)
        self._mask = self._build_exclusion_mask()

    def reset(self) -> None:
        """Clear sticky baseline and busy-screen suppression state."""
        self._baseline = None
        self._last_emit_ts = None
        self._busy_bbox = None
        self._busy_a11y_hash = None
        self._busy_streak = 0

    def _build_exclusion_mask(self) -> bytearray:
        """Return a ``grid_w * grid_h`` byte mask (1 = active, 0 = excluded)."""
        gw, gh = self.grid_w, self.grid_h
        mask = bytearray(b"\x01" * (gw * gh))
        if self.exclude_top_row and gh > 0:
            mask[0:gw] = b"\x00" * gw
        for rect in self._excluded_rects:
            if rect.width <= 0 or rect.height <= 0:
                continue
            r = rect.clamped()
            c0 = max(0, min(gw, int((r.x / NORM_SCALE) * gw)))
            c1 = max(c0, min(gw, int(((r.x + r.width) / NORM_SCALE) * gw + 0.999999)))
            r0 = max(0, min(gh, int((r.y / NORM_SCALE) * gh)))
            r1 = max(r0, min(gh, int(((r.y + r.height) / NORM_SCALE) * gh + 0.999999)))
            zeros = b"\x00" * (c1 - c0)
            for row in range(r0, r1):
                base = row * gw
                mask[base + c0 : base + c1] = zeros
        return mask

    def sample_luma_grid(
        self,
        frame: Any,
        width: Optional[int] = None,
        height: Optional[int] = None,
        pixel_format: str = "rgb",
    ) -> bytes:
        """Sample ``grid_w x grid_h`` cell-center luma bytes ``(B*29 + G*150 + R*77) >> 8``."""
        raw, w, h, fmt = _extract_raw_buffer(frame, width, height, pixel_format)
        if fmt not in _PIXEL_OFFSETS:
            raise ValueError(f"Unsupported pixel_format: {pixel_format!r}")
        channels, r_off, g_off, b_off = _PIXEL_OFFSETS[fmt]
        if w <= 0 or h <= 0:
            raise ValueError("Frame width and height must be positive")
        expected = w * h * channels
        if len(raw) < expected:
            raise ValueError(
                f"Frame buffer too short: got {len(raw)}, need at least {expected}"
            )

        gw, gh = self.grid_w, self.grid_h
        if self._np is not None:
            return self._sample_luma_numpy(raw, w, h, channels, r_off, g_off, b_off)
        return self._sample_luma_python(raw, w, h, channels, r_off, g_off, b_off, gw, gh)

    def _sample_luma_numpy(
        self,
        raw: bytes | bytearray,
        w: int,
        h: int,
        channels: int,
        r_off: int,
        g_off: int,
        b_off: int,
    ) -> bytes:
        np = self._np
        xs = np.clip(
            ((np.arange(self.grid_w, dtype=np.int64) * 2 + 1) * w) // (2 * self.grid_w),
            0,
            w - 1,
        )
        ys = np.clip(
            ((np.arange(self.grid_h, dtype=np.int64) * 2 + 1) * h) // (2 * self.grid_h),
            0,
            h - 1,
        )
        if channels == 1:
            arr_l = np.frombuffer(raw, dtype=np.uint8, count=w * h).reshape((h, w))
            return arr_l[np.ix_(ys, xs)].tobytes()
        arr = np.frombuffer(raw, dtype=np.uint8, count=w * h * channels).reshape(
            (h, w, channels)
        )
        sampled = arr[np.ix_(ys, xs)]
        r = sampled[:, :, r_off].astype(np.uint16)
        g = sampled[:, :, g_off].astype(np.uint16)
        b = sampled[:, :, b_off].astype(np.uint16)
        luma = ((b * 29 + g * 150 + r * 77) >> 8).astype(np.uint8)
        return luma.tobytes()

    @staticmethod
    def _sample_luma_python(
        raw: bytes | bytearray,
        w: int,
        h: int,
        channels: int,
        r_off: int,
        g_off: int,
        b_off: int,
        gw: int,
        gh: int,
    ) -> bytes:
        mv = memoryview(raw)
        stride = w * channels
        xs = [min(w - 1, ((c * 2 + 1) * w) // (2 * gw)) * channels for c in range(gw)]
        ys = [min(h - 1, ((r * 2 + 1) * h) // (2 * gh)) * stride for r in range(gh)]
        out = bytearray(gw * gh)
        idx = 0
        if channels == 1:
            for row_base in ys:
                for col_off in xs:
                    out[idx] = mv[row_base + col_off]
                    idx += 1
            return bytes(out)
        for row_base in ys:
            for col_off in xs:
                p = row_base + col_off
                out[idx] = (
                    mv[p + b_off] * 29 + mv[p + g_off] * 150 + mv[p + r_off] * 77
                ) >> 8
                idx += 1
        return bytes(out)

    def _cell_bbox_to_norm_rect(
        self, c0: int, r0: int, c1: int, r1: int
    ) -> NormRect:
        x = (c0 / self.grid_w) * NORM_SCALE
        y = (r0 / self.grid_h) * NORM_SCALE
        w = ((c1 - c0 + 1) / self.grid_w) * NORM_SCALE
        h = ((r1 - r0 + 1) / self.grid_h) * NORM_SCALE
        return NormRect(x=x, y=y, width=w, height=h).clamped()

    @staticmethod
    def _bbox_inside(
        inner: Tuple[int, int, int, int], outer: Tuple[int, int, int, int]
    ) -> bool:
        return (
            inner[0] >= outer[0]
            and inner[1] >= outer[1]
            and inner[2] <= outer[2]
            and inner[3] <= outer[3]
        )

    def evaluate(
        self,
        frame: Any,
        width: Optional[int] = None,
        height: Optional[int] = None,
        *,
        pixel_format: str = "rgb",
        a11y_hash: Optional[str] = None,
        timestamp: Optional[float] = None,
    ) -> FrameGateDecision:
        """Evaluate a frame and decide whether to emit or drop it."""
        now = float(self._clock() if timestamp is None else timestamp)
        grid = self.sample_luma_grid(frame, width, height, pixel_format=pixel_format)

        # First frame always emits and establishes sticky baseline.
        if self._baseline is None:
            self._baseline = grid
            self._last_emit_ts = now
            self._busy_bbox = None
            self._busy_a11y_hash = a11y_hash
            self._busy_streak = 0
            full = NormRect(x=0.0, y=0.0, width=NORM_SCALE, height=NORM_SCALE)
            return FrameGateDecision(
                emit=True,
                reason="initial_frame",
                changed_cells=self.grid_w * self.grid_h,
                changed_rects=(full,),
                dirty_bbox=full,
                max_luma_delta=255,
            )

        changed_cells, max_delta, bbox = self._diff_grids(self._baseline, grid)
        heartbeat_due = (
            self._last_emit_ts is not None
            and self.heartbeat_s > 0
            and (now - self._last_emit_ts) >= self.heartbeat_s
        )

        if changed_cells == 0:
            if heartbeat_due:
                self._baseline = grid
                self._last_emit_ts = now
                return FrameGateDecision(
                    emit=True,
                    reason="heartbeat",
                    changed_cells=0,
                    changed_rects=(),
                    dirty_bbox=None,
                    max_luma_delta=max_delta,
                )
            return FrameGateDecision(
                emit=False,
                reason="static",
                changed_cells=0,
                changed_rects=(),
                dirty_bbox=None,
                max_luma_delta=max_delta,
            )

        assert bbox is not None
        norm_bbox = self._cell_bbox_to_norm_rect(*bbox)

        # Busy-screen suppression: animated banner inside unchanged dirty region
        # with unchanged a11y_hash.
        if (
            a11y_hash is not None
            and a11y_hash != ""
            and self._busy_a11y_hash == a11y_hash
            and self._busy_bbox is not None
            and self._bbox_inside(bbox, self._busy_bbox)
        ):
            self._busy_streak += 1
            if self._busy_streak >= self.busy_rect_suppress_count:
                if heartbeat_due:
                    self._baseline = grid
                    self._last_emit_ts = now
                    return FrameGateDecision(
                        emit=True,
                        reason="heartbeat",
                        changed_cells=changed_cells,
                        changed_rects=(norm_bbox,),
                        dirty_bbox=norm_bbox,
                        max_luma_delta=max_delta,
                    )
                return FrameGateDecision(
                    emit=False,
                    reason="busy_rect_suppressed",
                    changed_cells=changed_cells,
                    changed_rects=(norm_bbox,),
                    dirty_bbox=norm_bbox,
                    max_luma_delta=max_delta,
                )
        else:
            self._busy_bbox = bbox
            self._busy_a11y_hash = a11y_hash
            self._busy_streak = 1

        # Emit and advance sticky baseline.
        self._baseline = grid
        self._last_emit_ts = now
        return FrameGateDecision(
            emit=True,
            reason="luma_changed",
            changed_cells=changed_cells,
            changed_rects=(norm_bbox,),
            dirty_bbox=norm_bbox,
            max_luma_delta=max_delta,
        )

    def should_emit(
        self,
        frame: Any,
        width: Optional[int] = None,
        height: Optional[int] = None,
        *,
        pixel_format: str = "rgb",
        a11y_hash: Optional[str] = None,
        timestamp: Optional[float] = None,
    ) -> bool:
        """Convenience boolean wrapper around :meth:`evaluate`."""
        return self.evaluate(
            frame,
            width,
            height,
            pixel_format=pixel_format,
            a11y_hash=a11y_hash,
            timestamp=timestamp,
        ).emit

    def _diff_grids(
        self, baseline: bytes, current: bytes
    ) -> Tuple[int, int, Optional[Tuple[int, int, int, int]]]:
        gw, gh = self.grid_w, self.grid_h
        thresh = self.luma_threshold
        mask = self._mask

        if self._np is not None:
            np = self._np
            b_arr = np.frombuffer(baseline, dtype=np.uint8).astype(np.int16)
            c_arr = np.frombuffer(current, dtype=np.uint8).astype(np.int16)
            m_arr = np.frombuffer(mask, dtype=np.uint8)
            diff = np.abs(c_arr - b_arr) * m_arr
            max_delta = int(diff.max()) if diff.size else 0
            changed = diff >= thresh
            changed_cells = int(changed.sum())
            if changed_cells == 0:
                return 0, max_delta, None
            ys, xs = np.nonzero(changed.reshape((gh, gw)))
            return (
                changed_cells,
                max_delta,
                (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())),
            )

        changed_cells = 0
        max_delta = 0
        min_c = gw
        min_r = gh
        max_c = -1
        max_r = -1

        for idx in range(gw * gh):
            if not mask[idx]:
                continue
            delta = current[idx] - baseline[idx]
            if delta < 0:
                delta = -delta
            if delta > max_delta:
                max_delta = delta
            if delta >= thresh:
                changed_cells += 1
                r, c = divmod(idx, gw)
                if c < min_c:
                    min_c = c
                if c > max_c:
                    max_c = c
                if r < min_r:
                    min_r = r
                if r > max_r:
                    max_r = r

        if changed_cells == 0:
            return 0, max_delta, None
        return changed_cells, max_delta, (min_c, min_r, max_c, max_r)


__all__ = [
    "FrameGate",
    "FrameGateDecision",
    "roi_digest",
]
