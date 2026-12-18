"""Multi-monitor geometry, mixed-DPI mapping, and generation fences.

Provides:
- ``DisplayLayout``: mixed-DPI multi-monitor coordinate transforms using the
  DeskDive axis-shift correction, pixel-center ``NORM1000`` ``[0, 1000]``
  mapping, and macOS Quartz <-> AppKit Y-axis flips.
- ``DisplayFrameFence``: thread-safe monotonic ``generation_id`` guard that
  rejects stale actions targeted at an outdated display layout or frame.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from praisonaiagents.computer.protocols import (
    NORM_SCALE,
    DisplayGeometry,
    NormPoint,
    NormRect,
)

logger = logging.getLogger(__name__)


class StaleDisplayInput(Exception):
    """Raised when an input action references a stale display generation ID."""

    def __init__(
        self,
        message: str = "Stale display generation ID",
        *,
        expected: Optional[int] = None,
        received: Optional[int] = None,
    ) -> None:
        self.expected = expected
        self.received = received
        if expected is not None or received is not None:
            message = f"{message} (expected={expected}, received={received})"
        super().__init__(message)


@dataclass(frozen=True)
class PhysicalDisplayBounds:
    """Axis-shifted physical backing-pixel bounds for a display."""

    display_id: str
    phys_x: float
    phys_y: float
    width_px: int
    height_px: int
    shift_x: float
    shift_y: float


class DisplayLayout:
    """Multi-monitor layout with DeskDive mixed-DPI axis-shift correction.

    On mixed-DPI setups (for example a 2x Retina display adjacent to a 1x
    external display), logical coordinates in Quartz points are contiguous,
    whereas multiplying logical coordinates by each monitor's local scale
    causes overlaps or gaps. This class computes per-axis cumulative scale
    shifts from strictly preceding displays and re-zeroes physical coordinates
    to the primary display's origin.
    """

    def __init__(self, displays: Sequence[DisplayGeometry]) -> None:
        if not displays:
            raise ValueError("DisplayLayout requires at least one DisplayGeometry")
        self._displays: Tuple[DisplayGeometry, ...] = tuple(displays)
        self._by_id: Dict[str, DisplayGeometry] = {
            d.display_id: d for d in self._displays
        }
        self._primary: DisplayGeometry = next(
            (d for d in self._displays if d.is_primary),
            self._displays[0],
        )
        self._physical: Dict[str, PhysicalDisplayBounds] = (
            self._compute_physical_bounds()
        )

    @property
    def displays(self) -> Tuple[DisplayGeometry, ...]:
        """All displays in this layout."""
        return self._displays

    @property
    def primary(self) -> DisplayGeometry:
        """Primary display (origin reference)."""
        return self._primary

    def get_display(self, display_id: Optional[str] = None) -> DisplayGeometry:
        """Look up a display by ID, defaulting to the primary display."""
        if display_id is None:
            return self._primary
        try:
            return self._by_id[display_id]
        except KeyError as exc:
            raise KeyError(f"Unknown display_id: {display_id!r}") from exc

    def physical_bounds(
        self, display_id: Optional[str] = None
    ) -> PhysicalDisplayBounds:
        """Return DeskDive axis-shifted physical backing-pixel bounds."""
        disp = self.get_display(display_id)
        return self._physical[disp.display_id]

    def _compute_physical_bounds(self) -> Dict[str, PhysicalDisplayBounds]:
        eps = 1e-6

        # X-axis sweep: sort left-to-right; accumulate width_pt * (scale - 1)
        # across strictly preceding displays (using max over predecessors so
        # vertically stacked displays in the same column are not double-counted).
        x_sorted = sorted(self._displays, key=lambda d: (d.x, d.y, d.display_id))
        shift_x: Dict[str, float] = {}
        for d in x_sorted:
            best = 0.0
            for prev in x_sorted:
                if prev.display_id == d.display_id:
                    continue
                if prev.x + prev.width_pt <= d.x + eps:
                    candidate = shift_x[prev.display_id] + prev.width_pt * (
                        prev.scale_factor - 1.0
                    )
                    if candidate > best:
                        best = candidate
            shift_x[d.display_id] = best

        # Y-axis sweep: sort top-to-bottom; accumulate height_pt * (scale - 1).
        y_sorted = sorted(self._displays, key=lambda d: (d.y, d.x, d.display_id))
        shift_y: Dict[str, float] = {}
        for d in y_sorted:
            best = 0.0
            for prev in y_sorted:
                if prev.display_id == d.display_id:
                    continue
                if prev.y + prev.height_pt <= d.y + eps:
                    candidate = shift_y[prev.display_id] + prev.height_pt * (
                        prev.scale_factor - 1.0
                    )
                    if candidate > best:
                        best = candidate
            shift_y[d.display_id] = best

        # Raw shifted coordinates, then re-zero to primary display origin.
        raw_x = {d.display_id: d.x + shift_x[d.display_id] for d in self._displays}
        raw_y = {d.display_id: d.y + shift_y[d.display_id] for d in self._displays}
        origin_x = raw_x[self._primary.display_id]
        origin_y = raw_y[self._primary.display_id]

        result: Dict[str, PhysicalDisplayBounds] = {}
        for d in self._displays:
            px_w = d.width_px if d.width_px > 0 else int(round(d.width_pt * d.scale_factor))
            px_h = d.height_px if d.height_px > 0 else int(round(d.height_pt * d.scale_factor))
            result[d.display_id] = PhysicalDisplayBounds(
                display_id=d.display_id,
                phys_x=raw_x[d.display_id] - origin_x,
                phys_y=raw_y[d.display_id] - origin_y,
                width_px=px_w,
                height_px=px_h,
                shift_x=shift_x[d.display_id] - shift_x[self._primary.display_id],
                shift_y=shift_y[d.display_id] - shift_y[self._primary.display_id],
            )
        return result

    # ------------------------------------------------------------------
    # Pixel-center NORM1000 <-> Physical backing pixels <-> Global points
    # ------------------------------------------------------------------

    @staticmethod
    def _norm_to_local_pixel(norm_val: float, size_px: int, pixel_center: bool) -> float:
        clamped = max(0.0, min(NORM_SCALE, float(norm_val)))
        if size_px <= 1:
            return 0.5 if pixel_center and size_px == 1 else 0.0
        if pixel_center:
            return 0.5 + (clamped / NORM_SCALE) * float(size_px - 1)
        return (clamped / NORM_SCALE) * float(size_px)

    @staticmethod
    def _local_pixel_to_norm(px_val: float, size_px: int, pixel_center: bool) -> float:
        if size_px <= 1:
            return 500.0 if size_px == 1 else 0.0
        if pixel_center:
            norm = ((float(px_val) - 0.5) / float(size_px - 1)) * NORM_SCALE
        else:
            norm = (float(px_val) / float(size_px)) * NORM_SCALE
        return max(0.0, min(NORM_SCALE, norm))

    def norm_to_physical_pixel(
        self,
        point: NormPoint,
        display_id: Optional[str] = None,
        *,
        pixel_center: bool = True,
    ) -> Tuple[float, float]:
        """Map ``NormPoint`` ``[0, 1000]`` into axis-shifted physical backing pixels."""
        pb = self.physical_bounds(display_id)
        pt = point.clamped()
        lx = self._norm_to_local_pixel(pt.x, pb.width_px, pixel_center)
        ly = self._norm_to_local_pixel(pt.y, pb.height_px, pixel_center)
        return (pb.phys_x + lx, pb.phys_y + ly)

    def physical_pixel_to_norm(
        self,
        phys_x: float,
        phys_y: float,
        display_id: Optional[str] = None,
        *,
        pixel_center: bool = True,
    ) -> NormPoint:
        """Map axis-shifted physical backing pixels into ``NormPoint`` ``[0, 1000]``."""
        pb = self.physical_bounds(display_id)
        lx = float(phys_x) - pb.phys_x
        ly = float(phys_y) - pb.phys_y
        return NormPoint(
            x=self._local_pixel_to_norm(lx, pb.width_px, pixel_center),
            y=self._local_pixel_to_norm(ly, pb.height_px, pixel_center),
        ).clamped()

    def norm_to_global_point(
        self,
        point: NormPoint,
        display_id: Optional[str] = None,
        *,
        pixel_center: bool = True,
    ) -> Tuple[float, float]:
        """Map ``NormPoint`` ``[0, 1000]`` into Quartz / global logical points."""
        disp = self.get_display(display_id)
        pb = self._physical[disp.display_id]
        pt = point.clamped()
        scale = disp.scale_factor if disp.scale_factor > 0 else 1.0
        lx_px = self._norm_to_local_pixel(pt.x, pb.width_px, pixel_center)
        ly_px = self._norm_to_local_pixel(pt.y, pb.height_px, pixel_center)
        return (disp.x + lx_px / scale, disp.y + ly_px / scale)

    def global_point_to_norm(
        self,
        gx: float,
        gy: float,
        display_id: Optional[str] = None,
        *,
        pixel_center: bool = True,
    ) -> NormPoint:
        """Map Quartz / global logical points into ``NormPoint`` ``[0, 1000]``."""
        disp = (
            self.display_at_global_point(gx, gy)
            if display_id is None
            else self.get_display(display_id)
        )
        pb = self._physical[disp.display_id]
        scale = disp.scale_factor if disp.scale_factor > 0 else 1.0
        lx_px = (float(gx) - disp.x) * scale
        ly_px = (float(gy) - disp.y) * scale
        return NormPoint(
            x=self._local_pixel_to_norm(lx_px, pb.width_px, pixel_center),
            y=self._local_pixel_to_norm(ly_px, pb.height_px, pixel_center),
        ).clamped()

    def global_point_to_physical_pixel(
        self,
        gx: float,
        gy: float,
        display_id: Optional[str] = None,
    ) -> Tuple[float, float]:
        """Convert Quartz / global logical points to axis-shifted physical pixels."""
        disp = (
            self.display_at_global_point(gx, gy)
            if display_id is None
            else self.get_display(display_id)
        )
        pb = self._physical[disp.display_id]
        scale = disp.scale_factor if disp.scale_factor > 0 else 1.0
        return (
            pb.phys_x + (float(gx) - disp.x) * scale,
            pb.phys_y + (float(gy) - disp.y) * scale,
        )

    def physical_pixel_to_global_point(
        self,
        phys_x: float,
        phys_y: float,
        display_id: Optional[str] = None,
    ) -> Tuple[float, float]:
        """Convert axis-shifted physical pixels to Quartz / global logical points."""
        if display_id is not None:
            disp = self.get_display(display_id)
        else:
            disp = self.display_at_physical_pixel(phys_x, phys_y)
        pb = self._physical[disp.display_id]
        scale = disp.scale_factor if disp.scale_factor > 0 else 1.0
        return (
            disp.x + (float(phys_x) - pb.phys_x) / scale,
            disp.y + (float(phys_y) - pb.phys_y) / scale,
        )

    def display_at_global_point(self, gx: float, gy: float) -> DisplayGeometry:
        """Return the display containing global point ``(gx, gy)``, or primary."""
        for d in self._displays:
            if d.x <= gx < d.x + d.width_pt and d.y <= gy < d.y + d.height_pt:
                return d
        # Inclusive edge fallback before defaulting to primary.
        for d in self._displays:
            if d.x <= gx <= d.x + d.width_pt and d.y <= gy <= d.y + d.height_pt:
                return d
        return self._primary

    def display_at_physical_pixel(self, phys_x: float, phys_y: float) -> DisplayGeometry:
        """Return the display containing physical pixel ``(phys_x, phys_y)``, or primary."""
        for d in self._displays:
            pb = self._physical[d.display_id]
            if (
                pb.phys_x <= phys_x < pb.phys_x + pb.width_px
                and pb.phys_y <= phys_y < pb.phys_y + pb.height_px
            ):
                return d
        for d in self._displays:
            pb = self._physical[d.display_id]
            if (
                pb.phys_x <= phys_x <= pb.phys_x + pb.width_px
                and pb.phys_y <= phys_y <= pb.phys_y + pb.height_px
            ):
                return d
        return self._primary

    def norm_rect_to_global_rect(
        self,
        rect: NormRect,
        display_id: Optional[str] = None,
    ) -> Tuple[float, float, float, float]:
        """Map a ``NormRect`` into Quartz global points ``(x, y, w, h)``."""
        disp = self.get_display(display_id)
        r = rect.clamped()
        return (
            disp.x + (r.x / NORM_SCALE) * disp.width_pt,
            disp.y + (r.y / NORM_SCALE) * disp.height_pt,
            (r.width / NORM_SCALE) * disp.width_pt,
            (r.height / NORM_SCALE) * disp.height_pt,
        )

    # ------------------------------------------------------------------
    # macOS Quartz (top-left origin) <-> AppKit (bottom-left origin)
    # ------------------------------------------------------------------

    def quartz_to_appkit_point(self, qx: float, qy: float) -> Tuple[float, float]:
        """Flip a Quartz top-left point into AppKit bottom-left coordinates."""
        return (float(qx), self._primary.height_pt - float(qy))

    def appkit_to_quartz_point(self, ax: float, ay: float) -> Tuple[float, float]:
        """Flip an AppKit bottom-left point into Quartz top-left coordinates."""
        return (float(ax), self._primary.height_pt - float(ay))

    def quartz_to_appkit_rect(
        self, qx: float, qy: float, width: float, height: float
    ) -> Tuple[float, float, float, float]:
        """Flip a Quartz ``(x, y, w, h)`` rect into AppKit bottom-left coords."""
        return (
            float(qx),
            self._primary.height_pt - (float(qy) + float(height)),
            float(width),
            float(height),
        )

    def appkit_to_quartz_rect(
        self, ax: float, ay: float, width: float, height: float
    ) -> Tuple[float, float, float, float]:
        """Flip an AppKit ``(x, y, w, h)`` rect into Quartz top-left coords."""
        return (
            float(ax),
            self._primary.height_pt - (float(ay) + float(height)),
            float(width),
            float(height),
        )


class DisplayFrameFence:
    """Thread-safe monotonic generation counter for display frames/layouts."""

    def __init__(self, initial: int = 0) -> None:
        self._lock = threading.Lock()
        self._generation: int = int(initial)

    @property
    def current_generation(self) -> int:
        """Current monotonic generation ID."""
        with self._lock:
            return self._generation

    def advance(self) -> int:
        """Increment and return the new generation ID."""
        with self._lock:
            self._generation += 1
            return self._generation

    def reset(self, generation: int = 0) -> int:
        """Reset the generation counter (e.g. after a bridge server reconnect)."""
        with self._lock:
            self._generation = max(0, int(generation))
            return self._generation

    def validate(
        self,
        generation_id: Optional[int],
        *,
        raise_on_stale: bool = False,
        require_present: bool = False,
    ) -> bool:
        """Check whether ``generation_id`` matches ``current_generation``.

        Args:
            generation_id: Generation ID attached to an action or frame.
                ``None`` is accepted unless ``require_present=True``.
            raise_on_stale: When True, raise ``StaleDisplayInput`` on mismatch.
            require_present: When True, ``None`` is treated as stale.

        Returns:
            True if valid, False on mismatch (when ``raise_on_stale=False``).
        """
        with self._lock:
            current = self._generation
        if generation_id is None:
            if not require_present:
                return True
            if raise_on_stale:
                raise StaleDisplayInput(
                    "Missing display generation ID",
                    expected=current,
                    received=None,
                )
            return False
        if int(generation_id) != current:
            logger.debug(
                "DisplayFrameFence mismatch: expected=%d received=%s",
                current,
                generation_id,
            )
            if raise_on_stale:
                raise StaleDisplayInput(
                    "Action targeted stale display generation",
                    expected=current,
                    received=int(generation_id),
                )
            return False
        return True

    def assert_current(self, generation_id: Optional[int]) -> int:
        """Assert ``generation_id`` matches ``current_generation`` or raise ``StaleDisplayInput``."""
        self.validate(generation_id, raise_on_stale=True, require_present=True)
        return self.current_generation


__all__ = [
    "StaleDisplayInput",
    "PhysicalDisplayBounds",
    "DisplayLayout",
    "DisplayFrameFence",
]
