"""macOS ComputerDriverProtocol implementation with split lazy PyObjC imports.

Features:
- Independent lazy PyObjC loaders (``_try_quartz``, ``_try_appkit``, ``_try_ax``)
  with clean stdlib fallbacks (``screencapture -x`` + ``osascript``) so capture,
  displays, frontmost app, and window probing work even without ApplicationServices.
- Re-exports 2-pass semantic + geometric ``AXDiffEngine`` / ``AXDiffResult``
  from ``praisonai.computer.perception.ax_diff``.
- ``ManualAccessibilityLedger`` toggling ONLY ``AXManualAccessibility=True``
  (never ``AXEnhancedUserInterface``), checking prior value first and restoring
  flipped PIDs on ``close()`` and ``atexit``.
- Bounded recursive ``AXChildren`` traversal (max depth 8, max 200 nodes, 0.04s
  per-element timeout) with ``AXSheet``/``AXDialog`` text extraction.
- Full 3-rung monotonic input chain supporting ``click``, ``double_click``,
  ``right_click``, ``move``, ``drag``, ``scroll``, ``type``, ``paste``,
  ``press``, ``hotkey``, ``key_down``, ``key_up``, ``launch``, ``spotlight``,
  and ``wait``, plus ``UUIDPasteGuard`` non-destructive paste and tracked
  model-held modifier release.
"""

from __future__ import annotations

import atexit
import json
import logging
import os
import struct
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from praisonaiagents.computer.protocols import (
    NORM_SCALE,
    A11yNode,
    A11yTree,
    ActionResult,
    ComputerAction,
    DisplayGeometry,
    FrameEnvelope,
    NormPoint,
    NormRect,
)
from praisonai.computer.actionability import ActionabilityGate
from praisonai.computer.drivers.base import BaseComputerDriver
from praisonai.computer.drivers.paste import (
    NSPB_TRANSIENT_TYPE,
    SENTINEL_MIME_TYPE,
    MacOSPasteboardBackend,
    PasteResult,
    UUIDPasteGuard,
)
from praisonai.computer.perception.ax_diff import (
    AXDiffEngine,
    AXDiffResult,
    ActiveApplicationHistory,
)
from praisonai.computer.preemption import DEFAULT_SYNTHETIC_EVENT_TAG
from praisonai.computer.privacy import redact_a11y_tree

logger = logging.getLogger(__name__)

CLICK_PRE_MOVE_SETTLE_S: float = 0.018
CLICK_HOLD_DWELL_S: float = 0.014
DOUBLE_CLICK_GAP_S: float = 0.030
LAUNCH_ACTIVATE_TIMEOUT_S: float = 1.0
LAUNCH_ACTIVATE_POLL_S: float = 0.08

# Unconditional 8 macOS modifier virtual keycodes:
# Right Cmd (54), Left Cmd (55), Left Shift (56), Left Option (58),
# Left Ctrl (59), Right Shift (60), Right Option (61), Right Ctrl (62).
MACOS_MODIFIER_KEYCODES: Tuple[int, ...] = (54, 55, 56, 58, 59, 60, 61, 62)

# CoreGraphics CGEventFields for background postToPid window/sub-window targeting.
CG_EVENT_FIELD_WINDOW_UNDER_MOUSE: int = 91
CG_EVENT_FIELD_WINDOW_UNDER_MOUSE_SUB: int = 92

# Backward-compatible pasteboard sentinel alias.
SENTINEL_PASTEBOARD_TYPE: str = SENTINEL_MIME_TYPE

# Bounded AX traversal limits.
AX_MAX_DEPTH: int = 8
AX_MAX_NODES: int = 200
AX_ELEMENT_TIMEOUT_S: float = 0.04

# macOS ANSI virtual keycodes for HID press / hotkey verbs.
MACOS_KEYCODE_MAP: Dict[str, int] = {
    "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7,
    "c": 8, "v": 9, "b": 11, "q": 12, "w": 13, "e": 14, "r": 15,
    "y": 16, "t": 17, "1": 18, "2": 19, "3": 20, "4": 21, "6": 22,
    "5": 23, "=": 24, "9": 25, "7": 26, "-": 27, "8": 28, "0": 29,
    "]": 30, "o": 31, "u": 32, "[": 33, "i": 34, "p": 35,
    "return": 36, "enter": 36, "l": 37, "j": 38, "'": 39, "k": 40,
    ";": 41, "\\": 42, ",": 43, "/": 44, "n": 45, "m": 46, ".": 47,
    "tab": 48, "space": 49, "`": 50, "delete": 51, "backspace": 51,
    "escape": 53, "esc": 53,
    "cmd": 55, "command": 55, "meta": 55, "super": 55,
    "shift": 56, "capslock": 57,
    "alt": 58, "option": 58, "opt": 58,
    "ctrl": 59, "control": 59,
    "f5": 96, "f6": 97, "f7": 98, "f3": 99, "f8": 100, "f9": 101,
    "f11": 103, "f10": 109, "f12": 111, "home": 115, "pageup": 116,
    "forwarddelete": 117, "f4": 118, "end": 119, "f2": 120,
    "pagedown": 121, "f1": 122,
    "left": 123, "right": 124, "down": 125, "up": 126,
}

_MODIFIER_ALIASES: Dict[str, Tuple[str, int]] = {
    "cmd": ("cmd", 55),
    "command": ("cmd", 55),
    "meta": ("cmd", 55),
    "super": ("cmd", 55),
    "shift": ("shift", 56),
    "alt": ("alt", 58),
    "option": ("alt", 58),
    "opt": ("alt", 58),
    "ctrl": ("ctrl", 59),
    "control": ("ctrl", 59),
}


def _try_quartz() -> Optional[Any]:
    """Lazily import Quartz on macOS; return ``None`` if unavailable."""
    if sys.platform != "darwin":
        return None
    try:
        import Quartz  # type: ignore[import-not-found]

        return Quartz
    except ImportError:
        return None


def _try_appkit() -> Optional[Any]:
    """Lazily import AppKit on macOS; return ``None`` if unavailable."""
    if sys.platform != "darwin":
        return None
    try:
        import AppKit  # type: ignore[import-not-found]

        return AppKit
    except ImportError:
        return None


def _try_ax() -> Optional[Any]:
    """Lazily import ApplicationServices (AXUIElement) on macOS; return ``None`` if unavailable."""
    if sys.platform != "darwin":
        return None
    try:
        import ApplicationServices  # type: ignore[import-not-found]

        return ApplicationServices
    except ImportError:
        return None


def _require_pyobjc() -> Tuple[Any, Any, Any]:
    """Lazily import Quartz, ApplicationServices, and AppKit (backward-compat helper)."""
    if sys.platform != "darwin":
        raise RuntimeError(
            "MacOSComputerDriver requires macOS (darwin). "
            "Use MockComputerDriver or create_driver('auto') on other platforms."
        )
    quartz = _try_quartz()
    app_services = _try_ax()
    appkit = _try_appkit()
    if quartz is None or app_services is None or appkit is None:
        raise RuntimeError(
            "macOS Computer Use requires PyObjC frameworks. "
            "Install with: pip install 'praisonai[computer-macos]'"
        )
    return quartz, app_services, appkit


class ManualAccessibilityLedger:
    """Tracks PIDs where we enabled ``AXManualAccessibility=True`` and restores on exit.

    Never touches ``AXEnhancedUserInterface`` (which degrades performance in
    Chromium/Electron apps and can leave persistent UI artifacts). Checks the
    prior value first so PIDs that already had ``AXManualAccessibility=True``
    are never erroneously disabled on teardown.
    """

    def __init__(
        self,
        *,
        ax_module: Optional[Any] = None,
        register_atexit: bool = True,
    ) -> None:
        self._ax_module = ax_module
        self._lock = threading.Lock()
        self._flipped_pids: Set[int] = set()
        self._atexit_registered: bool = False
        self._register_atexit_enabled: bool = bool(register_atexit)

    def _ax(self) -> Optional[Any]:
        if self._ax_module is not None:
            return self._ax_module
        return _try_ax()

    @property
    def flipped_pids(self) -> frozenset[int]:
        with self._lock:
            return frozenset(self._flipped_pids)

    def enable(self, pid: int) -> bool:
        """Enable ``AXManualAccessibility=True`` for ``pid`` if not already enabled."""
        ax = self._ax()
        if ax is None:
            return False
        target = int(pid)
        try:
            app_ref = ax.AXUIElementCreateApplication(target)
            err_get, prior = ax.AXUIElementCopyAttributeValue(
                app_ref, "AXManualAccessibility", None
            )
            if err_get == 0 and bool(prior) is True:
                return True
            err_set = ax.AXUIElementSetAttributeValue(
                app_ref, "AXManualAccessibility", True
            )
            if err_set == 0:
                with self._lock:
                    self._flipped_pids.add(target)
                    if self._register_atexit_enabled and not self._atexit_registered:
                        atexit.register(self.restore)
                        self._atexit_registered = True
                return True
            return False
        except Exception as exc:
            logger.debug("AXManualAccessibility enable failed for pid=%s: %s", target, exc)
            return False

    def restore(self, pid: Optional[int] = None) -> int:
        """Restore ``AXManualAccessibility=False`` for ``pid`` or all flipped PIDs."""
        with self._lock:
            if pid is not None:
                target = int(pid)
                targets = [target] if target in self._flipped_pids else []
                self._flipped_pids.discard(target)
            else:
                targets = sorted(self._flipped_pids)
                self._flipped_pids.clear()

        if not targets:
            return 0
        ax = self._ax()
        if ax is None:
            return 0

        restored = 0
        for target in targets:
            try:
                app_ref = ax.AXUIElementCreateApplication(target)
                err = ax.AXUIElementSetAttributeValue(
                    app_ref, "AXManualAccessibility", False
                )
                if err == 0:
                    restored += 1
            except Exception as exc:
                logger.debug(
                    "AXManualAccessibility restore failed for pid=%s: %s", target, exc
                )
        return restored

    def close(self) -> None:
        self.restore()
        with self._lock:
            if self._atexit_registered:
                try:
                    atexit.unregister(self.restore)
                except Exception as exc:
                    logger.debug("atexit.unregister failed in ManualAccessibilityLedger: %s", exc)
                self._atexit_registered = False


_DEFAULT_AX_LEDGER = ManualAccessibilityLedger()


def enable_manual_accessibility(
    pid: int,
    *,
    ledger: Optional[ManualAccessibilityLedger] = None,
) -> bool:
    """Set ``AXManualAccessibility = True`` on an app via ``ManualAccessibilityLedger``."""
    active_ledger = ledger if ledger is not None else _DEFAULT_AX_LEDGER
    return active_ledger.enable(pid)


def _parse_png_dimensions(png_bytes: bytes) -> Tuple[int, int]:
    """Read ``(width, height)`` from a PNG IHDR chunk without Pillow."""
    if len(png_bytes) >= 24 and png_bytes[:8] == b"\x89PNG\r\n\x1a\n":
        w, h = struct.unpack(">II", png_bytes[16:24])
        return int(w), int(h)
    return 0, 0


def _extract_ax_point(ax: Any, raw_val: Any) -> Optional[Tuple[float, float]]:
    if raw_val is None:
        return None
    if isinstance(raw_val, (tuple, list)) and len(raw_val) >= 2:
        return float(raw_val[0]), float(raw_val[1])
    if isinstance(raw_val, dict) and "x" in raw_val and "y" in raw_val:
        return float(raw_val["x"]), float(raw_val["y"])
    if hasattr(raw_val, "x") and hasattr(raw_val, "y"):
        return float(raw_val.x), float(raw_val.y)
    getter = getattr(ax, "AXValueGetValue", None)
    cg_point_type = getattr(ax, "kAXValueCGPointType", 1)
    if getter is not None:
        try:
            ok, pt = getter(raw_val, cg_point_type, None)
            if ok and pt is not None:
                return float(pt.x), float(pt.y)
        except Exception as exc:
            logger.debug("AXValueGetValue(CGPoint) failed: %s", exc)
    return None


def _extract_ax_size(ax: Any, raw_val: Any) -> Optional[Tuple[float, float]]:
    if raw_val is None:
        return None
    if isinstance(raw_val, (tuple, list)) and len(raw_val) >= 2:
        return float(raw_val[0]), float(raw_val[1])
    if isinstance(raw_val, dict) and "width" in raw_val and "height" in raw_val:
        return float(raw_val["width"]), float(raw_val["height"])
    if hasattr(raw_val, "width") and hasattr(raw_val, "height"):
        return float(raw_val.width), float(raw_val.height)
    getter = getattr(ax, "AXValueGetValue", None)
    cg_size_type = getattr(ax, "kAXValueCGSizeType", 2)
    if getter is not None:
        try:
            ok, sz = getter(raw_val, cg_size_type, None)
            if ok and sz is not None:
                return float(sz.width), float(sz.height)
        except Exception as exc:
            logger.debug("AXValueGetValue(CGSize) failed: %s", exc)
    return None


def _modifier_flag_for_name(quartz: Any, canonical: str) -> int:
    mapping = {
        "cmd": getattr(quartz, "kCGEventFlagMaskCommand", 0x100000),
        "shift": getattr(quartz, "kCGEventFlagMaskShift", 0x020000),
        "alt": getattr(quartz, "kCGEventFlagMaskAlternate", 0x080000),
        "ctrl": getattr(quartz, "kCGEventFlagMaskControl", 0x040000),
    }
    return int(mapping.get(canonical, 0))


class MacOSComputerDriver(BaseComputerDriver):
    """macOS ComputerDriverProtocol backed by CoreGraphics, AXUIElement, and stdlib fallbacks."""

    def __init__(
        self,
        *,
        event_tag: int = DEFAULT_SYNTHETIC_EVENT_TAG,
        actionability: Optional[ActionabilityGate] = None,
        paste_guard: Optional[UUIDPasteGuard] = None,
        manual_ax_ledger: Optional[ManualAccessibilityLedger] = None,
        app_history: Optional[ActiveApplicationHistory] = None,
        click_pre_move_settle_s: float = CLICK_PRE_MOVE_SETTLE_S,
        click_hold_dwell_s: float = CLICK_HOLD_DWELL_S,
        double_click_gap_s: float = DOUBLE_CLICK_GAP_S,
        launch_activate_timeout_s: float = LAUNCH_ACTIVATE_TIMEOUT_S,
        launch_activate_poll_s: float = LAUNCH_ACTIVATE_POLL_S,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.event_tag = int(event_tag)
        self.actionability = actionability or ActionabilityGate()
        self.ax_diff = AXDiffEngine()
        self.app_history = app_history or ActiveApplicationHistory()
        self._manual_ax_ledger = manual_ax_ledger or ManualAccessibilityLedger()
        self._paste_guard = paste_guard
        self._click_pre_move_settle_s: float = max(0.0, float(click_pre_move_settle_s))
        self._click_hold_dwell_s: float = max(0.0, float(click_hold_dwell_s))
        self._double_click_gap_s: float = max(0.0, float(double_click_gap_s))
        self._launch_activate_timeout_s: float = max(0.0, float(launch_activate_timeout_s))
        self._launch_activate_poll_s: float = max(0.005, float(launch_activate_poll_s))
        self._ax_ref_cache: Dict[str, Any] = {}
        self._ax_ref_identity: Dict[str, Dict[str, Any]] = {}
        self._ax_snapshot_counter: int = 0
        self._model_held_modifiers: Set[int] = set()
        self._generation_layouts: Dict[int, Any] = {}
        self._last_layout_signature: Optional[Tuple[DisplayGeometry, ...]] = None
        self._layout_lock = threading.Lock()
        self.last_dialog_text: str = ""

    @staticmethod
    def _extract_display_id(action: ComputerAction) -> Optional[str]:
        did = getattr(action, "display_id", None)
        if did is None and isinstance(action.metadata, dict):
            did = action.metadata.get("display_id")
        return str(did) if did is not None and str(did).strip() else None

    def _record_displays_for_fence(self, displays: Sequence[DisplayGeometry]) -> None:
        sig = tuple(displays)
        with self._layout_lock:
            if self._last_layout_signature is not None and sig != self._last_layout_signature:
                self.fence.advance()
            self._last_layout_signature = sig

    def _sync_layout_fence(self, layout: Optional[Any] = None) -> Any:
        current_layout = layout if layout is not None else self.layout()
        sig = current_layout.displays
        with self._layout_lock:
            if self._last_layout_signature is not None and sig != self._last_layout_signature:
                self.fence.advance()
            self._last_layout_signature = sig
            gen = self.fence.current_generation
            self._generation_layouts[gen] = current_layout
            if len(self._generation_layouts) > 16:
                for old_gen in sorted(self._generation_layouts)[:-16]:
                    self._generation_layouts.pop(old_gen, None)
        return current_layout

    def _require_darwin(self) -> None:
        if sys.platform != "darwin":
            raise RuntimeError(
                "MacOSComputerDriver requires macOS (darwin). "
                "Use MockComputerDriver or create_driver('auto') on other platforms."
            )

    def _new_event_source(self, quartz: Any) -> Any:
        src = quartz.CGEventSourceCreate(quartz.kCGEventSourceStatePrivate)
        quartz.CGEventSourceSetLocalEventsSuppressionInterval(src, 0.0)
        quartz.CGEventSourceSetUserData(src, self.event_tag)
        return src

    def _fallback_displays(self) -> List[DisplayGeometry]:
        """Stdlib fallback display discovery via ``system_profiler`` / ``osascript``."""
        try:
            proc = subprocess.run(
                ["system_profiler", "SPDisplaysDataType", "-json"],
                capture_output=True,
                text=True,
                timeout=3.0,
            )
            if proc.returncode == 0 and proc.stdout:
                data = json.loads(proc.stdout)
                displays: List[DisplayGeometry] = []
                idx = 0
                for gpu in data.get("SPDisplaysDataType") or ():
                    for ndrv in gpu.get("spdisplays_ndrvs") or ():
                        res = str(ndrv.get("_spdisplays_pixels", "") or ndrv.get("_spdisplays_resolution", ""))
                        parts = [p for p in res.replace("x", " ").split() if p.isdigit()]
                        if len(parts) >= 2:
                            px_w, px_h = int(parts[0]), int(parts[1])
                            scale = 2.0 if "retina" in res.lower() else 1.0
                            displays.append(
                                DisplayGeometry(
                                    display_id=str(idx),
                                    x=0.0,
                                    y=0.0,
                                    width_pt=px_w / scale,
                                    height_pt=px_h / scale,
                                    width_px=px_w,
                                    height_px=px_h,
                                    scale_factor=scale,
                                    is_primary=(idx == 0),
                                )
                            )
                            idx += 1
                if displays:
                    return displays
        except Exception as exc:
            logger.debug("system_profiler display fallback failed: %s", exc)

        # Secondary osascript fallback querying Finder desktop bounds.
        try:
            proc = subprocess.run(
                [
                    "osascript",
                    "-e",
                    'tell application "Finder" to get bounds of window of desktop',
                ],
                capture_output=True,
                text=True,
                timeout=2.0,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                nums = [int(p.strip()) for p in proc.stdout.strip().split(",")]
                if len(nums) == 4 and nums[2] > nums[0] and nums[3] > nums[1]:
                    w = float(nums[2] - nums[0])
                    h = float(nums[3] - nums[1])
                    return [
                        DisplayGeometry(
                            display_id="0",
                            x=float(nums[0]),
                            y=float(nums[1]),
                            width_pt=w,
                            height_pt=h,
                            width_px=int(w),
                            height_px=int(h),
                            scale_factor=1.0,
                            is_primary=True,
                        )
                    ]
        except Exception as exc:
            logger.debug("osascript display fallback failed: %s", exc)

        return [
            DisplayGeometry(
                display_id="0",
                x=0.0,
                y=0.0,
                width_pt=1440.0,
                height_pt=900.0,
                width_px=1440,
                height_px=900,
                scale_factor=1.0,
                is_primary=True,
            )
        ]

    def list_displays(self) -> List[DisplayGeometry]:
        self._require_darwin()
        quartz = _try_quartz()
        if quartz is None:
            displays = self._fallback_displays()
            self._record_displays_for_fence(displays)
            return displays

        err, active_ids, count = quartz.CGGetActiveDisplayList(32, None, None)
        if err != 0 or not active_ids:
            raise RuntimeError(f"CGGetActiveDisplayList failed (err={err})")
        main_id = quartz.CGMainDisplayID()
        displays: List[DisplayGeometry] = []
        for did in active_ids[:count]:
            bounds = quartz.CGDisplayBounds(did)
            mode = quartz.CGDisplayCopyDisplayMode(did)
            px_w = int(quartz.CGDisplayModeGetPixelWidth(mode)) if mode else int(bounds.size.width)
            px_h = int(quartz.CGDisplayModeGetPixelHeight(mode)) if mode else int(bounds.size.height)
            scale = (px_w / bounds.size.width) if bounds.size.width > 0 else 1.0
            displays.append(
                DisplayGeometry(
                    display_id=str(did),
                    x=float(bounds.origin.x),
                    y=float(bounds.origin.y),
                    width_pt=float(bounds.size.width),
                    height_pt=float(bounds.size.height),
                    width_px=px_w,
                    height_px=px_h,
                    scale_factor=float(scale),
                    is_primary=(did == main_id),
                )
            )
        self._record_displays_for_fence(displays)
        return displays

    def _capture_frame_screencapture(
        self,
        geom: DisplayGeometry,
        *,
        generation_id: Optional[int] = None,
    ) -> FrameEnvelope:
        """Stdlib fallback frame capture using ``screencapture -x``."""
        fd, tmp_path = tempfile.mkstemp(prefix="praisonai_cap_", suffix=".png")
        os.close(fd)
        try:
            proc = subprocess.run(
                ["screencapture", "-x", "-t", "png", tmp_path],
                capture_output=True,
                timeout=5.0,
            )
            if proc.returncode != 0:
                err_txt = proc.stderr.decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"screencapture failed (rc={proc.returncode}): {err_txt}")
            with open(tmp_path, "rb") as fh:
                png_bytes = fh.read()
        finally:
            try:
                os.unlink(tmp_path)
            except OSError as exc:
                logger.debug("Failed to remove temporary capture %s: %s", tmp_path, exc)

        w, h = _parse_png_dimensions(png_bytes)
        if w <= 0 or h <= 0:
            w, h = geom.width_px, geom.height_px
        return FrameEnvelope(
            image_bytes=png_bytes,
            mime_type="image/png",
            width=w,
            height=h,
            generation_id=(
                int(generation_id)
                if generation_id is not None
                else self.fence.current_generation
            ),
            capture_ntp_ms=int(time.time() * 1000),
            geometry=geom,
            display_id=geom.display_id,
        )

    def capture_frame(
        self,
        display_id: Optional[str] = None,
        app_scope: Optional[Sequence[str]] = None,
    ) -> FrameEnvelope:
        scoped = [str(a).strip() for a in (app_scope or ()) if str(a).strip()]
        if scoped:
            raise PermissionError(
                f"MacOSComputerDriver cannot enforce app_scope={scoped!r} on full-display capture; failing closed."
            )
        self._require_darwin()
        layout = self._sync_layout_fence()
        gen_id = self.fence.current_generation
        geom = layout.get_display(display_id)
        quartz = _try_quartz()
        if quartz is None:
            return self._capture_frame_screencapture(geom, generation_id=gen_id)

        cg_id = int(geom.display_id)
        img = quartz.CGDisplayCreateImage(cg_id)
        if img is None:
            raise RuntimeError(
                "Screen capture returned None — grant Screen Recording permission in System Settings."
            )
        w = int(quartz.CGImageGetWidth(img))
        h = int(quartz.CGImageGetHeight(img))
        data_provider = quartz.CGImageGetDataProvider(img)
        raw_cf = quartz.CGDataProviderCopyData(data_provider)
        raw_bytes = bytes(raw_cf)
        expected_row = w * 4
        bpr = 0
        get_bpr = getattr(quartz, "CGImageGetBytesPerRow", None)
        if callable(get_bpr):
            try:
                bpr = int(get_bpr(img))
            except (TypeError, ValueError):
                bpr = 0
        if w > 0 and h > 0:
            if bpr > expected_row and len(raw_bytes) >= bpr * h:
                mv = memoryview(raw_bytes)
                raw_bytes = b"".join(
                    mv[r * bpr : r * bpr + expected_row] for r in range(h)
                )
            elif len(raw_bytes) > expected_row * h:
                raw_bytes = raw_bytes[: expected_row * h]
        return FrameEnvelope(
            image_bytes=raw_bytes,
            mime_type="image/x-raw-bgra",
            width=w,
            height=h,
            generation_id=gen_id,
            capture_ntp_ms=int(time.time() * 1000),
            geometry=geom,
            display_id=geom.display_id,
        )

    def _ax_attr(self, ax: Any, elem: Any, attr: str) -> Any:
        try:
            err, val = ax.AXUIElementCopyAttributeValue(elem, attr, None)
            return val if err == 0 else None
        except Exception as exc:
            logger.debug("AXUIElementCopyAttributeValue(%s) failed: %s", attr, exc)
            return None

    def _ax_bounds_to_norm(
        self,
        ax: Any,
        elem: Any,
        layout: Any,
    ) -> Optional[NormRect]:
        pos = _extract_ax_point(ax, self._ax_attr(ax, elem, "AXPosition"))
        sz = _extract_ax_size(ax, self._ax_attr(ax, elem, "AXSize"))
        if pos is None or sz is None or sz[0] <= 0.0 or sz[1] <= 0.0:
            return None
        if layout is None:
            return None
        disp = layout.display_at_global_point(pos[0], pos[1])
        if disp.width_pt <= 0 or disp.height_pt <= 0:
            return None
        nx = ((pos[0] - disp.x) / disp.width_pt) * NORM_SCALE
        ny = ((pos[1] - disp.y) / disp.height_pt) * NORM_SCALE
        nw = (sz[0] / disp.width_pt) * NORM_SCALE
        nh = (sz[1] / disp.height_pt) * NORM_SCALE
        return NormRect(x=nx, y=ny, width=nw, height=nh).clamped()

    def _walk_ax_element(
        self,
        ax: Any,
        elem: Any,
        *,
        pid: int,
        snapshot_id: int,
        layout: Any,
        depth: int,
        max_depth: int,
        max_nodes: int,
        element_timeout_s: float,
        counter: List[int],
        truncated_flag: List[bool],
        dialog_texts: List[str],
        in_dialog: bool,
    ) -> Optional[A11yNode]:
        if counter[0] >= max_nodes:
            truncated_flag[0] = True
            return None
        if depth > max_depth:
            truncated_flag[0] = True
            return None

        t0 = time.monotonic()
        idx = counter[0]
        counter[0] += 1
        ref_id = f"ax-{pid}-s{snapshot_id}-n{idx}"
        self._ax_ref_cache[ref_id] = elem

        role = str(self._ax_attr(ax, elem, "AXRole") or "AXUnknown")
        is_secure = role.strip().lower() in ("axsecuretextfield", "securetextfield")
        is_dialog = role in ("AXSheet", "AXDialog")

        title = self._ax_attr(ax, elem, "AXTitle")
        desc = self._ax_attr(ax, elem, "AXDescription")
        name = str(title or desc or "")

        if is_secure:
            value = ""
        else:
            raw_val = self._ax_attr(ax, elem, "AXValue")
            value = "" if raw_val is None else str(raw_val)

        enabled_raw = self._ax_attr(ax, elem, "AXEnabled")
        enabled = True if enabled_raw is None else bool(enabled_raw)
        focused = bool(self._ax_attr(ax, elem, "AXFocused") or False)
        bounds = self._ax_bounds_to_norm(ax, elem, layout)
        self._ax_ref_identity[ref_id] = {
            "role": role,
            "title": name,
            "bounds": bounds,
            "pid": pid,
            "snapshot": snapshot_id,
        }

        inside_dialog = in_dialog or is_dialog
        if inside_dialog:
            snippet = (name or value).strip()
            if snippet and len(dialog_texts) < 16:
                dialog_texts.append(snippet)

        children_nodes: List[A11yNode] = []
        if (time.monotonic() - t0) > element_timeout_s:
            truncated_flag[0] = True
        elif depth < max_depth and counter[0] < max_nodes:
            raw_children = self._ax_attr(ax, elem, "AXChildren") or ()
            for child in raw_children:
                if counter[0] >= max_nodes:
                    truncated_flag[0] = True
                    break
                if (time.monotonic() - t0) > element_timeout_s * max(1, len(children_nodes) + 1):
                    truncated_flag[0] = True
                    break
                cnode = self._walk_ax_element(
                    ax,
                    child,
                    pid=pid,
                    snapshot_id=snapshot_id,
                    layout=layout,
                    depth=depth + 1,
                    max_depth=max_depth,
                    max_nodes=max_nodes,
                    element_timeout_s=element_timeout_s,
                    counter=counter,
                    truncated_flag=truncated_flag,
                    dialog_texts=dialog_texts,
                    in_dialog=inside_dialog,
                )
                if cnode is not None:
                    children_nodes.append(cnode)

        if is_dialog and dialog_texts and not value:
            value = " | ".join(dialog_texts)

        return A11yNode(
            ref_id=ref_id,
            role=role,
            name=name,
            value=value,
            bounds=bounds,
            enabled=enabled,
            focused=focused,
            secure=is_secure,
            pid=pid,
            children=tuple(children_nodes),
        )

    def snapshot_a11y(
        self,
        pid: Optional[int] = None,
        redact_secrets: bool = True,
        *,
        max_depth: int = AX_MAX_DEPTH,
        max_nodes: int = AX_MAX_NODES,
        element_timeout_s: float = AX_ELEMENT_TIMEOUT_S,
    ) -> A11yTree:
        self._require_darwin()
        ax = _try_ax()
        target_pid = pid
        app_name = ""
        if target_pid is None:
            target_pid, app_name = self.frontmost_app()
        if target_pid is None or ax is None:
            tree = A11yTree(nodes=(), app_name=app_name, pid=target_pid)
            return redact_a11y_tree(tree) if redact_secrets else tree

        self._manual_ax_ledger.enable(target_pid)
        app_ref = ax.AXUIElementCreateApplication(int(target_pid))
        windows = self._ax_attr(ax, app_ref, "AXWindows") or ()

        try:
            layout = self.layout()
        except Exception as exc:
            logger.debug("DisplayLayout unavailable during snapshot_a11y: %s", exc)
            layout = None

        self._ax_snapshot_counter += 1
        snap_id = self._ax_snapshot_counter
        self._ax_ref_cache.clear()
        self._ax_ref_identity.clear()
        nodes: List[A11yNode] = []
        counter = [0]
        truncated_flag = [False]
        dialog_texts: List[str] = []

        for win in windows[:8]:
            if counter[0] >= max_nodes:
                truncated_flag[0] = True
                break
            win_node = self._walk_ax_element(
                ax,
                win,
                pid=int(target_pid),
                snapshot_id=snap_id,
                layout=layout,
                depth=0,
                max_depth=max_depth,
                max_nodes=max_nodes,
                element_timeout_s=element_timeout_s,
                counter=counter,
                truncated_flag=truncated_flag,
                dialog_texts=dialog_texts,
                in_dialog=False,
            )
            if win_node is not None:
                nodes.append(win_node)

        self.last_dialog_text = " | ".join(dialog_texts)
        tree = A11yTree(
            nodes=tuple(nodes),
            app_name=app_name,
            pid=target_pid,
            truncated=truncated_flag[0],
        )
        return redact_a11y_tree(tree) if redact_secrets else tree

    def _rung_ax_press(
        self,
        action: ComputerAction,
        *,
        layout: Optional[Any] = None,
    ) -> ActionResult:
        if not action.target_ref:
            return ActionResult(success=False, message="not_applicable")
        verb = action.verb.strip().lower()
        elem = self._ax_ref_cache.get(action.target_ref)
        if elem is None:
            return ActionResult(
                success=False,
                blocked_reason="stale_ax_ref",
                message=f"stale_ax_ref:missing:{action.target_ref}",
                metadata={"attempted": True, "target_ref": action.target_ref},
            )
        ax = _try_ax()
        if ax is None:
            return ActionResult(
                success=False,
                blocked_reason="ax_unavailable",
                message="ax_unavailable",
                metadata={"attempted": True, "target_ref": action.target_ref},
            )

        # Re-verify live element identity against snapshot metadata before pressing.
        expected = self._ax_ref_identity.get(action.target_ref)
        if expected is not None:
            if (
                action.target_pid is not None
                and expected.get("pid") is not None
                and int(action.target_pid) != int(expected["pid"])
            ):
                return ActionResult(
                    success=False,
                    blocked_reason="stale_ax_ref",
                    message=f"stale_ax_ref:pid_mismatch:{action.target_ref}",
                    metadata={"attempted": True, "target_ref": action.target_ref},
                )
            live_role = self._ax_attr(ax, elem, "AXRole")
            exp_role = expected.get("role", "")
            if live_role is None or (exp_role and str(live_role) != exp_role):
                return ActionResult(
                    success=False,
                    blocked_reason="stale_ax_ref",
                    message=f"stale_ax_ref:role_mismatch:{action.target_ref}",
                    metadata={"attempted": True, "target_ref": action.target_ref},
                )
            live_title = self._ax_attr(ax, elem, "AXTitle")
            live_desc = self._ax_attr(ax, elem, "AXDescription")
            live_name = str(live_title or live_desc or "")
            exp_title = expected.get("title", "")
            if exp_title and live_name != exp_title:
                return ActionResult(
                    success=False,
                    blocked_reason="stale_ax_ref",
                    message=f"stale_ax_ref:title_mismatch:{action.target_ref}",
                    metadata={"attempted": True, "target_ref": action.target_ref},
                )
            exp_bounds = expected.get("bounds")
            if exp_bounds is not None:
                check_layout = layout
                if check_layout is None:
                    try:
                        check_layout = self.layout()
                    except Exception as exc:
                        logger.debug("DisplayLayout unavailable during AX bounds check: %s", exc)
                        check_layout = None
                if check_layout is not None:
                    live_bounds = self._ax_bounds_to_norm(ax, elem, check_layout)
                    if (
                        live_bounds is None
                        or abs(live_bounds.x - exp_bounds.x) > 5.0
                        or abs(live_bounds.y - exp_bounds.y) > 5.0
                        or abs(live_bounds.width - exp_bounds.width) > 5.0
                        or abs(live_bounds.height - exp_bounds.height) > 5.0
                    ):
                        return ActionResult(
                            success=False,
                            blocked_reason="stale_ax_ref",
                            message=f"stale_ax_ref:bounds_mismatch:{action.target_ref}",
                            metadata={"attempted": True, "target_ref": action.target_ref},
                        )

        if verb != "click":
            return ActionResult(success=False, message="not_applicable")

        err = ax.AXUIElementPerformAction(elem, "AXPress")
        return ActionResult(
            success=(err == 0),
            delivered_via="ax_press" if err == 0 else "",
            message=f"AXPress err={err}",
            metadata={"attempted": True, "ax_error": int(err)},
        )

    def _rung_post_to_pid(
        self,
        action: ComputerAction,
        *,
        layout: Optional[Any] = None,
        display_id: Optional[str] = None,
    ) -> ActionResult:
        if action.target_pid is None:
            return ActionResult(success=False, message="not_applicable")
        verb = action.verb.strip().lower()
        if verb not in ("click", "double_click", "right_click"):
            return ActionResult(
                success=False,
                blocked_reason="unsupported_background_verb",
                message=f"unsupported_post_to_pid_verb:{verb}",
                metadata={
                    "attempted": True,
                    "verb": verb,
                    "target_pid": action.target_pid,
                },
            )
        if action.point is None:
            return ActionResult(
                success=False,
                blocked_reason="missing_point",
                message="post_to_pid_missing_point",
                metadata={"attempted": True, "target_pid": action.target_pid},
            )
        quartz = _try_quartz()
        if quartz is None:
            return ActionResult(
                success=False,
                blocked_reason="quartz_unavailable",
                message="quartz_unavailable",
                metadata={"attempted": True, "target_pid": action.target_pid},
            )
        active_layout = layout if layout is not None else self.layout()
        active_display = display_id if display_id is not None else self._extract_display_id(action)
        gx, gy = active_layout.norm_to_global_point(action.point, display_id=active_display)
        src = self._new_event_source(quartz)
        down_t = (
            quartz.kCGEventRightMouseDown
            if verb == "right_click"
            else quartz.kCGEventLeftMouseDown
        )
        up_t = (
            quartz.kCGEventRightMouseUp
            if verb == "right_click"
            else quartz.kCGEventLeftMouseUp
        )
        btn = (
            quartz.kCGMouseButtonRight
            if verb == "right_click"
            else quartz.kCGMouseButtonLeft
        )
        win_num = int(action.metadata.get("window_number", 0))
        clicks = 2 if verb == "double_click" else 1
        click_state_field = getattr(quartz, "kCGMouseEventClickState", None)
        for n in range(1, clicks + 1):
            down = quartz.CGEventCreateMouseEvent(src, down_t, (gx, gy), btn)
            up = quartz.CGEventCreateMouseEvent(src, up_t, (gx, gy), btn)
            for ev in (down, up):
                if click_state_field is not None:
                    quartz.CGEventSetIntegerValueField(ev, click_state_field, n)
                quartz.CGEventSetIntegerValueField(
                    ev, CG_EVENT_FIELD_WINDOW_UNDER_MOUSE, win_num
                )
                quartz.CGEventSetIntegerValueField(
                    ev, CG_EVENT_FIELD_WINDOW_UNDER_MOUSE_SUB, win_num
                )
                quartz.CGEventPostToPid(int(action.target_pid), ev)
        return ActionResult(
            success=True,
            delivered_via="cg_post_to_pid",
            message=f"posted_to_pid:{action.target_pid}:{verb}",
            metadata={"attempted": True},
        )

    def _post_key_chord(
        self,
        quartz: Any,
        src: Any,
        keys: Sequence[str],
    ) -> Tuple[bool, str]:
        """Post a single key or modifier+key chord via CoreGraphics HID tap."""
        tokens: List[str] = []
        for raw in keys:
            for part in str(raw).split("+"):
                cleaned = part.strip().lower()
                if cleaned:
                    tokens.append(cleaned)
        if not tokens:
            return False, "empty_key"

        mod_flags = 0
        mod_keycodes: List[int] = []
        primary_tokens: List[str] = []
        for tok in tokens:
            if tok in _MODIFIER_ALIASES and len(tokens) > 1:
                canonical, mkc = _MODIFIER_ALIASES[tok]
                mod_flags |= _modifier_flag_for_name(quartz, canonical)
                if mkc not in mod_keycodes:
                    mod_keycodes.append(mkc)
            else:
                primary_tokens.append(tok)

        if not primary_tokens:
            # All tokens were modifiers (e.g. pressing a modifier alone).
            primary_tokens = [tokens[-1]]

        primary = primary_tokens[-1]
        keycode = MACOS_KEYCODE_MAP.get(primary)
        if keycode is None:
            return False, f"unknown_key:{primary}"

        try:
            for mkc in mod_keycodes:
                md = quartz.CGEventCreateKeyboardEvent(src, mkc, True)
                quartz.CGEventPost(quartz.kCGHIDEventTap, md)
                self._model_held_modifiers.add(mkc)

            down = quartz.CGEventCreateKeyboardEvent(src, keycode, True)
            up = quartz.CGEventCreateKeyboardEvent(src, keycode, False)
            if mod_flags:
                quartz.CGEventSetFlags(down, mod_flags)
                quartz.CGEventSetFlags(up, mod_flags)
            quartz.CGEventPost(quartz.kCGHIDEventTap, down)
            quartz.CGEventPost(quartz.kCGHIDEventTap, up)
        finally:
            for mkc in reversed(mod_keycodes):
                mu = quartz.CGEventCreateKeyboardEvent(src, mkc, False)
                quartz.CGEventPost(quartz.kCGHIDEventTap, mu)
                self._model_held_modifiers.discard(mkc)

        return True, "+".join(tokens)

    def _verify_app_activated(self, target_app: str) -> Tuple[bool, str]:
        """Briefly poll ``frontmost_app()`` until ``target_app`` activates (skips if unprobeable)."""
        if sys.platform != "darwin" or self._launch_activate_timeout_s <= 0.0:
            return False, ""
        from praisonai.computer.safety import matches_app_name

        deadline = time.monotonic() + self._launch_activate_timeout_s
        last_app = ""
        first_probe = True
        while True:
            try:
                _, fm_name = self.frontmost_app(exclude_self=False)
            except Exception as exc:
                logger.debug("launch activation probe failed: %s", exc)
                return False, last_app
            fm_clean = str(fm_name or "").strip()
            if fm_clean:
                last_app = fm_clean
                if matches_app_name(fm_clean, target_app):
                    return True, fm_clean
            elif first_probe:
                # Frontmost app unavailable (e.g. mocked subprocess with empty stdout); do not stall.
                return False, ""
            first_probe = False
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return False, last_app
            time.sleep(min(self._launch_activate_poll_s, remaining))

    def _rung_hid_tagged(
        self,
        action: ComputerAction,
        *,
        layout: Optional[Any] = None,
        display_id: Optional[str] = None,
    ) -> ActionResult:
        verb = action.verb.strip().lower()
        active_display = display_id if display_id is not None else self._extract_display_id(action)

        # Verbs that do not require CoreGraphics Quartz.
        if verb == "wait":
            delay_s = min(60.0, max(0.0, float(action.duration_ms or 500) / 1000.0))
            if delay_s > 0:
                time.sleep(delay_s)
            return ActionResult(
                success=True,
                delivered_via="cg_hid_tagged",
                message=f"hid:wait:{int(round(delay_s * 1000))}ms",
                metadata={"attempted": True},
            )

        if verb == "launch":
            target_app = (action.app_name or action.text or "").strip()
            if not target_app:
                return ActionResult(success=False, message="missing_app_name")
            low_target = target_app.lower()
            if (
                bool(action.metadata.get("is_url"))
                or "://" in target_app
                or low_target.startswith(
                    ("mailto:", "javascript:", "file:", "ssh:", "tel:", "data:", "http:", "https:")
                )
            ):
                return ActionResult(
                    success=False,
                    blocked_reason="url_launch_unsupported",
                    message=f"url_launch_unsupported:{target_app}",
                    metadata={"attempted": False},
                )
            ok = False
            returncode: Optional[int] = None
            method = "open"
            try:
                proc = subprocess.run(
                    ["open", "-a", target_app],
                    capture_output=True,
                    timeout=5.0,
                )
                returncode = proc.returncode
                ok = proc.returncode == 0
            except (OSError, subprocess.SubprocessError) as exc:
                logger.debug("open command failed for %r: %s", target_app, exc)
                ok = False

            if not ok:
                appkit = _try_appkit()
                if appkit is not None:
                    method = "launch"
                    ok = bool(
                        appkit.NSWorkspace.sharedWorkspace().launchApplication_(target_app)
                    )

            meta: Dict[str, Any] = {"attempted": True}
            if returncode is not None:
                meta["returncode"] = returncode
            if ok:
                activated, active_app = self._verify_app_activated(target_app)
                meta["activated"] = activated
                if active_app:
                    meta["frontmost_app"] = active_app
            return ActionResult(
                success=ok,
                delivered_via="cg_hid_tagged" if ok else "",
                message=f"{method}:{target_app}",
                metadata=meta,
            )

        self._require_darwin()
        quartz = _try_quartz()
        if quartz is None:
            raise RuntimeError(
                "macOS HID input requires PyObjC Quartz. "
                "Install with: pip install 'praisonai[computer-macos]'"
            )
        src = self._new_event_source(quartz)

        if verb in ("click", "double_click", "right_click", "move") and action.point is not None:
            active_layout = layout if layout is not None else self.layout()
            gx, gy = active_layout.norm_to_global_point(action.point, display_id=active_display)
            if verb == "move":
                ev = quartz.CGEventCreateMouseEvent(
                    src, quartz.kCGEventMouseMoved, (gx, gy), quartz.kCGMouseButtonLeft
                )
                quartz.CGEventPost(quartz.kCGHIDEventTap, ev)
            else:
                down_t = (
                    quartz.kCGEventRightMouseDown
                    if verb == "right_click"
                    else quartz.kCGEventLeftMouseDown
                )
                up_t = (
                    quartz.kCGEventRightMouseUp
                    if verb == "right_click"
                    else quartz.kCGEventLeftMouseUp
                )
                btn = (
                    quartz.kCGMouseButtonRight
                    if verb == "right_click"
                    else quartz.kCGMouseButtonLeft
                )
                # Pre-move pointer to target so hover states & hit-targets settle before mousedown.
                mv_ev = quartz.CGEventCreateMouseEvent(
                    src, quartz.kCGEventMouseMoved, (gx, gy), quartz.kCGMouseButtonLeft
                )
                quartz.CGEventPost(quartz.kCGHIDEventTap, mv_ev)
                if self._click_pre_move_settle_s > 0.0:
                    time.sleep(self._click_pre_move_settle_s)

                clicks = 2 if verb == "double_click" else 1
                for n in range(1, clicks + 1):
                    if n > 1 and self._double_click_gap_s > 0.0:
                        time.sleep(self._double_click_gap_s)
                    d_ev = quartz.CGEventCreateMouseEvent(src, down_t, (gx, gy), btn)
                    u_ev = quartz.CGEventCreateMouseEvent(src, up_t, (gx, gy), btn)
                    quartz.CGEventSetIntegerValueField(
                        d_ev, quartz.kCGMouseEventClickState, n
                    )
                    quartz.CGEventSetIntegerValueField(
                        u_ev, quartz.kCGMouseEventClickState, n
                    )
                    quartz.CGEventPost(quartz.kCGHIDEventTap, d_ev)
                    if self._click_hold_dwell_s > 0.0:
                        time.sleep(self._click_hold_dwell_s)
                    quartz.CGEventPost(quartz.kCGHIDEventTap, u_ev)
            return ActionResult(
                success=True,
                delivered_via="cg_hid_tagged",
                message=f"hid:{verb}",
                metadata={"attempted": True},
            )

        if verb == "drag" and action.point is not None and action.end_point is not None:
            active_layout = layout if layout is not None else self.layout()
            sx, sy = active_layout.norm_to_global_point(action.point, display_id=active_display)
            ex, ey = active_layout.norm_to_global_point(action.end_point, display_id=active_display)
            # Validate steps BEFORE posting kCGEventLeftMouseDown so button never sticks down.
            try:
                raw_steps = action.metadata.get("steps", 8)
                if isinstance(raw_steps, bool):
                    raise ValueError("steps cannot be bool")
                steps = max(2, min(20, int(raw_steps)))
            except (TypeError, ValueError) as exc:
                return ActionResult(
                    success=False,
                    blocked_reason="invalid_drag_steps",
                    message=f"invalid_drag_steps:{exc}",
                    metadata={"attempted": False},
                )
            down = quartz.CGEventCreateMouseEvent(
                src, quartz.kCGEventLeftMouseDown, (sx, sy), quartz.kCGMouseButtonLeft
            )
            quartz.CGEventPost(quartz.kCGHIDEventTap, down)
            last_x, last_y = sx, sy
            try:
                for i in range(1, steps + 1):
                    t = i / float(steps)
                    ix = sx + (ex - sx) * t
                    iy = sy + (ey - sy) * t
                    drag_ev = quartz.CGEventCreateMouseEvent(
                        src, quartz.kCGEventLeftMouseDragged, (ix, iy), quartz.kCGMouseButtonLeft
                    )
                    quartz.CGEventPost(quartz.kCGHIDEventTap, drag_ev)
                    last_x, last_y = ix, iy
            finally:
                up = quartz.CGEventCreateMouseEvent(
                    src, quartz.kCGEventLeftMouseUp, (last_x, last_y), quartz.kCGMouseButtonLeft
                )
                quartz.CGEventPost(quartz.kCGHIDEventTap, up)
            return ActionResult(
                success=True,
                delivered_via="cg_hid_tagged",
                message="hid:drag",
                metadata={"attempted": True, "steps": steps},
            )

        if verb == "scroll":
            if action.point is not None:
                active_layout = layout if layout is not None else self.layout()
                gx, gy = active_layout.norm_to_global_point(action.point, display_id=active_display)
                mv = quartz.CGEventCreateMouseEvent(
                    src, quartz.kCGEventMouseMoved, (gx, gy), quartz.kCGMouseButtonLeft
                )
                quartz.CGEventPost(quartz.kCGHIDEventTap, mv)
            unit = getattr(quartz, "kCGScrollEventUnitLine", 1)
            scroll_ev = quartz.CGEventCreateScrollWheelEvent(
                src, unit, 2, int(action.delta_y), int(action.delta_x)
            )
            quartz.CGEventPost(quartz.kCGHIDEventTap, scroll_ev)
            return ActionResult(
                success=True,
                delivered_via="cg_hid_tagged",
                message=f"hid:scroll:({action.delta_x},{action.delta_y})",
                metadata={"attempted": True},
            )

        if verb in ("type", "paste") and action.text:
            paste_res = self.paste_text_preserving_clipboard(action.text)
            return ActionResult(
                success=paste_res.success,
                delivered_via="cg_hid_tagged" if paste_res.pasted else "",
                message=f"hid:paste:{paste_res.reason or 'ok'}",
                metadata={
                    "attempted": True,
                    "restored": paste_res.restored,
                    "sentinel": paste_res.sentinel,
                },
            )

        if verb == "press":
            keys = action.keys if action.keys else ((action.key,) if action.key else ())
            ok, label = self._post_key_chord(quartz, src, keys)
            return ActionResult(
                success=ok,
                delivered_via="cg_hid_tagged" if ok else "",
                message=f"hid:press:{label}",
                metadata={"attempted": ok},
            )

        if verb == "hotkey":
            keys = action.keys if action.keys else ((action.key,) if action.key else ())
            ok, label = self._post_key_chord(quartz, src, keys)
            return ActionResult(
                success=ok,
                delivered_via="cg_hid_tagged" if ok else "",
                message=f"hid:hotkey:{label}",
                metadata={"attempted": ok},
            )

        if verb in ("key_down", "key_up") and action.key:
            key_norm = action.key.strip().lower()
            keycode = MACOS_KEYCODE_MAP.get(key_norm)
            if keycode is None:
                return ActionResult(success=False, message=f"unknown_key:{action.key}")
            is_down = verb == "key_down"
            ev = quartz.CGEventCreateKeyboardEvent(src, keycode, is_down)
            quartz.CGEventPost(quartz.kCGHIDEventTap, ev)
            if keycode in MACOS_MODIFIER_KEYCODES:
                if is_down:
                    self._model_held_modifiers.add(keycode)
                else:
                    self._model_held_modifiers.discard(keycode)
            return ActionResult(
                success=True,
                delivered_via="cg_hid_tagged",
                message=f"hid:{verb}:{key_norm}",
                metadata={"attempted": True},
            )

        if verb == "spotlight":
            ok, _ = self._post_key_chord(quartz, src, ("cmd", "space"))
            if ok and action.text:
                time.sleep(0.05)
                self.paste_text_preserving_clipboard(action.text)
            return ActionResult(
                success=ok,
                delivered_via="cg_hid_tagged" if ok else "",
                message="hid:spotlight",
                metadata={"attempted": ok},
            )

        return ActionResult(success=False, message=f"unsupported_verb:{verb}")

    def paste_text_preserving_clipboard(self, text: str) -> PasteResult:
        """Paste ``text`` via ``UUIDPasteGuard`` without clobbering concurrent user copies."""
        quartz = _try_quartz()
        appkit = _try_appkit()
        if quartz is None:
            self._require_darwin()
            raise RuntimeError("macOS paste requires PyObjC Quartz")

        guard = self._paste_guard
        if guard is None:
            if appkit is None:
                raise RuntimeError("macOS paste requires PyObjC AppKit")
            guard = UUIDPasteGuard(backend=MacOSPasteboardBackend(appkit=appkit))
            self._paste_guard = guard

        def _send_cmd_v() -> None:
            src = self._new_event_source(quartz)
            # Virtual keycode 9 = 'v' on macOS ANSI layout.
            down = quartz.CGEventCreateKeyboardEvent(src, 9, True)
            up = quartz.CGEventCreateKeyboardEvent(src, 9, False)
            quartz.CGEventSetFlags(down, quartz.kCGEventFlagMaskCommand)
            quartz.CGEventSetFlags(up, quartz.kCGEventFlagMaskCommand)
            quartz.CGEventPost(quartz.kCGHIDEventTap, down)
            quartz.CGEventPost(quartz.kCGHIDEventTap, up)

        return guard.paste(text, _send_cmd_v)

    def execute_action(self, action: ComputerAction) -> ActionResult:
        if not self.fence.validate(action.generation_id):
            return ActionResult(
                success=False,
                stale_fence=True,
                blocked_reason="stale_fence",
                message="stale_generation_id",
            )
        display_id = self._extract_display_id(action)
        validated_layout: Optional[Any] = None
        needs_layout = (
            action.generation_id is not None
            or action.point is not None
            or action.end_point is not None
            or display_id is not None
        )
        if needs_layout:
            current_layout = self.layout()
            with self._layout_lock:
                captured = (
                    self._generation_layouts.get(int(action.generation_id))
                    if action.generation_id is not None
                    else None
                )
                layout_changed = (
                    (captured is not None and current_layout.displays != captured.displays)
                    or (
                        self._last_layout_signature is not None
                        and current_layout.displays != self._last_layout_signature
                    )
                )
                if layout_changed:
                    self.fence.advance()
                self._last_layout_signature = current_layout.displays
                self._generation_layouts[self.fence.current_generation] = current_layout
                if len(self._generation_layouts) > 16:
                    for old_gen in sorted(self._generation_layouts)[:-16]:
                        self._generation_layouts.pop(old_gen, None)
            if not self.fence.validate(action.generation_id):
                return ActionResult(
                    success=False,
                    stale_fence=True,
                    blocked_reason="stale_fence",
                    message="display_layout_changed",
                )
            if display_id is not None:
                try:
                    current_layout.get_display(display_id)
                except KeyError:
                    return ActionResult(
                        success=False,
                        stale_fence=True,
                        blocked_reason="stale_fence",
                        message=f"unknown_display:{display_id}",
                    )
            validated_layout = current_layout

        return self.actionability.execute_monotonic_chain(
            (
                ("ax_press", lambda: self._rung_ax_press(action, layout=validated_layout)),
                (
                    "cg_post_to_pid",
                    lambda: self._rung_post_to_pid(
                        action, layout=validated_layout, display_id=display_id
                    ),
                ),
                (
                    "cg_hid_tagged",
                    lambda: self._rung_hid_tagged(
                        action, layout=validated_layout, display_id=display_id
                    ),
                ),
            )
        )

    def release_model_held_modifiers(self) -> None:
        """Release only modifier keycodes currently held by synthetic actions."""
        if not self._model_held_modifiers:
            return
        held = list(self._model_held_modifiers)
        self._model_held_modifiers.clear()
        quartz = _try_quartz()
        if quartz is None:
            return
        src = self._new_event_source(quartz)
        for keycode in held:
            ev = quartz.CGEventCreateKeyboardEvent(src, keycode, False)
            quartz.CGEventPost(quartz.kCGHIDEventTap, ev)

    def release_all_modifiers(self) -> None:
        """Unconditionally release all 8 macOS modifier keycodes."""
        self._model_held_modifiers.clear()
        quartz = _try_quartz()
        if quartz is None:
            return
        src = self._new_event_source(quartz)
        for keycode in MACOS_MODIFIER_KEYCODES:
            ev = quartz.CGEventCreateKeyboardEvent(src, keycode, False)
            quartz.CGEventPost(quartz.kCGHIDEventTap, ev)

    def _query_frontmost_raw(self) -> Tuple[Optional[int], str, str]:
        """Return ``(pid, app_name, bundle_id)`` via AppKit or ``osascript`` fallback."""
        appkit = _try_appkit()
        if appkit is not None:
            app = appkit.NSWorkspace.sharedWorkspace().frontmostApplication()
            if app is None:
                return (None, "", "")
            bundle_fn = getattr(app, "bundleIdentifier", None)
            bundle = str(bundle_fn() or "") if callable(bundle_fn) else ""
            return (int(app.processIdentifier()), str(app.localizedName() or ""), bundle)

        try:
            proc = subprocess.run(
                [
                    "osascript",
                    "-e",
                    'tell application "System Events" to get {unix id, name, bundle identifier} '
                    "of first application process whose frontmost is true",
                ],
                capture_output=True,
                text=True,
                timeout=2.0,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                parts = [p.strip() for p in proc.stdout.strip().split(",", 2)]
                pid_val = int(parts[0]) if parts and parts[0].isdigit() else None
                name_val = parts[1] if len(parts) > 1 else ""
                bundle_val = parts[2] if len(parts) > 2 and parts[2] != "missing value" else ""
                return (pid_val, name_val, bundle_val)
        except Exception as exc:
            logger.debug("osascript frontmost_app fallback failed: %s", exc)
        return (None, "", "")

    def frontmost_app(self, *, exclude_self: bool = False) -> Tuple[Optional[int], str]:
        self._require_darwin()
        pid, name, bundle_id = self._query_frontmost_raw()
        self.app_history.record(pid, name, bundle_id=bundle_id)
        if exclude_self and self.app_history.is_self_app(pid, name, bundle_id):
            return self.app_history.most_recent() or (None, "")
        return (pid, name)

    def window_at(
        self,
        point: NormPoint,
        display_id: Optional[str] = None,
    ) -> Tuple[Optional[int], str]:
        self._require_darwin()
        quartz = _try_quartz()
        if quartz is None:
            return self.frontmost_app()
        gx, gy = self.layout().norm_to_global_point(point, display_id=display_id)
        opts = (
            quartz.kCGWindowListOptionOnScreenOnly
            | quartz.kCGWindowListExcludeDesktopElements
        )
        windows = quartz.CGWindowListCopyWindowInfo(opts, quartz.kCGNullWindowID) or ()
        for win in windows:
            b = win.get("kCGWindowBounds") or {}
            wx, wy = float(b.get("X", 0)), float(b.get("Y", 0))
            ww, wh = float(b.get("Width", 0)), float(b.get("Height", 0))
            if wx <= gx <= wx + ww and wy <= gy <= wy + wh:
                return (
                    int(win.get("kCGWindowOwnerPID", 0)) or None,
                    str(win.get("kCGWindowOwnerName", "")),
                )
        return self.frontmost_app()

    def is_secure_input_active(self) -> bool:
        try:
            import ctypes

            carbon = ctypes.CDLL(
                "/System/Library/Frameworks/Carbon.framework/Carbon"
            )
            carbon.IsSecureEventInputEnabled.restype = ctypes.c_bool
            return bool(carbon.IsSecureEventInputEnabled())
        except Exception as exc:
            logger.debug("Carbon IsSecureEventInputEnabled probe failed: %s", exc)
            return False

    def close(self) -> None:
        self.release_model_held_modifiers()
        self._manual_ax_ledger.close()
        super().close()


__all__ = [
    "MACOS_MODIFIER_KEYCODES",
    "MACOS_KEYCODE_MAP",
    "CG_EVENT_FIELD_WINDOW_UNDER_MOUSE",
    "CG_EVENT_FIELD_WINDOW_UNDER_MOUSE_SUB",
    "SENTINEL_PASTEBOARD_TYPE",
    "NSPB_TRANSIENT_TYPE",
    "AX_MAX_DEPTH",
    "AX_MAX_NODES",
    "AX_ELEMENT_TIMEOUT_S",
    "AXDiffResult",
    "AXDiffEngine",
    "ManualAccessibilityLedger",
    "enable_manual_accessibility",
    "MacOSComputerDriver",
]
