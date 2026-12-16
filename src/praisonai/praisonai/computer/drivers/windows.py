"""Windows ComputerDriverProtocol implementation with lazy ctypes/GDI/UIA imports.

Features:
- RAII ``PerMonitorDpiContext`` (``DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2``).
- Background ``PostMessageW`` rung verifying ``(pid, process_start_time)`` to
  prevent PID-reuse targeting bugs.
- Foreground ``SendInput`` rung building real ``ctypes`` ``INPUT`` /
  ``MOUSEINPUT`` / ``KEYBDINPUT`` arrays using ``MOUSEEVENTF_VIRTUALDESK``
  normalization, ``dwExtraInfo`` event-tag tracking, UTF-16 ``KEYEVENTF_UNICODE``
  encoding, and UIPI (``ERROR_ACCESS_DENIED`` == 5) detection.
- ``WindowFromPoint`` + ``GetAncestor(GA_ROOT)`` window hit-testing.
- GDI ``BitBlt`` / ``GetDIBits`` screen capture with lazy ``mss`` fallback.
- Unconditional Windows modifier release across virtual-key codes.
"""

from __future__ import annotations

import ctypes
import logging
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from praisonaiagents.computer.protocols import (
    A11yTree,
    ActionResult,
    ComputerAction,
    DisplayGeometry,
    FrameEnvelope,
    NormPoint,
)
from praisonai.computer.actionability import ActionabilityGate
from praisonai.computer.drivers.base import BaseComputerDriver
from praisonai.computer.preemption import DEFAULT_SYNTHETIC_EVENT_TAG
from praisonai.computer.privacy import redact_a11y_tree

logger = logging.getLogger(__name__)

DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2: int = -4
INPUT_MOUSE: int = 0
INPUT_KEYBOARD: int = 1
INPUT_HARDWARE: int = 2
MOUSEEVENTF_MOVE: int = 0x0001
MOUSEEVENTF_LEFTDOWN: int = 0x0002
MOUSEEVENTF_LEFTUP: int = 0x0004
MOUSEEVENTF_RIGHTDOWN: int = 0x0008
MOUSEEVENTF_RIGHTUP: int = 0x0010
MOUSEEVENTF_WHEEL: int = 0x0800
MOUSEEVENTF_HWHEEL: int = 0x1000
MOUSEEVENTF_VIRTUALDESK: int = 0x4000
MOUSEEVENTF_ABSOLUTE: int = 0x8000
WHEEL_DELTA: int = 120
LLMHF_INJECTED: int = 0x00000001
KEYEVENTF_KEYUP: int = 0x0002
KEYEVENTF_UNICODE: int = 0x0004
ERROR_ACCESS_DENIED: int = 5
WM_LBUTTONDOWN: int = 0x0201
WM_LBUTTONUP: int = 0x0202
WM_RBUTTONDOWN: int = 0x0204
WM_RBUTTONUP: int = 0x0205
GA_ROOT: int = 2
SRCCOPY: int = 0x00CC0020
DIB_RGB_COLORS: int = 0
BI_RGB: int = 0

# Shift, Ctrl, Alt, L/R Shift, L/R Ctrl, L/R Alt, L/R Win
WINDOWS_MODIFIER_VKS: Tuple[int, ...] = (
    0x10,
    0x11,
    0x12,
    0xA0,
    0xA1,
    0xA2,
    0xA3,
    0xA4,
    0xA5,
    0x5B,
    0x5C,
)

# Virtual-Key codes for press / hotkey verbs.
WINDOWS_VK_MAP: Dict[str, int] = {
    "backspace": 0x08, "delete": 0x2E, "forwarddelete": 0x2E,
    "tab": 0x09, "return": 0x0D, "enter": 0x0D,
    "shift": 0x10, "ctrl": 0x11, "control": 0x11,
    "alt": 0x12, "option": 0x12, "opt": 0x12,
    "escape": 0x1B, "esc": 0x1B, "space": 0x20,
    "pageup": 0x21, "pagedown": 0x22, "end": 0x23, "home": 0x24,
    "left": 0x25, "up": 0x26, "right": 0x27, "down": 0x28,
    "win": 0x5B, "super": 0x5B, "meta": 0x5B, "cmd": 0x5B, "command": 0x5B,
    "f1": 0x70, "f2": 0x71, "f3": 0x72, "f4": 0x73,
    "f5": 0x74, "f6": 0x75, "f7": 0x76, "f8": 0x77,
    "f9": 0x78, "f10": 0x79, "f11": 0x7A, "f12": 0x7B,
    ";": 0xBA, "=": 0xBB, ",": 0xBC, "-": 0xBD, ".": 0xBE, "/": 0xBF,
    "`": 0xC0, "[": 0xDB, "\\": 0xDC, "]": 0xDD, "'": 0xDE,
}
for _ch in "abcdefghijklmnopqrstuvwxyz":
    WINDOWS_VK_MAP[_ch] = ord(_ch.upper())
for _d in "0123456789":
    WINDOWS_VK_MAP[_d] = ord(_d)

_ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32


class POINT(ctypes.Structure):
    """Win32 ``POINT`` structure."""

    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


class MOUSEINPUT(ctypes.Structure):
    """Win32 ``MOUSEINPUT`` structure for ``SendInput``."""

    _fields_ = [
        ("dx", ctypes.c_long),
        ("dy", ctypes.c_long),
        ("mouseData", ctypes.c_uint32),
        ("dwFlags", ctypes.c_uint32),
        ("time", ctypes.c_uint32),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class KEYBDINPUT(ctypes.Structure):
    """Win32 ``KEYBDINPUT`` structure for ``SendInput``."""

    _fields_ = [
        ("wVk", ctypes.c_uint16),
        ("wScan", ctypes.c_uint16),
        ("dwFlags", ctypes.c_uint32),
        ("time", ctypes.c_uint32),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class HARDWAREINPUT(ctypes.Structure):
    """Win32 ``HARDWAREINPUT`` structure for ``SendInput``."""

    _fields_ = [
        ("uMsg", ctypes.c_uint32),
        ("wParamL", ctypes.c_uint16),
        ("wParamH", ctypes.c_uint16),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", MOUSEINPUT),
        ("ki", KEYBDINPUT),
        ("hi", HARDWAREINPUT),
    ]


class INPUT(ctypes.Structure):
    """Win32 ``INPUT`` tagged union for ``user32.SendInput``."""

    _anonymous_ = ("_u",)
    _fields_ = [
        ("type", ctypes.c_uint32),
        ("_u", _INPUT_UNION),
    ]


class BITMAPINFOHEADER(ctypes.Structure):
    """Win32 ``BITMAPINFOHEADER`` for ``gdi32.GetDIBits``."""

    _fields_ = [
        ("biSize", ctypes.c_uint32),
        ("biWidth", ctypes.c_int32),
        ("biHeight", ctypes.c_int32),
        ("biPlanes", ctypes.c_uint16),
        ("biBitCount", ctypes.c_uint16),
        ("biCompression", ctypes.c_uint32),
        ("biSizeImage", ctypes.c_uint32),
        ("biXPelsPerMeter", ctypes.c_int32),
        ("biYPelsPerMeter", ctypes.c_int32),
        ("biClrUsed", ctypes.c_uint32),
        ("biClrImportant", ctypes.c_uint32),
    ]


def _require_windows() -> Any:
    """Lazily load ctypes.windll on Windows."""
    if sys.platform != "win32":
        raise RuntimeError(
            "WindowsComputerDriver requires Windows (win32). "
            "Install computer extras with: pip install 'praisonai[computer]'"
        )
    return ctypes


def encode_utf16_code_units(text: str) -> List[int]:
    """Encode ``text`` into UTF-16LE 16-bit code units (handles surrogate pairs)."""
    raw = text.encode("utf-16-le")
    return [int.from_bytes(raw[i : i + 2], "little") for i in range(0, len(raw), 2)]


def virtual_desktop_coords(
    x: float,
    y: float,
    vx: float,
    vy: float,
    vw: float,
    vh: float,
) -> Tuple[int, int]:
    """Normalize desktop coordinates to ``SendInput`` ``MOUSEEVENTF_VIRTUALDESK`` ``[0, 65535]``."""
    nx = int(round(((x - vx) / vw) * 65535.0)) if vw > 0 else 0
    ny = int(round(((y - vy) / vh) * 65535.0)) if vh > 0 else 0
    return (max(0, min(65535, nx)), max(0, min(65535, ny)))


def _make_mouse_input(
    dx: int = 0,
    dy: int = 0,
    flags: int = 0,
    mouse_data: int = 0,
    extra_info: int = 0,
) -> INPUT:
    inp = INPUT()
    inp.type = INPUT_MOUSE
    inp.mi = MOUSEINPUT(
        dx=int(dx),
        dy=int(dy),
        mouseData=int(mouse_data) & 0xFFFFFFFF,
        dwFlags=int(flags),
        time=0,
        dwExtraInfo=int(extra_info),
    )
    return inp


def _make_keybd_input(
    vk: int = 0,
    scan: int = 0,
    flags: int = 0,
    extra_info: int = 0,
) -> INPUT:
    inp = INPUT()
    inp.type = INPUT_KEYBOARD
    inp.ki = KEYBDINPUT(
        wVk=int(vk),
        wScan=int(scan),
        dwFlags=int(flags),
        time=0,
        dwExtraInfo=int(extra_info),
    )
    return inp


class PerMonitorDpiContext:
    """RAII guard entering ``PER_MONITOR_AWARE_V2`` thread DPI awareness on Windows."""

    def __init__(self, user32: Any = None) -> None:
        self._user32 = user32
        self._previous: Any = None
        self.active: bool = False

    def __enter__(self) -> "PerMonitorDpiContext":
        user32 = self._user32
        if user32 is None and sys.platform == "win32":
            user32 = ctypes.windll.user32
        if user32 is not None and hasattr(user32, "SetThreadDpiAwarenessContext"):
            self._previous = user32.SetThreadDpiAwarenessContext(
                DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2
            )
            self._user32 = user32
            self.active = True
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if (
            self.active
            and self._user32 is not None
            and self._previous is not None
            and hasattr(self._user32, "SetThreadDpiAwarenessContext")
        ):
            self._user32.SetThreadDpiAwarenessContext(self._previous)
        self.active = False


class WindowsComputerDriver(BaseComputerDriver):
    """Windows ComputerDriverProtocol backed by Win32/GDI/UIA with lazy imports."""

    def __init__(
        self,
        *,
        event_tag: int = DEFAULT_SYNTHETIC_EVENT_TAG,
        actionability: Optional[ActionabilityGate] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.event_tag = int(event_tag)
        self.actionability = actionability or ActionabilityGate()
        self._generation_layouts: Dict[int, Any] = {}
        self._last_layout_signature: Optional[Tuple[DisplayGeometry, ...]] = None
        self._layout_lock = threading.Lock()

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

    def list_displays(self) -> List[DisplayGeometry]:
        ct = _require_windows()
        with PerMonitorDpiContext(user32=ct.windll.user32):
            user32 = ct.windll.user32
            w = int(user32.GetSystemMetrics(0))
            h = int(user32.GetSystemMetrics(1))
            dpi = int(user32.GetDpiForSystem()) if hasattr(user32, "GetDpiForSystem") else 96
            scale = dpi / 96.0 if dpi > 0 else 1.0
            displays = [
                DisplayGeometry(
                    display_id="display-0",
                    x=0.0,
                    y=0.0,
                    width_pt=w / scale,
                    height_pt=h / scale,
                    width_px=w,
                    height_px=h,
                    scale_factor=scale,
                    is_primary=True,
                )
            ]
            self._record_displays_for_fence(displays)
            return displays

    def _capture_via_gdi(
        self,
        ct: Any,
        geom: DisplayGeometry,
        *,
        generation_id: Optional[int] = None,
    ) -> FrameEnvelope:
        """Capture display via Win32 GDI ``BitBlt`` + ``GetDIBits`` (32-bit BGRA)."""
        user32 = ct.windll.user32
        gdi32 = ct.windll.gdi32
        w = int(geom.width_px)
        h = int(geom.height_px)
        src_x = int(round(geom.x * geom.scale_factor))
        src_y = int(round(geom.y * geom.scale_factor))

        hdc_screen = user32.GetDC(0)
        if not hdc_screen:
            raise RuntimeError("GetDC(0) returned NULL")
        hdc_mem = None
        hbmp = None
        old_obj = None
        try:
            hdc_mem = gdi32.CreateCompatibleDC(hdc_screen)
            if not hdc_mem:
                raise RuntimeError("CreateCompatibleDC failed")
            hbmp = gdi32.CreateCompatibleBitmap(hdc_screen, w, h)
            if not hbmp:
                raise RuntimeError("CreateCompatibleBitmap failed")
            old_obj = gdi32.SelectObject(hdc_mem, hbmp)
            if not gdi32.BitBlt(hdc_mem, 0, 0, w, h, hdc_screen, src_x, src_y, SRCCOPY):
                raise RuntimeError("GDI BitBlt failed")
            # Win32 GetDIBits requires the bitmap to be deselected from the DC first.
            if old_obj:
                gdi32.SelectObject(hdc_mem, old_obj)
                old_obj = None

            bmi = BITMAPINFOHEADER()
            bmi.biSize = ctypes.sizeof(BITMAPINFOHEADER)
            bmi.biWidth = w
            bmi.biHeight = -h  # Top-down DIB
            bmi.biPlanes = 1
            bmi.biBitCount = 32
            bmi.biCompression = BI_RGB

            buf = ctypes.create_string_buffer(w * h * 4)
            lines = gdi32.GetDIBits(
                hdc_mem, hbmp, 0, h, buf, ctypes.byref(bmi), DIB_RGB_COLORS
            )
            if int(lines) != h:
                raise RuntimeError(
                    f"GDI GetDIBits failed (expected {h} scanlines, got {lines})"
                )
            raw_bytes = buf.raw
        finally:
            if old_obj and hdc_mem:
                gdi32.SelectObject(hdc_mem, old_obj)
            if hbmp:
                gdi32.DeleteObject(hbmp)
            if hdc_mem:
                gdi32.DeleteDC(hdc_mem)
            user32.ReleaseDC(0, hdc_screen)

        return FrameEnvelope(
            image_bytes=raw_bytes,
            mime_type="image/x-raw-bgra",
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

    def _capture_via_mss(
        self,
        geom: DisplayGeometry,
        *,
        generation_id: Optional[int] = None,
    ) -> FrameEnvelope:
        """Lazy optional ``mss`` screen-capture fallback."""
        import mss  # type: ignore[import-not-found]

        with mss.mss() as sct:
            region = {
                "left": int(round(geom.x)),
                "top": int(round(geom.y)),
                "width": int(geom.width_px),
                "height": int(geom.height_px),
            }
            shot = sct.grab(region)
            return FrameEnvelope(
                image_bytes=bytes(shot.bgra),
                mime_type="image/x-raw-bgra",
                width=int(shot.width),
                height=int(shot.height),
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
                f"WindowsComputerDriver cannot enforce app_scope={scoped!r} on full-display capture; failing closed."
            )
        ct = _require_windows()
        layout = self._sync_layout_fence()
        gen_id = self.fence.current_generation
        geom = layout.get_display(display_id)
        try:
            return self._capture_via_gdi(ct, geom, generation_id=gen_id)
        except Exception as gdi_exc:
            logger.debug("Win32 GDI capture failed, attempting mss fallback: %s", gdi_exc)
            try:
                return self._capture_via_mss(geom, generation_id=gen_id)
            except ImportError as imp_exc:
                raise RuntimeError(
                    f"Windows GDI capture failed ({gdi_exc}) and optional 'mss' is not installed."
                ) from imp_exc

    def snapshot_a11y(
        self,
        pid: Optional[int] = None,
        redact_secrets: bool = True,
    ) -> A11yTree:
        _require_windows()
        _, app_name = self.frontmost_app()
        tree = A11yTree(nodes=(), app_name=app_name, pid=pid)
        return redact_a11y_tree(tree) if redact_secrets else tree

    def _verify_pid_start_time(
        self, pid: int, expected_start_time: Optional[int]
    ) -> bool:
        """Confirm ``pid`` still matches ``expected_start_time`` before PostMessageW."""
        if expected_start_time is None:
            return True
        ct = _require_windows()
        kernel32 = ct.windll.kernel32
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return False
        try:
            c_time = ctypes.c_uint64()
            e_time = ctypes.c_uint64()
            k_time = ctypes.c_uint64()
            u_time = ctypes.c_uint64()
            ok = kernel32.GetProcessTimes(
                handle,
                ctypes.byref(c_time),
                ctypes.byref(e_time),
                ctypes.byref(k_time),
                ctypes.byref(u_time),
            )
            return bool(ok) and int(c_time.value) == int(expected_start_time)
        finally:
            kernel32.CloseHandle(handle)

    def _rung_post_message(
        self,
        action: ComputerAction,
        *,
        layout: Optional[Any] = None,
        display_id: Optional[str] = None,
    ) -> ActionResult:
        hwnd = action.metadata.get("hwnd")
        if action.target_pid is None and hwnd is None:
            return ActionResult(success=False, message="not_applicable")
        verb = action.verb.strip().lower()
        if verb not in ("click", "double_click", "right_click"):
            return ActionResult(
                success=False,
                blocked_reason="unsupported_background_verb",
                message=f"unsupported_post_message_verb:{verb}",
                metadata={
                    "attempted": True,
                    "verb": verb,
                    "target_pid": action.target_pid,
                },
            )
        if action.target_pid is None or hwnd is None or action.point is None:
            return ActionResult(
                success=False,
                blocked_reason="incomplete_background_target",
                message="post_message_missing_target_fields",
                metadata={"attempted": True, "target_pid": action.target_pid},
            )
        ct = _require_windows()
        user32 = ct.windll.user32
        hwnd_int = int(hwnd)

        owner_pid = ctypes.c_ulong(0)
        tid = user32.GetWindowThreadProcessId(hwnd_int, ctypes.byref(owner_pid))
        if not tid or int(owner_pid.value) != int(action.target_pid):
            return ActionResult(
                success=False,
                blocked_reason="hwnd_pid_mismatch",
                message=(
                    f"HWND {hwnd_int} owned by pid={int(owner_pid.value)}, "
                    f"expected {action.target_pid}"
                ),
                metadata={
                    "attempted": True,
                    "owner_pid": int(owner_pid.value),
                    "target_pid": int(action.target_pid),
                },
            )

        expected_start = action.metadata.get("process_start_time")
        if not self._verify_pid_start_time(action.target_pid, expected_start):
            return ActionResult(
                success=False,
                blocked_reason="pid_start_time_mismatch",
                message="Target process PID was reused",
                metadata={"attempted": True},
            )

        active_display = display_id if display_id is not None else self._extract_display_id(action)
        with PerMonitorDpiContext(user32=user32):
            active_layout = layout if layout is not None else self.layout()
            px, py = active_layout.norm_to_physical_pixel(
                action.point, display_id=active_display
            )
            pt = POINT(int(round(px)), int(round(py)))
            if not user32.ScreenToClient(hwnd_int, ctypes.byref(pt)):
                err = int(ct.windll.kernel32.GetLastError())
                return ActionResult(
                    success=False,
                    blocked_reason="screen_to_client_failed",
                    message=f"ScreenToClient failed for hwnd={hwnd_int} (err={err})",
                    metadata={"attempted": True, "win32_error": err},
                )
            lparam = ((int(pt.y) & 0xFFFF) << 16) | (int(pt.x) & 0xFFFF)

        if verb == "right_click":
            down_msg, up_msg, wparam_down, clicks = WM_RBUTTONDOWN, WM_RBUTTONUP, 2, 1
        else:
            down_msg, up_msg, wparam_down = WM_LBUTTONDOWN, WM_LBUTTONUP, 1
            clicks = 2 if verb == "double_click" else 1

        for _ in range(clicks):
            ok1 = user32.PostMessageW(hwnd_int, down_msg, wparam_down, lparam)
            ok2 = user32.PostMessageW(hwnd_int, up_msg, 0, lparam)
            if not (ok1 and ok2):
                err = int(ct.windll.kernel32.GetLastError())
                return ActionResult(
                    success=False,
                    message=f"PostMessageW failed (err={err})",
                    metadata={"attempted": True, "win32_error": err},
                )
        return ActionResult(
            success=True,
            delivered_via="win32_post_message",
            message=f"post_message:hwnd={hwnd_int}:{verb}",
            metadata={"attempted": True, "client_x": int(pt.x), "client_y": int(pt.y)},
        )

    def _dispatch_send_input(
        self,
        ct: Any,
        inputs: Sequence[INPUT],
        *,
        delivered_via: str,
        message: str,
        extra_meta: Optional[Dict[str, Any]] = None,
    ) -> ActionResult:
        """Invoke ``user32.SendInput`` with a real ``INPUT`` ctypes array and check UIPI."""
        if not inputs:
            return ActionResult(success=False, message="empty_input_batch")

        arr_type = INPUT * len(inputs)
        arr = arr_type(*inputs)
        user32 = ct.windll.user32
        kernel32 = ct.windll.kernel32
        sent = int(user32.SendInput(len(inputs), arr, ctypes.sizeof(INPUT)))

        meta: Dict[str, Any] = {
            "attempted": True,
            "expected_events": len(inputs),
            "sent_events": sent,
            "extra_info": self.event_tag,
        }
        if extra_meta:
            meta.update(extra_meta)

        if sent < len(inputs):
            err = int(kernel32.GetLastError())
            meta["win32_error"] = err
            if err == ERROR_ACCESS_DENIED:
                meta["uipi_blocked"] = True
                return ActionResult(
                    success=False,
                    blocked_reason="uipi_access_denied",
                    message=f"SendInput blocked by UIPI (ERROR_ACCESS_DENIED=5, sent={sent}/{len(inputs)})",
                    metadata=meta,
                )
            return ActionResult(
                success=False,
                message=f"SendInput failed (sent={sent}/{len(inputs)}, err={err})",
                metadata=meta,
            )

        return ActionResult(
            success=True,
            delivered_via=delivered_via,
            message=message,
            metadata=meta,
        )

    def _point_to_vdesk(
        self,
        user32: Any,
        point: NormPoint,
        *,
        layout: Optional[Any] = None,
        display_id: Optional[str] = None,
    ) -> Tuple[int, int]:
        vx = float(user32.GetSystemMetrics(76))  # SM_XVIRTUALSCREEN (physical px)
        vy = float(user32.GetSystemMetrics(77))  # SM_YVIRTUALSCREEN (physical px)
        vw = float(user32.GetSystemMetrics(78))  # SM_CXVIRTUALSCREEN (physical px)
        vh = float(user32.GetSystemMetrics(79))  # SM_CYVIRTUALSCREEN (physical px)
        active_layout = layout if layout is not None else self.layout()
        px, py = active_layout.norm_to_physical_pixel(point, display_id=display_id)
        return virtual_desktop_coords(px, py, vx, vy, vw, vh)

    def _rung_send_input(
        self,
        action: ComputerAction,
        *,
        layout: Optional[Any] = None,
        display_id: Optional[str] = None,
    ) -> ActionResult:
        verb = action.verb.strip().lower()
        active_display = display_id if display_id is not None else self._extract_display_id(action)
        if verb == "wait":
            delay_s = min(60.0, max(0.0, float(action.duration_ms or 500) / 1000.0))
            if delay_s > 0:
                time.sleep(delay_s)
            return ActionResult(
                success=True,
                delivered_via="win32_send_input",
                message=f"wait:{int(round(delay_s * 1000))}ms",
                metadata={"attempted": True},
            )

        ct = _require_windows()
        with PerMonitorDpiContext(user32=ct.windll.user32):
            user32 = ct.windll.user32
            abs_flags = MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK

            if verb == "type" and action.text:
                units = encode_utf16_code_units(action.text)
                batch: List[INPUT] = []
                for unit in units:
                    batch.append(
                        _make_keybd_input(
                            vk=0,
                            scan=unit,
                            flags=KEYEVENTF_UNICODE,
                            extra_info=self.event_tag,
                        )
                    )
                    batch.append(
                        _make_keybd_input(
                            vk=0,
                            scan=unit,
                            flags=KEYEVENTF_UNICODE | KEYEVENTF_KEYUP,
                            extra_info=self.event_tag,
                        )
                    )
                return self._dispatch_send_input(
                    ct,
                    batch,
                    delivered_via="win32_send_input_unicode",
                    message=f"utf16_units:{len(units)}",
                    extra_meta={"uipi_checked": True},
                )

            if verb in ("press", "hotkey"):
                raw_keys = action.keys if action.keys else ((action.key,) if action.key else ())
                tokens: List[str] = []
                for k in raw_keys:
                    for part in str(k).split("+"):
                        cleaned = part.strip().lower()
                        if cleaned:
                            tokens.append(cleaned)
                if not tokens:
                    return ActionResult(success=False, message="empty_key")
                vks: List[int] = []
                for tok in tokens:
                    vk = WINDOWS_VK_MAP.get(tok)
                    if vk is None:
                        return ActionResult(success=False, message=f"unknown_key:{tok}")
                    vks.append(vk)
                batch = [
                    _make_keybd_input(vk=vk, flags=0, extra_info=self.event_tag)
                    for vk in vks
                ] + [
                    _make_keybd_input(vk=vk, flags=KEYEVENTF_KEYUP, extra_info=self.event_tag)
                    for vk in reversed(vks)
                ]
                return self._dispatch_send_input(
                    ct,
                    batch,
                    delivered_via="win32_send_input",
                    message=f"{verb}:{'+'.join(tokens)}",
                )

            if verb == "scroll":
                batch = []
                if action.point is not None:
                    nx, ny = self._point_to_vdesk(
                        user32, action.point, layout=layout, display_id=active_display
                    )
                    batch.append(_make_mouse_input(nx, ny, abs_flags, 0, self.event_tag))
                if action.delta_y:
                    batch.append(
                        _make_mouse_input(
                            0,
                            0,
                            MOUSEEVENTF_WHEEL,
                            int(action.delta_y) * WHEEL_DELTA,
                            self.event_tag,
                        )
                    )
                if action.delta_x:
                    batch.append(
                        _make_mouse_input(
                            0,
                            0,
                            MOUSEEVENTF_HWHEEL,
                            int(action.delta_x) * WHEEL_DELTA,
                            self.event_tag,
                        )
                    )
                if not batch:
                    return ActionResult(success=False, message="zero_scroll_delta")
                return self._dispatch_send_input(
                    ct,
                    batch,
                    delivered_via="win32_send_input",
                    message=f"scroll:({action.delta_x},{action.delta_y})",
                )

            if verb == "drag" and action.point is not None and action.end_point is not None:
                sx, sy = self._point_to_vdesk(
                    user32, action.point, layout=layout, display_id=active_display
                )
                ex, ey = self._point_to_vdesk(
                    user32, action.end_point, layout=layout, display_id=active_display
                )
                steps = max(2, min(20, int(action.metadata.get("steps", 6))))
                batch = [
                    _make_mouse_input(sx, sy, abs_flags, 0, self.event_tag),
                    _make_mouse_input(sx, sy, abs_flags | MOUSEEVENTF_LEFTDOWN, 0, self.event_tag),
                ]
                for i in range(1, steps + 1):
                    t = i / float(steps)
                    ix = int(round(sx + (ex - sx) * t))
                    iy = int(round(sy + (ey - sy) * t))
                    batch.append(_make_mouse_input(ix, iy, abs_flags, 0, self.event_tag))
                batch.append(
                    _make_mouse_input(ex, ey, abs_flags | MOUSEEVENTF_LEFTUP, 0, self.event_tag)
                )
                return self._dispatch_send_input(
                    ct,
                    batch,
                    delivered_via="win32_send_input",
                    message=f"drag:({sx},{sy})->({ex},{ey})",
                )

            if verb in ("click", "double_click", "right_click", "move") and action.point is not None:
                nx, ny = self._point_to_vdesk(
                    user32, action.point, layout=layout, display_id=active_display
                )
                batch = [_make_mouse_input(nx, ny, abs_flags, 0, self.event_tag)]
                if verb == "right_click":
                    batch.append(_make_mouse_input(nx, ny, MOUSEEVENTF_RIGHTDOWN, 0, self.event_tag))
                    batch.append(_make_mouse_input(nx, ny, MOUSEEVENTF_RIGHTUP, 0, self.event_tag))
                elif verb in ("click", "double_click"):
                    clicks = 2 if verb == "double_click" else 1
                    for _ in range(clicks):
                        batch.append(
                            _make_mouse_input(nx, ny, MOUSEEVENTF_LEFTDOWN, 0, self.event_tag)
                        )
                        batch.append(
                            _make_mouse_input(nx, ny, MOUSEEVENTF_LEFTUP, 0, self.event_tag)
                        )
                return self._dispatch_send_input(
                    ct,
                    batch,
                    delivered_via="win32_send_input",
                    message=f"{verb}:({nx},{ny})",
                    extra_meta={"flags": abs_flags},
                )

        return ActionResult(success=False, message=f"unsupported_verb:{action.verb}")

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
                (
                    "win32_post_message",
                    lambda: self._rung_post_message(
                        action, layout=validated_layout, display_id=display_id
                    ),
                ),
                (
                    "win32_send_input",
                    lambda: self._rung_send_input(
                        action, layout=validated_layout, display_id=display_id
                    ),
                ),
            )
        )

    def release_all_modifiers(self) -> None:
        if sys.platform != "win32":
            return
        ct = _require_windows()
        batch = [
            _make_keybd_input(vk=vk, flags=KEYEVENTF_KEYUP, extra_info=self.event_tag)
            for vk in WINDOWS_MODIFIER_VKS
        ]
        arr_type = INPUT * len(batch)
        ct.windll.user32.SendInput(len(batch), arr_type(*batch), ctypes.sizeof(INPUT))

    @staticmethod
    def _hwnd_pid_and_title(ct: Any, hwnd: int) -> Tuple[Optional[int], str]:
        if not hwnd:
            return (None, "")
        user32 = ct.windll.user32
        pid = ctypes.c_ulong(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        buf = ctypes.create_unicode_buffer(256)
        user32.GetWindowTextW(hwnd, buf, 256)
        return (int(pid.value) or None, str(buf.value))

    def frontmost_app(self) -> Tuple[Optional[int], str]:
        ct = _require_windows()
        hwnd = ct.windll.user32.GetForegroundWindow()
        return self._hwnd_pid_and_title(ct, hwnd)

    def window_at(
        self,
        point: NormPoint,
        display_id: Optional[str] = None,
    ) -> Tuple[Optional[int], str]:
        ct = _require_windows()
        user32 = ct.windll.user32
        with PerMonitorDpiContext(user32=user32):
            px, py = self.layout().norm_to_physical_pixel(point, display_id=display_id)
            pt = POINT(int(round(px)), int(round(py)))
            hwnd = user32.WindowFromPoint(pt)
            if not hwnd:
                return self.frontmost_app()
            root_hwnd = user32.GetAncestor(hwnd, GA_ROOT)
            target_hwnd = root_hwnd or hwnd
            return self._hwnd_pid_and_title(ct, target_hwnd)


__all__ = [
    "DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2",
    "INPUT_MOUSE",
    "INPUT_KEYBOARD",
    "INPUT_HARDWARE",
    "MOUSEEVENTF_MOVE",
    "MOUSEEVENTF_LEFTDOWN",
    "MOUSEEVENTF_LEFTUP",
    "MOUSEEVENTF_RIGHTDOWN",
    "MOUSEEVENTF_RIGHTUP",
    "MOUSEEVENTF_WHEEL",
    "MOUSEEVENTF_HWHEEL",
    "MOUSEEVENTF_VIRTUALDESK",
    "MOUSEEVENTF_ABSOLUTE",
    "LLMHF_INJECTED",
    "KEYEVENTF_UNICODE",
    "KEYEVENTF_KEYUP",
    "ERROR_ACCESS_DENIED",
    "GA_ROOT",
    "WINDOWS_MODIFIER_VKS",
    "WINDOWS_VK_MAP",
    "POINT",
    "MOUSEINPUT",
    "KEYBDINPUT",
    "HARDWAREINPUT",
    "INPUT",
    "BITMAPINFOHEADER",
    "encode_utf16_code_units",
    "virtual_desktop_coords",
    "PerMonitorDpiContext",
    "WindowsComputerDriver",
]
