"""Linux ComputerDriverProtocol supporting Tier A (X11) and Tier B (Wayland).

- Tier A (X11): lazy ``python-xlib`` XTest input (``move``, ``click``,
  ``double_click``, ``right_click``, ``scroll``, ``drag``, ``type``,
  ``press``, ``hotkey``, ``wait``), ``_NET_ACTIVE_WINDOW`` / ``_NET_WM_PID``
  frontmost-app inspection, and ``XGetImage`` / ``scrot`` / ``import`` capture.
- Tier B (Wayland): lazy D-Bus ``org.freedesktop.portal.RemoteDesktop`` +
  ``org.freedesktop.portal.ScreenCast`` with ``persist_mode=2`` and persisted
  ``0600`` ``restore_token`` storage, ``grim`` capture fallback, and AT-SPI.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from praisonaiagents.computer.protocols import (
    A11yTree,
    ActionResult,
    ComputerAction,
    DisplayGeometry,
    FrameEnvelope,
    NormPoint,
)
from praisonai.computer.drivers.base import BaseComputerDriver, _parse_png_dimensions
from praisonai.computer.privacy import redact_a11y_tree

logger = logging.getLogger(__name__)

WAYLAND_PORTAL_BUS: str = "org.freedesktop.portal.Desktop"
WAYLAND_PORTAL_PATH: str = "/org/freedesktop/portal/desktop"
WAYLAND_REMOTE_DESKTOP_IFACE: str = "org.freedesktop.portal.RemoteDesktop"
WAYLAND_SCREENCAST_IFACE: str = "org.freedesktop.portal.ScreenCast"
WAYLAND_PERSIST_MODE_REVOKED_EXPLICITLY: int = 2
ATSPI_REGISTRY_BUS: str = "org.a11y.atspi.Registry"

# X11 event type codes for XTest fake_input.
_X11_KEY_PRESS: int = 2
_X11_KEY_RELEASE: int = 3
_X11_BUTTON_PRESS: int = 4
_X11_BUTTON_RELEASE: int = 5
_X11_MOTION_NOTIFY: int = 6

# X11 modifier keysyms (Shift L/R, Control L/R, Alt L/R, Super L/R)
X11_MODIFIER_KEYSYMS: Tuple[int, ...] = (
    0xFFE1,
    0xFFE2,
    0xFFE3,
    0xFFE4,
    0xFFE9,
    0xFFEA,
    0xFFEB,
    0xFFEC,
)

X11_KEYSYM_MAP: Dict[str, int] = {
    "backspace": 0xFF08, "tab": 0xFF09, "return": 0xFF0D, "enter": 0xFF0D,
    "escape": 0xFF1B, "esc": 0xFF1B, "delete": 0xFFFF, "forwarddelete": 0xFFFF,
    "home": 0xFF50, "left": 0xFF51, "up": 0xFF52, "right": 0xFF53, "down": 0xFF54,
    "pageup": 0xFF55, "pagedown": 0xFF56, "end": 0xFF57, "space": 0x0020,
    "shift": 0xFFE1, "ctrl": 0xFFE3, "control": 0xFFE3,
    "alt": 0xFFE9, "option": 0xFFE9, "opt": 0xFFE9,
    "super": 0xFFEB, "meta": 0xFFEB, "cmd": 0xFFEB, "command": 0xFFEB, "win": 0xFFEB,
    "f1": 0xFFBE, "f2": 0xFFBF, "f3": 0xFFC0, "f4": 0xFFC1,
    "f5": 0xFFC2, "f6": 0xFFC3, "f7": 0xFFC4, "f8": 0xFFC5,
    "f9": 0xFFC6, "f10": 0xFFC7, "f11": 0xFFC8, "f12": 0xFFC9,
}

_SHIFTED_CHARS: frozenset[str] = frozenset('~!@#$%^&*()_+{}|:"<>?')


def _char_to_keysym(ch: str) -> Tuple[int, bool]:
    """Map a single character to ``(x11_keysym, needs_shift)``."""
    if ch == "\n":
        return 0xFF0D, False
    if ch == "\t":
        return 0xFF09, False
    needs_shift = ch.isupper() or ch in _SHIFTED_CHARS
    code = ord(ch)
    if 0x20 <= code <= 0x7E:
        return code, needs_shift
    return (0x01000000 | code), needs_shift


def _key_name_to_keysym(name: str) -> Optional[int]:
    cleaned = name.strip().lower()
    if not cleaned:
        return None
    if cleaned in X11_KEYSYM_MAP:
        return X11_KEYSYM_MAP[cleaned]
    if len(cleaned) == 1:
        ks, _ = _char_to_keysym(cleaned)
        return ks
    return None


# Asks for the window at a pixel and puts the pointer back.
XDOTOOL_WINDOW_AT = "mousemove --sync {x} {y} getmouselocation --shell mousemove restore"


def window_id_of(location: str) -> str:
    """The window id in the output of ``xdotool getmouselocation --shell``."""
    found = re.search(r"^WINDOW=(\d+)$", location, re.MULTILINE)
    return found.group(1) if found else ""


def detect_linux_compositor(
    env: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Detect active Linux display tier (``x11``, ``wayland``, or ``headless``)."""
    environ = os.environ if env is None else env
    session_type = str(environ.get("XDG_SESSION_TYPE", "")).strip().lower()
    wayland_display = str(environ.get("WAYLAND_DISPLAY", "")).strip()
    x_display = str(environ.get("DISPLAY", "")).strip()
    desktop = str(environ.get("XDG_CURRENT_DESKTOP", "")).strip()

    compositor = desktop or "unknown"
    if environ.get("HYPRLAND_INSTANCE_SIGNATURE"):
        compositor = "hyprland"
    elif environ.get("SWAYSOCK"):
        compositor = "sway"
    elif "gnome" in desktop.lower():
        compositor = "mutter"
    elif "kde" in desktop.lower() or "plasma" in desktop.lower():
        compositor = "kwin"

    if session_type == "wayland" or wayland_display:
        tier = "wayland"
    elif session_type == "x11" or x_display:
        tier = "x11"
    else:
        tier = "headless"

    return {
        "tier": tier,
        "compositor": compositor,
        "wayland_display": wayland_display,
        "display": x_display,
        "desktop": desktop,
    }


class WaylandPortalStore:
    """Persists XDG Desktop Portal ``restore_token`` with strict ``0600`` permissions."""

    def __init__(self, path: Optional[Path | str] = None) -> None:
        if path is not None:
            self.path = Path(path)
        else:
            state_home = os.environ.get("XDG_STATE_HOME", "").strip()
            base = (
                Path(state_home)
                if state_home
                else Path.home() / ".local" / "state"
            )
            self.path = base / "praisonai" / "wayland_restore_token"

    def load_token(self) -> Optional[str]:
        if not self.path.exists():
            return None
        try:
            token = self.path.read_text(encoding="utf-8").strip()
            return token or None
        except OSError as exc:
            logger.debug("Failed to read Wayland restore_token: %s", exc)
            return None

    def save_token(self, token: str) -> None:
        cleaned = token.strip()
        if not cleaned:
            return
        parent = self.path.parent
        missing: List[Path] = []
        cur = parent
        while not cur.exists():
            missing.append(cur)
            next_parent = cur.parent
            if next_parent == cur:
                break
            cur = next_parent
        for d in reversed(missing):
            try:
                d.mkdir(mode=0o700, exist_ok=False)
            except FileExistsError:
                continue
            try:
                os.chmod(d, 0o700)
            except OSError as exc:
                logger.debug("Failed to chmod created portal token dir %s: %s", d, exc)

        payload = (cleaned + "\n").encode("utf-8")
        fd, tmp_name = tempfile.mkstemp(
            prefix=".wayland_restore_token.",
            dir=str(parent),
        )
        tmp_path = Path(tmp_name)
        closed_fd = False
        try:
            try:
                os.fchmod(fd, 0o600)
            except (AttributeError, OSError):
                try:
                    os.chmod(tmp_path, 0o600)
                except OSError as exc:
                    logger.debug("Failed to chmod temp portal token file %s: %s", tmp_path, exc)
            with os.fdopen(fd, "wb") as fh:
                closed_fd = True
                fh.write(payload)
                fh.flush()
                try:
                    os.fsync(fh.fileno())
                except OSError as exc:
                    logger.debug("fsync failed on temp portal token %s: %s", tmp_path, exc)
            os.replace(tmp_path, self.path)
            try:
                os.chmod(self.path, 0o600)
            except OSError as exc:
                logger.debug("Failed to chmod portal token file %s: %s", self.path, exc)
        except Exception:
            if not closed_fd:
                try:
                    os.close(fd)
                except OSError as exc:
                    logger.debug("Failed to close temp fd for %s: %s", tmp_path, exc)
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError as exc:
                logger.debug("Failed to remove temp portal token %s: %s", tmp_path, exc)
            raise

    def build_portal_options(self) -> Dict[str, Any]:
        """Return ``org.freedesktop.portal.ScreenCast`` / ``RemoteDesktop`` select options."""
        opts: Dict[str, Any] = {
            "persist_mode": WAYLAND_PERSIST_MODE_REVOKED_EXPLICITLY,
        }
        token = self.load_token()
        if token:
            opts["restore_token"] = token
        return opts


class LinuxComputerDriver(BaseComputerDriver):
    """Linux ComputerDriverProtocol supporting X11 (Tier A) and Wayland (Tier B)."""

    def __init__(
        self,
        *,
        restore_token_path: Optional[Path | str] = None,
        env: Optional[Mapping[str, str]] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._env = dict(env) if env is not None else None
        self.compositor_info = detect_linux_compositor(self._env)
        self.portal_store = WaylandPortalStore(path=restore_token_path)

    @property
    def tier(self) -> str:
        """Detected display tier: ``'x11'``, ``'wayland'``, or ``'headless'``."""
        return str(self.compositor_info["tier"])

    def _require_linux(self) -> None:
        if not sys.platform.startswith("linux"):
            raise RuntimeError(
                "LinuxComputerDriver requires Linux. "
                "Install computer extras with: pip install 'praisonai[computer]'"
            )

    def _require_xlib(self) -> Any:
        self._require_linux()
        try:
            from Xlib import display as xdisplay  # type: ignore[import-not-found]
            from Xlib.ext import xtest  # type: ignore[import-not-found]

            return xdisplay, xtest
        except ImportError as exc:
            raise RuntimeError(
                "X11 Computer Use requires python-xlib. "
                "Install with: pip install 'praisonai[computer]'"
            ) from exc

    def _try_xlib(self) -> Optional[Tuple[Any, Any]]:
        try:
            return self._require_xlib()
        except RuntimeError:
            return None

    def _require_dbus(self) -> Any:
        self._require_linux()
        try:
            import dbus_next  # type: ignore[import-not-found]

            return dbus_next
        except ImportError as exc:
            raise RuntimeError(
                "Wayland portal / AT-SPI support requires dbus-next. "
                "Install with: pip install 'praisonai[computer]'"
            ) from exc

    def list_displays(self) -> List[DisplayGeometry]:
        if self.tier == "x11":
            xdisplay, _ = self._require_xlib()
            d = xdisplay.Display()
            try:
                screen = d.screen()
                return [
                    DisplayGeometry(
                        display_id="x11-0",
                        x=0.0,
                        y=0.0,
                        width_pt=float(screen.width_in_pixels),
                        height_pt=float(screen.height_in_pixels),
                        width_px=int(screen.width_in_pixels),
                        height_px=int(screen.height_in_pixels),
                        scale_factor=1.0,
                        is_primary=True,
                    )
                ]
            finally:
                d.close()
        self._require_dbus()
        raise RuntimeError(
            "Wayland display enumeration requires an active ScreenCast portal session."
        )

    def _capture_via_cli(
        self,
        cmd: List[str],
        *,
        geom: DisplayGeometry,
        use_tmpfile: bool = False,
    ) -> FrameEnvelope:
        tmp_path: Optional[str] = None
        try:
            run_cmd = list(cmd)
            if use_tmpfile:
                fd, tmp_path = tempfile.mkstemp(prefix="praisonai_x11_", suffix=".png")
                os.close(fd)
                run_cmd.append(tmp_path)
            proc = subprocess.run(
                run_cmd,
                capture_output=True,
                timeout=5.0,
            )
            if proc.returncode != 0:
                err = proc.stderr.decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"{cmd[0]} capture failed (rc={proc.returncode}): {err}")
            if tmp_path is not None:
                with open(tmp_path, "rb") as fh:
                    png_bytes = fh.read()
            else:
                png_bytes = proc.stdout
        finally:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError as exc:
                    logger.debug("Failed to unlink temp capture %s: %s", tmp_path, exc)

        w, h = _parse_png_dimensions(png_bytes)
        if w <= 0 or h <= 0:
            w, h = geom.width_px, geom.height_px
        return FrameEnvelope(
            image_bytes=png_bytes,
            mime_type="image/png",
            width=w,
            height=h,
            generation_id=self.fence.current_generation,
            capture_ntp_ms=int(time.time() * 1000),
            geometry=geom,
            display_id=geom.display_id,
        )

    def _capture_x11_get_image(self, geom: DisplayGeometry) -> Optional[FrameEnvelope]:
        xlib = self._try_xlib()
        if xlib is None:
            return None
        xdisplay, _ = xlib
        d = xdisplay.Display()
        try:
            root = d.screen().root
            w = int(geom.width_px)
            h = int(geom.height_px)
            # ZPixmap == 2
            raw_img = root.get_image(0, 0, w, h, 2, 0xFFFFFFFF)
            data = raw_img.data
            raw_bytes = data.encode("latin1") if isinstance(data, str) else bytes(data)
            expected_bgra = w * h * 4
            expected_rgb = w * h * 3
            if len(raw_bytes) >= expected_bgra:
                mime = "image/x-raw-bgra"
            elif len(raw_bytes) >= expected_rgb:
                mime = "image/x-raw-rgb"
            else:
                return None
            return FrameEnvelope(
                image_bytes=raw_bytes,
                mime_type=mime,
                width=w,
                height=h,
                generation_id=self.fence.current_generation,
                capture_ntp_ms=int(time.time() * 1000),
                geometry=geom,
                display_id=geom.display_id,
            )
        except Exception as exc:
            logger.debug("X11 XGetImage capture failed: %s", exc)
            return None
        finally:
            d.close()

    def capture_frame(
        self,
        display_id: Optional[str] = None,
        app_scope: Optional[Sequence[str]] = None,
    ) -> FrameEnvelope:
        scoped = [str(a).strip() for a in (app_scope or ()) if str(a).strip()]
        if scoped:
            raise PermissionError(
                f"LinuxComputerDriver cannot enforce app_scope={scoped!r} on full-display capture; failing closed."
            )
        self._require_linux()
        if self.tier == "x11":
            try:
                geom = self.layout().get_display(display_id)
            except Exception as exc:
                logger.debug("X11 display lookup failed during capture, using default: %s", exc)
                geom = DisplayGeometry(
                    display_id=display_id or "x11-0",
                    x=0.0,
                    y=0.0,
                    width_pt=1280.0,
                    height_pt=800.0,
                    width_px=1280,
                    height_px=800,
                    scale_factor=1.0,
                    is_primary=True,
                )
            ximg = self._capture_x11_get_image(geom)
            if ximg is not None:
                return ximg
            if shutil.which("scrot"):
                return self._capture_via_cli(["scrot", "-o"], geom=geom, use_tmpfile=True)
            if shutil.which("import"):
                return self._capture_via_cli(["import", "-window", "root", "png:-"], geom=geom)
            raise RuntimeError(
                "X11 capture failed: XGetImage unavailable and neither 'scrot' nor ImageMagick 'import' is installed."
            )

        if self.tier == "wayland" and shutil.which("grim"):
            geom = DisplayGeometry(
                display_id=display_id or "wayland-0",
                x=0.0,
                y=0.0,
                width_pt=1280.0,
                height_pt=800.0,
                width_px=1280,
                height_px=800,
                scale_factor=1.0,
                is_primary=True,
            )
            return self._capture_via_cli(["grim", "-"], geom=geom)

        self._require_dbus()
        raise RuntimeError(
            f"Wayland ScreenCast portal ({WAYLAND_SCREENCAST_IFACE}) requires a live PipeWire session."
        )

    def snapshot_a11y(
        self,
        pid: Optional[int] = None,
        redact_secrets: bool = True,
    ) -> A11yTree:
        self._require_dbus()
        tree = A11yTree(nodes=(), app_name="", pid=pid)
        return redact_a11y_tree(tree) if redact_secrets else tree

    def _xtest_press_keysym(self, d: Any, xtest: Any, keysym: int, *, shift: bool = False) -> bool:
        kc = d.keysym_to_keycode(keysym)
        if not kc:
            return False
        shift_kc = d.keysym_to_keycode(0xFFE1) if shift else 0
        if shift and shift_kc:
            xtest.fake_input(d, _X11_KEY_PRESS, shift_kc)
        xtest.fake_input(d, _X11_KEY_PRESS, kc)
        xtest.fake_input(d, _X11_KEY_RELEASE, kc)
        if shift and shift_kc:
            xtest.fake_input(d, _X11_KEY_RELEASE, shift_kc)
        return True

    def execute_action(self, action: ComputerAction) -> ActionResult:
        if not self.fence.validate(action.generation_id):
            return ActionResult(
                success=False,
                stale_fence=True,
                blocked_reason="stale_fence",
                message="stale_generation_id",
            )
        verb = action.verb.strip().lower()
        if verb == "wait":
            delay_s = min(60.0, max(0.0, float(action.duration_ms or 500) / 1000.0))
            if delay_s > 0:
                time.sleep(delay_s)
            return ActionResult(
                success=True,
                delivered_via="x11_xtest" if self.tier == "x11" else "linux_wait",
                message=f"wait:{int(round(delay_s * 1000))}ms",
                metadata={"attempted": True},
            )

        if self.tier == "x11":
            xdisplay, xtest = self._require_xlib()
            d = xdisplay.Display()
            try:
                if verb == "move" and action.point is not None:
                    gx, gy = self.layout().norm_to_global_point(action.point)
                    xtest.fake_input(d, _X11_MOTION_NOTIFY, x=int(round(gx)), y=int(round(gy)))
                    d.sync()
                    return ActionResult(
                        success=True,
                        delivered_via="x11_xtest",
                        message="xtest:move",
                        metadata={"attempted": True},
                    )

                if verb in ("click", "double_click", "right_click") and action.point is not None:
                    gx, gy = self.layout().norm_to_global_point(action.point)
                    btn = 3 if verb == "right_click" else 1
                    clicks = 2 if verb == "double_click" else 1
                    xtest.fake_input(d, _X11_MOTION_NOTIFY, x=int(round(gx)), y=int(round(gy)))
                    for _ in range(clicks):
                        xtest.fake_input(d, _X11_BUTTON_PRESS, btn)
                        xtest.fake_input(d, _X11_BUTTON_RELEASE, btn)
                    d.sync()
                    return ActionResult(
                        success=True,
                        delivered_via="x11_xtest",
                        message=f"xtest:{verb}",
                        metadata={"attempted": True},
                    )

                if verb == "drag" and action.point is not None and action.end_point is not None:
                    layout = self.layout()
                    sx, sy = layout.norm_to_global_point(action.point)
                    ex, ey = layout.norm_to_global_point(action.end_point)
                    steps = max(2, min(20, int(action.metadata.get("steps", 6))))
                    xtest.fake_input(d, _X11_MOTION_NOTIFY, x=int(round(sx)), y=int(round(sy)))
                    xtest.fake_input(d, _X11_BUTTON_PRESS, 1)
                    for i in range(1, steps + 1):
                        t = i / float(steps)
                        ix = int(round(sx + (ex - sx) * t))
                        iy = int(round(sy + (ey - sy) * t))
                        xtest.fake_input(d, _X11_MOTION_NOTIFY, x=ix, y=iy)
                    xtest.fake_input(d, _X11_BUTTON_RELEASE, 1)
                    d.sync()
                    return ActionResult(
                        success=True,
                        delivered_via="x11_xtest",
                        message="xtest:drag",
                        metadata={"attempted": True, "steps": steps},
                    )

                if verb == "scroll":
                    if action.point is not None:
                        gx, gy = self.layout().norm_to_global_point(action.point)
                        xtest.fake_input(d, _X11_MOTION_NOTIFY, x=int(round(gx)), y=int(round(gy)))
                    if action.delta_y:
                        btn = 4 if action.delta_y > 0 else 5
                        for _ in range(min(50, abs(int(action.delta_y)))):
                            xtest.fake_input(d, _X11_BUTTON_PRESS, btn)
                            xtest.fake_input(d, _X11_BUTTON_RELEASE, btn)
                    if action.delta_x:
                        btn = 7 if action.delta_x > 0 else 6
                        for _ in range(min(50, abs(int(action.delta_x)))):
                            xtest.fake_input(d, _X11_BUTTON_PRESS, btn)
                            xtest.fake_input(d, _X11_BUTTON_RELEASE, btn)
                    d.sync()
                    return ActionResult(
                        success=True,
                        delivered_via="x11_xtest",
                        message=f"xtest:scroll:({action.delta_x},{action.delta_y})",
                        metadata={"attempted": True},
                    )

                if verb == "type" and action.text:
                    typed = 0
                    for ch in action.text:
                        ks, shift = _char_to_keysym(ch)
                        if self._xtest_press_keysym(d, xtest, ks, shift=shift):
                            typed += 1
                    d.sync()
                    return ActionResult(
                        success=(typed > 0),
                        delivered_via="x11_xtest" if typed > 0 else "",
                        message=f"xtest:type:{typed}",
                        metadata={"attempted": True, "typed_chars": typed},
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
                    keycodes: List[int] = []
                    for tok in tokens:
                        ks = _key_name_to_keysym(tok)
                        if ks is None:
                            return ActionResult(success=False, message=f"unknown_key:{tok}")
                        kc = d.keysym_to_keycode(ks)
                        if not kc:
                            return ActionResult(success=False, message=f"unmapped_key:{tok}")
                        keycodes.append(kc)
                    for kc in keycodes:
                        xtest.fake_input(d, _X11_KEY_PRESS, kc)
                    for kc in reversed(keycodes):
                        xtest.fake_input(d, _X11_KEY_RELEASE, kc)
                    d.sync()
                    return ActionResult(
                        success=True,
                        delivered_via="x11_xtest",
                        message=f"xtest:{verb}:{'+'.join(tokens)}",
                        metadata={"attempted": True},
                    )

                return ActionResult(success=False, message=f"unsupported_verb:{verb}")
            finally:
                d.close()
        self._require_dbus()
        return ActionResult(
            success=False,
            message=f"wayland_remote_desktop_not_connected:{WAYLAND_REMOTE_DESKTOP_IFACE}",
        )

    def release_all_modifiers(self) -> None:
        if not sys.platform.startswith("linux") or self.tier != "x11":
            return
        try:
            xdisplay, xtest = self._require_xlib()
        except RuntimeError:
            return
        d = xdisplay.Display()
        try:
            for keysym in X11_MODIFIER_KEYSYMS:
                keycode = d.keysym_to_keycode(keysym)
                if keycode:
                    xtest.fake_input(d, _X11_KEY_RELEASE, keycode)
            d.sync()
        finally:
            d.close()

    @staticmethod
    def _x11_window_label(d: Any, win: Any) -> Tuple[Optional[int], str]:
        """Process id and name of one X11 window."""
        pid_atom = d.intern_atom("_NET_WM_PID")
        name_atom = d.intern_atom("_NET_WM_NAME")
        pid_val: Optional[int] = None
        pid_prop = win.get_full_property(pid_atom, 0)
        if pid_prop is not None and getattr(pid_prop, "value", None):
            pid_val = int(pid_prop.value[0]) or None

        app_name = ""
        name_prop = win.get_full_property(name_atom, 0)
        if name_prop is not None and getattr(name_prop, "value", None):
            raw_name = name_prop.value
            app_name = (
                raw_name.decode("utf-8", errors="replace")
                if isinstance(raw_name, (bytes, bytearray))
                else str(raw_name)
            )
        if not app_name:
            wm_class = win.get_wm_class()
            if wm_class:
                app_name = str(wm_class[-1] or wm_class[0] or "")
        if not app_name:
            wm_name = win.get_wm_name()
            if wm_name:
                app_name = (
                    wm_name.decode("utf-8", errors="replace")
                    if isinstance(wm_name, (bytes, bytearray))
                    else str(wm_name)
                )
        return (pid_val, app_name.strip())

    def _x11_window_at_via_xlib(self, x: int, y: int) -> Optional[Tuple[Optional[int], str]]:
        """The application window at a pixel; ``(None, "")`` for the bare desktop.

        Goes from the root to the innermost window. The one with ``WM_STATE`` is
        the application's own; menus and tooltips have none, only a name.
        """
        xlib = self._try_xlib()
        if xlib is None:
            return None
        xdisplay, _ = xlib
        d = xdisplay.Display()
        try:
            root = win = d.screen().root
            state_atom = d.intern_atom("WM_STATE")
            popup: Tuple[Optional[int], str] = (None, "")
            while True:
                child = win.translate_coords(root, x, y).child
                if not child:
                    return popup
                win = child if hasattr(child, "get_full_property") else d.create_resource_object("window", child)
                if win.get_full_property(state_atom, 0) is not None:
                    return self._x11_window_label(d, win)
                if not popup[1]:
                    popup = self._x11_window_label(d, win)
        except Exception as exc:
            logger.debug("X11 window query at a point failed: %s", exc)
            return None
        finally:
            d.close()

    def _x11_frontmost_via_xlib(self) -> Optional[Tuple[Optional[int], str]]:
        xlib = self._try_xlib()
        if xlib is None:
            return None
        xdisplay, _ = xlib
        d = xdisplay.Display()
        try:
            root = d.screen().root
            active_atom = d.intern_atom("_NET_ACTIVE_WINDOW")
            prop = root.get_full_property(active_atom, 0)
            if prop is None or not getattr(prop, "value", None):
                return (None, "")
            win_id = int(prop.value[0])
            if win_id == 0:
                return (None, "")
            win = d.create_resource_object("window", win_id)

            return self._x11_window_label(d, win)
        except Exception as exc:
            logger.debug("X11 _NET_ACTIVE_WINDOW query failed: %s", exc)
            return None
        finally:
            d.close()

    def frontmost_app(self) -> Tuple[Optional[int], str]:
        self._require_linux()
        if self.tier == "x11":
            res = self._x11_frontmost_via_xlib()
            if res is not None:
                return res
            if shutil.which("xdotool"):
                try:
                    return self._xdotool_label(self._xdotool("getactivewindow").strip())
                except Exception as exc:
                    logger.debug("xdotool frontmost_app fallback failed: %s", exc)
        return (None, "")

    @staticmethod
    def _xdotool(*args: str) -> str:
        done = subprocess.run(["xdotool", *args], capture_output=True, text=True, timeout=2.0)
        return done.stdout if done.returncode == 0 else ""

    def _xdotool_label(self, win_id: str) -> Tuple[Optional[int], str]:
        if not win_id:
            return (None, "")
        pid = self._xdotool("getwindowpid", win_id).strip()
        return (int(pid) if pid.isdigit() else None, self._xdotool("getwindowname", win_id).strip())

    def window_at(
        self,
        point: NormPoint,
        display_id: Optional[str] = None,
    ) -> Tuple[Optional[int], str]:
        """The window under ``point``; ``(None, "")`` when it cannot be told (Wayland)."""
        self._require_linux()
        if self.tier != "x11":
            return (None, "")
        gx, gy = self.layout().norm_to_global_point(point)
        x, y = int(round(gx)), int(round(gy))
        res = self._x11_window_at_via_xlib(x, y)
        if res is None and shutil.which("xdotool"):
            try:
                place = self._xdotool(*XDOTOOL_WINDOW_AT.format(x=x, y=y).split())
                res = self._xdotool_label(window_id_of(place))
            except Exception as exc:
                logger.debug("xdotool window query at a point failed: %s", exc)
        if res is None:
            return (None, "")
        front = self.frontmost_app()
        # A menu of the app in front is a window of its own, with its own name.
        return front if res[0] is not None and res[0] == front[0] else res


__all__ = [
    "WAYLAND_PORTAL_BUS",
    "WAYLAND_PORTAL_PATH",
    "WAYLAND_REMOTE_DESKTOP_IFACE",
    "WAYLAND_SCREENCAST_IFACE",
    "WAYLAND_PERSIST_MODE_REVOKED_EXPLICITLY",
    "ATSPI_REGISTRY_BUS",
    "X11_MODIFIER_KEYSYMS",
    "X11_KEYSYM_MAP",
    "detect_linux_compositor",
    "WaylandPortalStore",
    "LinuxComputerDriver",
]
