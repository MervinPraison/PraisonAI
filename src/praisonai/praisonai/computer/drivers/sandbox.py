"""SandboxComputerDriver bridging ComputerDriverProtocol to Docker/Lume GUI sandboxes.

Uses a strictly lazy import bridge to ``praisonai_sandbox.gui_desktop`` so
``praisonai`` carries zero hard PyPI dependency on ``praisonai-sandbox``.
"""

from __future__ import annotations

import asyncio
import base64
import importlib
import logging
import shlex
import threading
import time
import uuid
from typing import Any, Coroutine, List, Optional, Sequence, Tuple, TypeVar

from praisonaiagents.computer.protocols import (
    A11yTree,
    ActionResult,
    ComputerAction,
    DisplayGeometry,
    FrameEnvelope,
    NormPoint,
)
from praisonai.computer.drivers.base import BaseComputerDriver
from praisonai.computer.drivers.base import _parse_png_dimensions as _parse_png_size
from praisonai.computer.privacy import redact_a11y_tree

logger = logging.getLogger(__name__)

# Asks for the window at a pixel of the guest and puts its pointer back.
XDOTOOL_WINDOW_AT = "mousemove --sync {x} {y} getmouselocation --shell mousemove restore"

_T = TypeVar("_T")

_XDOTOOL_KEY_MAP = {
    "enter": "Return",
    "return": "Return",
    "esc": "Escape",
    "escape": "Escape",
    "backspace": "BackSpace",
    "delete": "Delete",
    "forwarddelete": "Delete",
    "tab": "Tab",
    "space": "space",
    "up": "Up",
    "down": "Down",
    "left": "Left",
    "right": "Right",
    "home": "Home",
    "end": "End",
    "pageup": "Page_Up",
    "pagedown": "Page_Down",
    "ctrl": "ctrl",
    "control": "ctrl",
    "alt": "alt",
    "option": "alt",
    "opt": "alt",
    "shift": "shift",
    "cmd": "super",
    "command": "super",
    "meta": "super",
    "super": "super",
    "win": "super",
}


def _load_gui_desktop_module() -> Any:
    """Lazily import ``praisonai_sandbox.gui_desktop`` without a hard PyPI dep."""
    try:
        return importlib.import_module("praisonai_sandbox.gui_desktop")
    except ImportError as exc:
        raise RuntimeError(
            "SandboxComputerDriver requires the optional 'praisonai-sandbox' package. "
            "Install with: pip install praisonai-sandbox"
        ) from exc


def _run_coro_sync(coro: Coroutine[Any, Any, _T]) -> _T:
    """Run an async sandbox coroutine safely from sync ComputerDriverProtocol methods."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    # Already inside a running event loop: execute in a dedicated daemon thread.
    result_box: List[_T] = []
    error_box: List[BaseException] = []

    def _runner() -> None:
        try:
            result_box.append(asyncio.run(coro))
        except BaseException as exc:  # noqa: BLE001
            error_box.append(exc)

    t = threading.Thread(target=_runner, name="praisonai-sandbox-driver", daemon=True)
    t.start()
    t.join()
    if error_box:
        raise error_box[0]
    return result_box[0]


def _map_xdotool_key(token: str) -> str:
    cleaned = token.strip()
    low = cleaned.lower()
    if low in _XDOTOOL_KEY_MAP:
        return _XDOTOOL_KEY_MAP[low]
    if low.startswith("f") and low[1:].isdigit():
        return f"F{low[1:]}"
    return cleaned


class SandboxComputerDriver(BaseComputerDriver):
    """``ComputerDriverProtocol`` adapter backed by ``DockerGuiSandbox`` or ``LumeVmSandbox``."""

    def __init__(
        self,
        *,
        backend: str = "docker",
        sandbox: Optional[Any] = None,
        auto_start: bool = True,
        auto_stop: bool = True,
        sandbox_kwargs: Optional[dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        base_kwargs = {}
        for key in ("privacy_guard", "fence"):
            if key in kwargs:
                base_kwargs[key] = kwargs.pop(key)
        super().__init__(**base_kwargs)

        choice = (backend or "docker").strip().lower()
        if choice not in ("docker", "lume"):
            raise ValueError(f"Unsupported sandbox backend: {backend!r}; expected 'docker' or 'lume'")

        self.backend: str = choice
        self.auto_start: bool = bool(auto_start)
        self.auto_stop: bool = bool(auto_stop)
        self._sandbox: Optional[Any] = sandbox
        self._owns_sandbox: bool = sandbox is None
        self._sandbox_kwargs: dict[str, Any] = dict(sandbox_kwargs or {})
        self._sandbox_kwargs.update(kwargs)
        self._started: bool = False

    def _get_sandbox(self) -> Any:
        if self._sandbox is not None:
            return self._sandbox
        mod = _load_gui_desktop_module()
        if self.backend == "docker":
            cfg = self._sandbox_kwargs.get("config")
            if cfg is None:
                cfg_fields = {
                    k: v
                    for k, v in self._sandbox_kwargs.items()
                    if k not in ("container_name", "docker_bin")
                }
                cfg = mod.GuiDesktopConfig(**cfg_fields) if cfg_fields else mod.GuiDesktopConfig()
            self._sandbox = mod.DockerGuiSandbox(
                config=cfg,
                container_name=self._sandbox_kwargs.get("container_name"),
                docker_bin=self._sandbox_kwargs.get("docker_bin", "docker"),
            )
        else:
            lume_kwargs = dict(self._sandbox_kwargs)
            vm_name = lume_kwargs.pop("vm_name", None) or f"praisonai-vm-{uuid.uuid4().hex[:8]}"
            self._sandbox = mod.LumeVmSandbox(vm_name, **lume_kwargs)
        return self._sandbox

    def _ensure_started(self) -> Any:
        sb = self._get_sandbox()
        if self.auto_start and not self._started:
            status = sb.get_status() if hasattr(sb, "get_status") else {}
            if not status.get("running", False):
                _run_coro_sync(sb.start())
            self._started = True
        return sb

    def _is_macos_guest(self, sb: Any) -> bool:
        return self.backend == "lume" and str(getattr(sb, "os_type", "macos")).lower() == "macos"

    def list_displays(self) -> List[DisplayGeometry]:
        sb = self._get_sandbox()
        w, h = 1280, 800
        cfg = getattr(sb, "config", None)
        if cfg is not None and hasattr(cfg, "width") and hasattr(cfg, "height"):
            w, h = int(cfg.width), int(cfg.height)
        else:
            disp_str = str(getattr(sb, "display", "1280x800"))
            if "x" in disp_str:
                parts = disp_str.lower().split("x", 1)
                if parts[0].isdigit() and parts[1].isdigit():
                    w, h = int(parts[0]), int(parts[1])
        return [
            DisplayGeometry(
                display_id=f"{self.backend}-0",
                x=0.0,
                y=0.0,
                width_pt=float(w),
                height_pt=float(h),
                width_px=w,
                height_px=h,
                scale_factor=1.0,
                is_primary=True,
            )
        ]

    def capture_frame(
        self,
        display_id: Optional[str] = None,
        app_scope: Optional[Sequence[str]] = None,
    ) -> FrameEnvelope:
        scoped = [str(a).strip() for a in (app_scope or ()) if str(a).strip()]
        if scoped:
            raise PermissionError(
                f"SandboxComputerDriver cannot enforce app_scope={scoped!r} on full-display capture; failing closed."
            )
        sb = self._ensure_started()
        geom = self.layout().get_display(display_id)
        if self._is_macos_guest(sb):
            cmd = (
                "screencapture -x -t png /tmp/_prai_frame.png "
                "&& base64 < /tmp/_prai_frame.png && rm -f /tmp/_prai_frame.png"
            )
        else:
            cmd = (
                "(import -window root png:- 2>/dev/null || "
                "(scrot -o /tmp/_prai_frame.png && cat /tmp/_prai_frame.png && rm -f /tmp/_prai_frame.png)) "
                "| base64"
            )
        res = _run_coro_sync(sb.run_command(cmd, timeout=15.0))
        if getattr(res, "exit_code", 1) != 0 or not getattr(res, "stdout", "").strip():
            err = getattr(res, "stderr", "") or getattr(res, "error", "")
            raise RuntimeError(f"Sandbox capture_frame failed ({self.backend}): {err}")

        png_bytes = base64.b64decode("".join(res.stdout.split()))
        w, h = _parse_png_size(png_bytes)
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

    def snapshot_a11y(
        self,
        pid: Optional[int] = None,
        redact_secrets: bool = True,
    ) -> A11yTree:
        active_pid, app_name = self.frontmost_app()
        tree = A11yTree(
            nodes=(),
            app_name=app_name,
            pid=pid if pid is not None else active_pid,
        )
        return redact_a11y_tree(tree) if redact_secrets else tree

    def _build_x11_action_cmd(self, action: ComputerAction) -> Optional[str]:
        verb = action.verb.strip().lower()
        layout = self.layout()
        if verb == "move" and action.point is not None:
            gx, gy = layout.norm_to_global_point(action.point)
            return f"xdotool mousemove --sync {int(round(gx))} {int(round(gy))}"
        if verb in ("click", "double_click", "right_click") and action.point is not None:
            gx, gy = layout.norm_to_global_point(action.point)
            btn = 3 if verb == "right_click" else 1
            repeat = " --repeat 2 --delay 50" if verb == "double_click" else ""
            return (
                f"xdotool mousemove --sync {int(round(gx))} {int(round(gy))} "
                f"click{repeat} {btn}"
            )
        if verb == "drag" and action.point is not None and action.end_point is not None:
            sx, sy = layout.norm_to_global_point(action.point)
            ex, ey = layout.norm_to_global_point(action.end_point)
            return (
                f"xdotool mousemove --sync {int(round(sx))} {int(round(sy))} "
                f"mousedown 1 mousemove --sync {int(round(ex))} {int(round(ey))} mouseup 1"
            )
        if verb == "scroll":
            parts: List[str] = []
            if action.point is not None:
                gx, gy = layout.norm_to_global_point(action.point)
                parts.append(f"mousemove --sync {int(round(gx))} {int(round(gy))}")
            if action.delta_y:
                btn = 4 if action.delta_y > 0 else 5
                parts.append(f"click --repeat {min(50, abs(int(action.delta_y)))} {btn}")
            if action.delta_x:
                btn = 7 if action.delta_x > 0 else 6
                parts.append(f"click --repeat {min(50, abs(int(action.delta_x)))} {btn}")
            return f"xdotool {' '.join(parts)}" if parts else None
        if verb in ("type", "paste") and action.text:
            return f"xdotool type --clearmodifiers -- {shlex.quote(action.text)}"
        if verb in ("press", "hotkey"):
            raw = action.keys if action.keys else ((action.key,) if action.key else ())
            tokens = [
                _map_xdotool_key(part)
                for item in raw
                for part in str(item).split("+")
                if part.strip()
            ]
            if not tokens:
                return None
            return f"xdotool key -- {shlex.quote('+'.join(tokens))}"
        return None

    def _build_macos_guest_action_cmd(self, action: ComputerAction) -> Optional[str]:
        verb = action.verb.strip().lower()
        layout = self.layout()
        if verb == "click" and action.point is not None:
            gx, gy = layout.norm_to_global_point(action.point)
            return f"cliclick c:{int(round(gx))},{int(round(gy))}"
        if verb == "double_click" and action.point is not None:
            gx, gy = layout.norm_to_global_point(action.point)
            return f"cliclick dc:{int(round(gx))},{int(round(gy))}"
        if verb == "right_click" and action.point is not None:
            gx, gy = layout.norm_to_global_point(action.point)
            return f"cliclick rc:{int(round(gx))},{int(round(gy))}"
        if verb == "move" and action.point is not None:
            gx, gy = layout.norm_to_global_point(action.point)
            return f"cliclick m:{int(round(gx))},{int(round(gy))}"
        if verb == "drag" and action.point is not None and action.end_point is not None:
            sx, sy = layout.norm_to_global_point(action.point)
            ex, ey = layout.norm_to_global_point(action.end_point)
            return (
                f"cliclick dd:{int(round(sx))},{int(round(sy))} "
                f"du:{int(round(ex))},{int(round(ey))}"
            )
        if verb in ("type", "paste") and action.text:
            return f"cliclick t:{shlex.quote(action.text)}"
        if verb == "launch" and (action.app_name or action.text):
            target = (action.app_name or action.text).strip()
            return f"open -a {shlex.quote(target)}"
        return None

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
                delivered_via=f"sandbox_{self.backend}",
                message=f"wait:{int(round(delay_s * 1000))}ms",
                metadata={"attempted": True},
            )

        sb = self._ensure_started()
        cmd = (
            self._build_macos_guest_action_cmd(action)
            if self._is_macos_guest(sb)
            else self._build_x11_action_cmd(action)
        )
        if not cmd:
            return ActionResult(success=False, message=f"unsupported_verb:{verb}")

        res = _run_coro_sync(sb.run_command(cmd, timeout=15.0))
        ok = getattr(res, "exit_code", 1) == 0
        return ActionResult(
            success=ok,
            delivered_via=f"sandbox_{self.backend}" if ok else "",
            message=f"{self.backend}:{verb}" if ok else (getattr(res, "stderr", "") or getattr(res, "error", "exec_failed")),
            metadata={
                "attempted": True,
                "exit_code": getattr(res, "exit_code", None),
                "backend": self.backend,
            },
        )

    def release_all_modifiers(self) -> None:
        if self._sandbox is None or not self._started:
            return
        if self._is_macos_guest(self._sandbox):
            return
        try:
            _run_coro_sync(
                self._sandbox.run_command(
                    "xdotool keyup Shift_L Shift_R Control_L Control_R Alt_L Alt_R Super_L Super_R",
                    timeout=5.0,
                )
            )
        except Exception as exc:
            logger.debug("Sandbox release_all_modifiers failed: %s", exc)

    def frontmost_app(self) -> Tuple[Optional[int], str]:
        if self._sandbox is None:
            return (None, "")
        sb = self._sandbox
        if not (sb.get_status().get("running", False) if hasattr(sb, "get_status") else self._started):
            return (None, "")
        try:
            if self._is_macos_guest(sb):
                cmd = (
                    "osascript -e 'tell application \"System Events\" to get {unix id, name} "
                    "of first application process whose frontmost is true'"
                )
                res = _run_coro_sync(sb.run_command(cmd, timeout=5.0))
                if getattr(res, "exit_code", 1) == 0 and res.stdout.strip():
                    parts = [p.strip() for p in res.stdout.strip().split(",", 1)]
                    pid_val = int(parts[0]) if parts[0].isdigit() else None
                    name_val = parts[1] if len(parts) > 1 else ""
                    return (pid_val, name_val)
                return (None, "")

            return self._x11_label("wid=$(xdotool getactivewindow 2>/dev/null)")
        except Exception as exc:
            logger.debug("Sandbox frontmost_app query failed: %s", exc)
        return (None, "")

    def _x11_label(self, set_wid: str) -> Tuple[Optional[int], str]:
        """Process id and name of the guest's X11 window that ``set_wid`` puts in ``$wid``."""
        cmd = (
            f"{set_wid} && "
            'echo "$(xdotool getwindowpid "$wid" 2>/dev/null)|$(xdotool getwindowname "$wid" 2>/dev/null)"'
        )
        try:
            res = _run_coro_sync(self._sandbox.run_command(cmd, timeout=5.0))
            if getattr(res, "exit_code", 1) == 0 and "|" in res.stdout:
                pid_s, name_s = res.stdout.strip().split("|", 1)
                return (int(pid_s) if pid_s.strip().isdigit() else None, name_s.strip())
        except Exception as exc:
            logger.debug("Sandbox window query failed: %s", exc)
        return (None, "")

    @property
    def window_at_is_guess(self) -> bool:
        """A macOS guest only names the app in front, not the window at a point."""
        return self._sandbox is not None and self._is_macos_guest(self._sandbox)

    def window_at(
        self,
        point: NormPoint,
        display_id: Optional[str] = None,
    ) -> Tuple[Optional[int], str]:
        """The window under ``point`` in the guest; ``(None, "")`` when it cannot be told."""
        if self._sandbox is None or self.window_at_is_guess:
            return self.frontmost_app()
        gx, gy = self.layout().norm_to_global_point(point)
        where = XDOTOOL_WINDOW_AT.format(x=int(round(gx)), y=int(round(gy)))
        res = self._x11_label(f"wid=$(xdotool {where} 2>/dev/null | sed -n s/^WINDOW=//p); [ -n \"$wid\" ]")
        front = self.frontmost_app()
        # A menu of the app in front is a window of its own, with its own name.
        return front if res[0] is not None and res[0] == front[0] else res

    def close(self) -> None:
        if self._sandbox is not None and self.auto_stop and (self._owns_sandbox or self._started):
            try:
                _run_coro_sync(self._sandbox.stop())
            except Exception as exc:
                logger.debug("Sandbox stop failed during driver close: %s", exc)
            finally:
                self._started = False
        super().close()


__all__ = [
    "SandboxComputerDriver",
]
