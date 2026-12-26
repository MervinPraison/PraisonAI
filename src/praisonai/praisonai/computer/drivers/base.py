"""Base computer driver and deterministic MockComputerDriver for CI testing."""

from __future__ import annotations

import logging
import struct
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from praisonaiagents.computer.protocols import (
    A11yNode,
    A11yTree,
    ActionResult,
    ComputerAction,
    ComputerDriverProtocol,
    DisplayGeometry,
    FrameEnvelope,
    NormPoint,
    NormRect,
)
from praisonai.computer.geometry import DisplayFrameFence, DisplayLayout
from praisonai.computer.privacy import PrivacyGuard, redact_a11y_tree

logger = logging.getLogger(__name__)


def _parse_png_dimensions(png_bytes: bytes) -> Tuple[int, int]:
    """Read ``(width, height)`` from a PNG IHDR chunk without Pillow."""
    if len(png_bytes) >= 24 and png_bytes[:8] == b"\x89PNG\r\n\x1a\n":
        w, h = struct.unpack(">II", png_bytes[16:24])
        return int(w), int(h)
    return 0, 0


def default_mock_display() -> DisplayGeometry:
    """Return a standard Retina 1440x900@2x primary display."""
    return DisplayGeometry(
        display_id="display-0",
        x=0.0,
        y=0.0,
        width_pt=1440.0,
        height_pt=900.0,
        width_px=2880,
        height_px=1800,
        scale_factor=2.0,
        is_primary=True,
    )


class BaseComputerDriver:
    """Shared scaffolding for OS and IPC implementations of ``ComputerDriverProtocol``."""

    def __init__(
        self,
        *,
        privacy_guard: Optional[PrivacyGuard] = None,
        fence: Optional[DisplayFrameFence] = None,
    ) -> None:
        self.privacy_guard = privacy_guard or PrivacyGuard()
        self.fence = fence or DisplayFrameFence(initial=1)
        self._closed: bool = False

    def list_displays(self) -> List[DisplayGeometry]:
        raise NotImplementedError

    def layout(self) -> DisplayLayout:
        """Build a ``DisplayLayout`` from current displays."""
        return DisplayLayout(self.list_displays())

    def capture_frame(
        self,
        display_id: Optional[str] = None,
        app_scope: Optional[Sequence[str]] = None,
    ) -> FrameEnvelope:
        raise NotImplementedError

    def snapshot_a11y(
        self,
        pid: Optional[int] = None,
        redact_secrets: bool = True,
    ) -> A11yTree:
        raise NotImplementedError

    def execute_action(self, action: ComputerAction) -> ActionResult:
        raise NotImplementedError

    def release_all_modifiers(self) -> None:
        raise NotImplementedError

    def frontmost_app(self) -> Tuple[Optional[int], str]:
        raise NotImplementedError

    def window_at(
        self,
        point: NormPoint,
        display_id: Optional[str] = None,
    ) -> Tuple[Optional[int], str]:
        raise NotImplementedError

    def is_secure_input_active(self) -> bool:
        return False

    def close(self) -> None:
        self._closed = True

    def __enter__(self) -> "BaseComputerDriver":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class LayoutFencedDriver(BaseComputerDriver):
    """Driver that refuses an action when the display layout changed after its frame."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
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

    def _action_rungs(
        self, action: ComputerAction, layout: Optional[Any], display_id: Optional[str]
    ) -> Tuple[Any, ...]:
        """Return the ``(name, call)`` ways to deliver ``action``, in the order to try."""
        raise NotImplementedError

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
            self._action_rungs(action, validated_layout, display_id)
        )


class MockComputerDriver(BaseComputerDriver):
    """100% deterministic in-memory driver implementing ``ComputerDriverProtocol``.

    Supports deterministic synthetic frames, configurable A11y trees, action
    recording, simulated occluder windows, secure-input toggling, modifier
    tracking, and generation-fence validation.
    """

    def __init__(
        self,
        *,
        displays: Optional[Sequence[DisplayGeometry]] = None,
        frame_width: int = 32,
        frame_height: int = 20,
        frontmost: Tuple[Optional[int], str] = (1001, "Safari"),
        a11y_tree: Optional[A11yTree] = None,
        secure_input: bool = False,
        privacy_guard: Optional[PrivacyGuard] = None,
        fence: Optional[DisplayFrameFence] = None,
    ) -> None:
        super().__init__(privacy_guard=privacy_guard, fence=fence)
        self._displays: List[DisplayGeometry] = list(
            displays if displays else (default_mock_display(),)
        )
        self._frame_width = int(frame_width)
        self._frame_height = int(frame_height)
        self._frontmost: Tuple[Optional[int], str] = frontmost
        self._secure_input: bool = bool(secure_input)
        self._a11y_tree: A11yTree = a11y_tree or self._default_a11y_tree()
        self._frame_bytes: Optional[bytes] = None
        self._frame_counter: int = 0
        self._occluders: List[Tuple[NormRect, int, str, Optional[str]]] = []
        self.executed_actions: List[ComputerAction] = []
        self.held_modifiers: Set[str] = set()
        self.modifier_release_count: int = 0

    @staticmethod
    def _default_a11y_tree() -> A11yTree:
        return A11yTree(
            nodes=(
                A11yNode(
                    ref_id="btn-1",
                    role="AXButton",
                    name="Continue",
                    bounds=NormRect(x=400.0, y=450.0, width=200.0, height=80.0),
                    enabled=True,
                    pid=1001,
                ),
                A11yNode(
                    ref_id="pwd-1",
                    role="AXSecureTextField",
                    name="Password",
                    value="s3cr3t-password",
                    bounds=NormRect(x=300.0, y=300.0, width=400.0, height=60.0),
                    enabled=True,
                    secure=True,
                    pid=1001,
                ),
            ),
            app_name="Safari",
            bundle_id="com.apple.Safari",
            pid=1001,
        )

    def set_frontmost_app(self, pid: Optional[int], app_name: str) -> None:
        self._frontmost = (pid, app_name)

    def set_a11y_tree(self, tree: A11yTree) -> None:
        self._a11y_tree = tree

    def set_secure_input(self, active: bool) -> None:
        self._secure_input = bool(active)

    def set_frame_bytes(self, raw_rgb: bytes, width: int, height: int) -> None:
        self._frame_bytes = bytes(raw_rgb)
        self._frame_width = int(width)
        self._frame_height = int(height)

    def add_occluder(
        self,
        rect: NormRect,
        app_name: str,
        pid: int = 9999,
        display_id: Optional[str] = None,
    ) -> None:
        self._occluders.append((rect.clamped(), int(pid), app_name, display_id))

    def clear_occluders(self) -> None:
        self._occluders.clear()

    def list_displays(self) -> List[DisplayGeometry]:
        return list(self._displays)

    def capture_frame(
        self,
        display_id: Optional[str] = None,
        app_scope: Optional[Sequence[str]] = None,
    ) -> FrameEnvelope:
        layout = self.layout()
        geom = layout.get_display(display_id)
        self._frame_counter += 1

        if self._frame_bytes is not None:
            raw = self._frame_bytes
        else:
            # Deterministic RGB gradient tied to display_id.
            w, h = self._frame_width, self._frame_height
            buf = bytearray(w * h * 3)
            seed = sum(ord(c) for c in geom.display_id) % 256
            for y in range(h):
                for x in range(w):
                    off = (y * w + x) * 3
                    buf[off] = (x * 7 + seed) % 256
                    buf[off + 1] = (y * 11 + seed) % 256
                    buf[off + 2] = ((x + y) * 5 + seed) % 256
            raw = bytes(buf)

        return FrameEnvelope(
            image_bytes=raw,
            mime_type="image/x-raw-rgb",
            width=self._frame_width,
            height=self._frame_height,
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
        tree = self._a11y_tree
        if pid is not None and tree.pid is not None and tree.pid != pid:
            tree = A11yTree(nodes=(), app_name="", bundle_id="", pid=pid)
        return redact_a11y_tree(tree) if redact_secrets else tree

    def execute_action(self, action: ComputerAction) -> ActionResult:
        if not self.fence.validate(action.generation_id):
            return ActionResult(
                success=False,
                message="stale_generation_id",
                stale_fence=True,
                blocked_reason="stale_fence",
            )

        if self._secure_input:
            return ActionResult(
                success=False,
                message="secure_input_active",
                blocked_reason="secure_input_active",
            )

        self.executed_actions.append(action)

        verb = action.verb.strip().lower()
        if verb == "key_down" and action.key:
            self.held_modifiers.add(action.key.lower())
        elif verb == "key_up" and action.key:
            self.held_modifiers.discard(action.key.lower())

        delivered_via = "mock_a11y" if action.target_ref else "mock_hid"
        return ActionResult(
            success=True,
            message=f"executed:{verb}",
            delivered_via=delivered_via,
            metadata={"action_index": len(self.executed_actions) - 1},
        )

    def release_all_modifiers(self) -> None:
        self.held_modifiers.clear()
        self.modifier_release_count += 1

    def frontmost_app(self) -> Tuple[Optional[int], str]:
        return self._frontmost

    def window_at(
        self,
        point: NormPoint,
        display_id: Optional[str] = None,
    ) -> Tuple[Optional[int], str]:
        pt = point.clamped()
        for rect, pid, app_name, occ_display_id in reversed(self._occluders):
            if occ_display_id is not None:
                if display_id is not None:
                    if occ_display_id != display_id:
                        continue
                else:
                    primary = next(
                        (d.display_id for d in self._displays if d.is_primary),
                        self._displays[0].display_id if self._displays else None,
                    )
                    if primary is not None and occ_display_id != primary:
                        continue
            if (
                rect.x <= pt.x <= rect.x + rect.width
                and rect.y <= pt.y <= rect.y + rect.height
            ):
                return (pid, app_name)
        return self._frontmost

    def is_secure_input_active(self) -> bool:
        return self._secure_input


# Static assertion helper: MockComputerDriver satisfies ComputerDriverProtocol.
_PROTOCOL_CHECK: type[ComputerDriverProtocol] = ComputerDriverProtocol


__all__ = [
    "BaseComputerDriver",
    "LayoutFencedDriver",
    "MockComputerDriver",
    "default_mock_display",
]
