"""Physical human preemption controller and crash-safe modifier release.

Detects physical Double-Esc, physical mouse movement exceeding sensitivity /
controller drift budgets, or Windows keyboard state (ignoring gamepad VKs)
while ignoring synthetic HID events carrying our own ``event_tag`` and
Karabiner device-dependent modifier bits.

On preemption, records ``last_interrupt_ntp_ms`` (for stale-context gating),
cancels active queues, releases all held modifier keys, triggers
``InterruptController.request(reason)``, and optionally delivers a
``SteeringPriority.INTERRUPT`` message.
"""

from __future__ import annotations

import atexit
import logging
import math
import threading
import time
from enum import Enum
from typing import Any, Callable, Iterable, List, Optional, Tuple, Union

logger = logging.getLogger(__name__)

DEFAULT_SYNTHETIC_EVENT_TAG: int = 0x50524149  # "PRAI"
_ESC_KEYS = frozenset({"esc", "escape", "key.esc", "53", "0x35", "\x1b"})

# Controller drift budget (px/s) and absolute hard movement cap (px).
CONTROLLER_DRIFT_BUDGET_PX_S: float = 25.0
MOVEMENT_HARD_CAP_PX: float = 64.0

# Windows virtual-key range reserved for gamepad inputs (0xC3..0xDA inclusive).
WINDOWS_GAMEPAD_VK_MIN: int = 0xC3
WINDOWS_GAMEPAD_VK_MAX: int = 0xDA
WINDOWS_GAMEPAD_VKS: frozenset[int] = frozenset(
    range(WINDOWS_GAMEPAD_VK_MIN, WINDOWS_GAMEPAD_VK_MAX + 1)
)

# macOS Quartz/AppKit device-independent modifier flags (bits 16..23):
# AlphaShift, Shift, Control, Alternate, Command, NumericPad, Help, SecondaryFn.
# Strips low 16-bit device-dependent bits set by Karabiner-Elements and high bits.
DEVICE_INDEPENDENT_MODIFIER_MASK: int = 0x00FF0000


class TakeoverSensitivity(float, Enum):
    """Physical pointer takeover thresholds in pixels."""

    sensitive = 5.0
    standard = 10.0
    controller = 16.0
    SENSITIVE = 5.0
    STANDARD = 10.0
    CONTROLLER = 16.0

    @classmethod
    def coerce(cls, value: Union["TakeoverSensitivity", str, float]) -> "TakeoverSensitivity":
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            key = value.strip().lower()
            if key in ("sensitive", "standard", "controller"):
                return cls[key]
            raise ValueError(f"Unknown TakeoverSensitivity: {value!r}")
        return cls(float(value))


def filter_device_independent_modifiers(flags: int) -> int:
    """Mask ``flags`` to macOS device-independent modifier bits (Karabiner-safe).

    Strips low 16-bit device-dependent flags (e.g. ``NX_DEVICELCMDKEYMASK`` or
    Karabiner virtual HID bits) as well as non-modifier high bits.
    """
    return int(flags) & DEVICE_INDEPENDENT_MODIFIER_MASK


def wait_for_key_release(
    is_held_fn: Callable[[], bool],
    timeout_ms: int = 600,
    *,
    poll_interval_ms: int = 10,
    clock: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> bool:
    """Poll ``is_held_fn()`` until no physical key is held or ``timeout_ms`` elapses.

    Returns ``True`` if keys were released within ``timeout_ms``, else ``False``.
    """
    deadline = float(clock()) + max(0.0, float(timeout_ms)) / 1000.0
    step_s = max(0.001, float(poll_interval_ms) / 1000.0)
    while True:
        try:
            if not is_held_fn():
                return True
        except Exception as exc:
            logger.debug("wait_for_key_release probe failed: %s", exc)
            return False
        now = float(clock())
        remaining = deadline - now
        if remaining <= 0.0:
            return False
        sleep_fn(min(step_s, remaining))


def _is_escape_key(key: Any) -> bool:
    if isinstance(key, int):
        return key == 53 or key == 0x1B
    return str(key).strip().lower() in _ESC_KEYS


def _default_ntp_ms() -> int:
    return int(time.time() * 1000)


class PreemptionController:
    """Monitors physical user input to immediately preempt synthetic control."""

    def __init__(
        self,
        interrupt_controller: Any = None,
        steer_callback: Optional[Callable[[Any], Any]] = None,
        release_modifiers: Optional[Callable[[], Any]] = None,
        double_esc_window_s: float = 1.0,
        mouse_travel_px: float = 30.0,
        *,
        sensitivity: Union[TakeoverSensitivity, str] = TakeoverSensitivity.standard,
        drift_budget_px_s: float = CONTROLLER_DRIFT_BUDGET_PX_S,
        hard_cap_px: float = MOVEMENT_HARD_CAP_PX,
        event_tag: Any = DEFAULT_SYNTHETIC_EVENT_TAG,
        clock: Callable[[], float] = time.monotonic,
        ntp_clock_ms: Callable[[], int] = _default_ntp_ms,
        register_atexit: bool = True,
    ) -> None:
        self.interrupt_controller = interrupt_controller
        self.steer_callback = steer_callback
        self.release_modifiers = release_modifiers
        self.double_esc_window_s = float(double_esc_window_s)
        self.mouse_travel_px = float(mouse_travel_px)
        self.sensitivity = TakeoverSensitivity.coerce(sensitivity)
        self.drift_budget_px_s = max(0.0, float(drift_budget_px_s))
        self.hard_cap_px = max(1.0, float(hard_cap_px))
        self.event_tag = event_tag
        self._clock = clock
        self._ntp_clock_ms = ntp_clock_ms

        self._lock = threading.Lock()
        self._last_esc_ts: Optional[float] = None
        self._last_mouse_pos: Optional[Tuple[float, float]] = None
        self._cumulative_mouse_px: float = 0.0
        self._watch_anchor: Optional[Tuple[float, float, float]] = None
        self._preempted: bool = False
        self._last_reason: str = ""
        self._preempt_count: int = 0
        self._last_interrupt_ntp_ms: int = 0
        self._cancel_callbacks: List[Callable[[str], Any]] = []
        self._atexit_registered: bool = False

        if register_atexit and self.release_modifiers is not None:
            atexit.register(self._safe_release_modifiers)
            self._atexit_registered = True

    @property
    def is_preempted(self) -> bool:
        with self._lock:
            return self._preempted

    @property
    def last_reason(self) -> str:
        with self._lock:
            return self._last_reason

    @property
    def preempt_count(self) -> int:
        with self._lock:
            return self._preempt_count

    @property
    def cumulative_mouse_px(self) -> float:
        with self._lock:
            return self._cumulative_mouse_px

    @property
    def last_interrupt_ntp_ms(self) -> int:
        """Wall-clock millisecond timestamp of the most recent ``preempt()`` call."""
        with self._lock:
            return self._last_interrupt_ntp_ms

    def is_stale_context(self, capture_ntp_ms: int) -> bool:
        """Return True if a frame/context captured at ``capture_ntp_ms`` predates the last interrupt."""
        with self._lock:
            last_ts = self._last_interrupt_ntp_ms
        if last_ts <= 0:
            return False
        return int(capture_ntp_ms) < last_ts

    def register_cancel_callback(self, callback: Callable[[str], Any]) -> None:
        """Register a queue-cancellation callback invoked on preemption."""
        with self._lock:
            self._cancel_callbacks.append(callback)

    def reset(self) -> None:
        """Reset preemption state and movement accumulators for a new run."""
        with self._lock:
            self._last_esc_ts = None
            self._last_mouse_pos = None
            self._cumulative_mouse_px = 0.0
            self._watch_anchor = None
            self._preempted = False
            self._last_reason = ""

    def close(self) -> None:
        """Release modifiers and unregister the atexit handler."""
        self._safe_release_modifiers()
        if self._atexit_registered:
            try:
                atexit.unregister(self._safe_release_modifiers)
            except Exception as exc:
                logger.debug("atexit.unregister failed during close: %s", exc)
            self._atexit_registered = False

    def _safe_release_modifiers(self) -> None:
        cb = self.release_modifiers
        if cb is None:
            return
        try:
            cb()
        except Exception as exc:
            logger.warning("Failed to release modifiers during preemption/exit: %s", exc)

    def _is_own_synthetic(self, synthetic_tag: Any) -> bool:
        return synthetic_tag is not None and synthetic_tag == self.event_tag

    def on_physical_key(self, key: Any, synthetic_tag: Any = None) -> bool:
        """Process a key-down event; return True if Double-Esc triggered preemption."""
        if self._is_own_synthetic(synthetic_tag):
            return False
        if not _is_escape_key(key):
            return False

        now = float(self._clock())
        trigger = False
        with self._lock:
            if (
                self._last_esc_ts is not None
                and (now - self._last_esc_ts) <= self.double_esc_window_s
            ):
                self._last_esc_ts = None
                trigger = True
            else:
                self._last_esc_ts = now

        if trigger:
            self.preempt("double_esc")
            return True
        return False

    def on_windows_vk_state(self, held_vks: Iterable[int]) -> bool:
        """Evaluate held Windows virtual keys, skipping gamepad VKs ``0xC3..0xDA``.

        Triggers preemption and returns ``True`` if any non-gamepad physical key
        is held; ignores gamepad/controller VKs to avoid false takeovers.
        """
        non_gamepad = [
            int(vk)
            for vk in held_vks
            if not (WINDOWS_GAMEPAD_VK_MIN <= int(vk) <= WINDOWS_GAMEPAD_VK_MAX)
        ]
        if not non_gamepad:
            return False
        self.preempt("physical_key_takeover")
        return True

    def watch_movement(
        self,
        x: float,
        y: float,
        now: Optional[float] = None,
        *,
        synthetic_tag: Any = None,
    ) -> bool:
        """Sensitivity-aware pointer watcher with 25 px/s controller drift budget & 64 px hard cap."""
        if self._is_own_synthetic(synthetic_tag):
            return False

        fx, fy = float(x), float(y)
        t = float(self._clock() if now is None else now)
        trigger = False
        with self._lock:
            if self._watch_anchor is None:
                self._watch_anchor = (fx, fy, t)
                return False
            ax, ay, at = self._watch_anchor
            dist = math.hypot(fx - ax, fy - ay)
            dt = max(0.0, t - at)
            base_px = float(self.sensitivity)
            if self.sensitivity == TakeoverSensitivity.controller:
                allowed = min(self.hard_cap_px, base_px + self.drift_budget_px_s * dt)
            else:
                allowed = min(self.hard_cap_px, base_px)
            if dist >= self.hard_cap_px or dist >= allowed:
                trigger = True

        if trigger:
            self.preempt("physical_mouse_takeover")
            return True
        return False

    def on_physical_mouse_move(
        self, x: float, y: float, synthetic_tag: Any = None
    ) -> bool:
        """Process a mouse-move event; return True if travel threshold triggered preemption."""
        if self._is_own_synthetic(synthetic_tag):
            return False

        fx, fy = float(x), float(y)
        trigger = False
        with self._lock:
            if self._last_mouse_pos is not None:
                dx = fx - self._last_mouse_pos[0]
                dy = fy - self._last_mouse_pos[1]
                self._cumulative_mouse_px += math.hypot(dx, dy)
            self._last_mouse_pos = (fx, fy)
            if self._cumulative_mouse_px >= self.mouse_travel_px:
                trigger = True

        if trigger:
            self.preempt("physical_mouse_takeover")
            return True
        return False

    def preempt(self, reason: str) -> None:
        """Immediately halt synthetic execution and hand control back to the human."""
        now_ntp_ms = int(self._ntp_clock_ms())
        with self._lock:
            self._preempted = True
            self._last_reason = reason
            self._preempt_count += 1
            if now_ntp_ms > self._last_interrupt_ntp_ms:
                self._last_interrupt_ntp_ms = now_ntp_ms
            cancel_cbs = list(self._cancel_callbacks)

        logger.info("Computer preemption triggered: %s (ntp_ms=%d)", reason, now_ntp_ms)

        for cb in cancel_cbs:
            try:
                cb(reason)
            except Exception as exc:
                logger.warning("Preemption cancel callback failed: %s", exc)

        self._safe_release_modifiers()

        if self.interrupt_controller is not None:
            try:
                self.interrupt_controller.request(reason)
            except Exception as exc:
                logger.warning("InterruptController.request failed: %s", exc)

        if self.steer_callback is not None:
            try:
                from praisonaiagents.agent.protocols import (
                    SteeringMessage,
                    SteeringPriority,
                )

                msg = SteeringMessage(
                    content=f"User preempted computer control ({reason}). Stop and await instructions.",
                    priority=SteeringPriority.INTERRUPT,
                    metadata={
                        "reason": reason,
                        "source": "preemption",
                        "interrupt_ntp_ms": now_ntp_ms,
                    },
                )
                self.steer_callback(msg)
            except Exception as exc:
                logger.warning("Preemption steer_callback failed: %s", exc)


__all__ = [
    "DEFAULT_SYNTHETIC_EVENT_TAG",
    "CONTROLLER_DRIFT_BUDGET_PX_S",
    "MOVEMENT_HARD_CAP_PX",
    "WINDOWS_GAMEPAD_VK_MIN",
    "WINDOWS_GAMEPAD_VK_MAX",
    "WINDOWS_GAMEPAD_VKS",
    "DEVICE_INDEPENDENT_MODIFIER_MASK",
    "TakeoverSensitivity",
    "filter_device_independent_modifiers",
    "wait_for_key_release",
    "PreemptionController",
]
