"""Structured telemetry for Computer Use capture, gating, latency, and tokens.

Records operational KPIs and publishes structured events to
``praisonaiagents.bus.EventBus`` when an event bus is attached.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


def _series_stats(values: List[float]) -> Dict[str, Any]:
    if not values:
        return {"count": 0, "mean": 0.0, "min": 0.0, "max": 0.0, "p95": 0.0, "last": 0.0}
    ordered = sorted(values)
    n = len(ordered)
    p95_idx = min(n - 1, int(round(0.95 * (n - 1))))
    return {
        "count": n,
        "mean": sum(ordered) / n,
        "min": ordered[0],
        "max": ordered[-1],
        "p95": ordered[p95_idx],
        "last": values[-1],
    }


class ComputerTelemetry:
    """Thread-safe metrics collector with optional ``EventBus`` publishing."""

    def __init__(
        self,
        event_bus: Any = None,
        session_id: str = "",
        *,
        max_samples: int = 1000,
    ) -> None:
        self._event_bus = event_bus
        self.session_id = session_id
        self._max_samples = max(1, int(max_samples))
        self._lock = threading.Lock()

        self._capture_ms: List[float] = []
        self._a11y_snapshot_ms: List[float] = []
        self._ttfa_ms: List[float] = []
        self._stop_ack_ms: List[float] = []

        self._frames_evaluated: int = 0
        self._frames_dropped: int = 0
        self._stale_fence_drops: int = 0
        self._ws_reconnect_count: int = 0

        self._idle_tokens: float = 0.0
        self._idle_seconds: float = 0.0
        self._active_tokens: float = 0.0
        self._active_seconds: float = 0.0

    def _append_bounded(self, buf: List[float], value: float) -> None:
        buf.append(float(value))
        if len(buf) > self._max_samples:
            del buf[: len(buf) - self._max_samples]

    def _emit(self, metric: str, payload: Dict[str, Any]) -> None:
        bus = self._event_bus
        if bus is None:
            return
        data = {"session_id": self.session_id, "metric": metric, **payload}
        try:
            bus.publish(
                f"computer.telemetry.{metric}",
                data,
                source="praisonai.computer.telemetry",
            )
        except Exception as exc:
            logger.debug("Failed to publish telemetry event %s: %s", metric, exc)

    def record_capture_ms(self, ms: float) -> None:
        """Record display capture latency in milliseconds."""
        with self._lock:
            self._append_bounded(self._capture_ms, ms)
        self._emit("capture_ms", {"value": float(ms)})

    def record_frame_gate(self, *, emitted: bool, reason: str = "") -> None:
        """Record a FrameGate decision to compute ``frame_gate_drop_pct``."""
        with self._lock:
            self._frames_evaluated += 1
            if not emitted:
                self._frames_dropped += 1
            drop_pct = self._compute_drop_pct_locked()
        self._emit(
            "frame_gate_drop_pct",
            {"emitted": bool(emitted), "reason": reason, "drop_pct": drop_pct},
        )

    def record_a11y_snapshot_ms(self, ms: float) -> None:
        """Record accessibility snapshot latency in milliseconds."""
        with self._lock:
            self._append_bounded(self._a11y_snapshot_ms, ms)
        self._emit("a11y_snapshot_ms", {"value": float(ms)})

    def record_ttfa_ms(self, ms: float) -> None:
        """Record time-to-first-action latency in milliseconds."""
        with self._lock:
            self._append_bounded(self._ttfa_ms, ms)
        self._emit("ttfa_ms", {"value": float(ms)})

    def record_stop_ack_ms(self, ms: float) -> None:
        """Record async stop acknowledgement latency in milliseconds."""
        with self._lock:
            self._append_bounded(self._stop_ack_ms, ms)
        self._emit("stop_ack_ms", {"value": float(ms)})

    def record_stale_fence_drop(
        self, expected: Optional[int] = None, received: Optional[int] = None
    ) -> None:
        """Increment stale generation-fence drop counter."""
        with self._lock:
            self._stale_fence_drops += 1
            count = self._stale_fence_drops
        self._emit(
            "stale_fence_drops",
            {"count": count, "expected": expected, "received": received},
        )

    def record_ws_reconnect(self, reason: str = "") -> None:
        """Increment WebSocket reconnect counter."""
        with self._lock:
            self._ws_reconnect_count += 1
            count = self._ws_reconnect_count
        self._emit("ws_reconnect_count", {"count": count, "reason": reason})

    def record_tokens(
        self,
        tokens: int | float,
        *,
        active: bool,
        duration_s: float = 60.0,
    ) -> None:
        """Record token consumption during idle or active streaming windows."""
        dur = max(0.0, float(duration_s))
        tok = max(0.0, float(tokens))
        with self._lock:
            if active:
                self._active_tokens += tok
                self._active_seconds += dur
                rate = self._rate_per_min(self._active_tokens, self._active_seconds)
                metric = "tokens_per_min_active"
            else:
                self._idle_tokens += tok
                self._idle_seconds += dur
                rate = self._rate_per_min(self._idle_tokens, self._idle_seconds)
                metric = "tokens_per_min_idle"
        self._emit(metric, {"tokens": tok, "duration_s": dur, "tokens_per_min": rate})

    @staticmethod
    def _rate_per_min(tokens: float, seconds: float) -> float:
        if seconds <= 0.0:
            return 0.0
        return (tokens / seconds) * 60.0

    def _compute_drop_pct_locked(self) -> float:
        if self._frames_evaluated == 0:
            return 0.0
        return (self._frames_dropped / self._frames_evaluated) * 100.0

    def summary(self) -> Dict[str, Any]:
        """Return a snapshot dictionary of all Computer Use telemetry KPIs."""
        with self._lock:
            return {
                "session_id": self.session_id,
                "capture_ms": _series_stats(self._capture_ms),
                "frame_gate_drop_pct": self._compute_drop_pct_locked(),
                "frames_evaluated": self._frames_evaluated,
                "frames_dropped": self._frames_dropped,
                "a11y_snapshot_ms": _series_stats(self._a11y_snapshot_ms),
                "ttfa_ms": _series_stats(self._ttfa_ms),
                "stop_ack_ms": _series_stats(self._stop_ack_ms),
                "stale_fence_drops": self._stale_fence_drops,
                "ws_reconnect_count": self._ws_reconnect_count,
                "tokens_per_min_idle": self._rate_per_min(
                    self._idle_tokens, self._idle_seconds
                ),
                "tokens_per_min_active": self._rate_per_min(
                    self._active_tokens, self._active_seconds
                ),
            }


__all__ = ["ComputerTelemetry"]
