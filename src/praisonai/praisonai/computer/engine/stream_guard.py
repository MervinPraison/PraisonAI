"""Streaming line-prefix retry guard and same-frame idempotency lock."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from typing import Callable, Dict, List, Optional, Set

from praisonaiagents.computer.protocols import ComputerAction

logger = logging.getLogger(__name__)


class StreamDivergedError(RuntimeError):
    """Raised when a retried LLM stream diverges from already-committed prefix bytes."""


class StreamGuard:
    """Tracks ``(attempt, offset)`` stream chunks and prevents executing split plans."""

    def __init__(self, max_pending: int = 256) -> None:
        if max_pending <= 0:
            raise ValueError("max_pending must be > 0")
        self.max_pending = int(max_pending)
        self._attempt: int = 0
        self._committed_text: str = ""
        self._attempt_buffer: str = ""
        self._emitted_offset: int = 0
        self._pending_lines: int = 0
        self._pending: Dict[int, str] = {}

    @property
    def attempt(self) -> int:
        return self._attempt

    @property
    def committed_offset(self) -> int:
        return len(self._committed_text)

    @property
    def pending_count(self) -> int:
        return len(self._pending)

    def reset(self) -> None:
        self._attempt = 0
        self._committed_text = ""
        self._attempt_buffer = ""
        self._emitted_offset = 0
        self._pending_lines = 0
        self._pending.clear()

    def _merge_at_offset(self, offset: int, chunk: str) -> None:
        """Append ``chunk`` at ``offset <= len(self._attempt_buffer)``, verifying overlap."""
        buf_len = len(self._attempt_buffer)
        if offset < buf_len:
            overlap_end = min(buf_len, offset + len(chunk))
            existing = self._attempt_buffer[offset:overlap_end]
            incoming = chunk[: overlap_end - offset]
            if existing != incoming:
                raise StreamDivergedError(
                    f"Retried chunk diverged at offset {offset}: {incoming!r} != {existing!r}"
                )
            chunk = chunk[overlap_end - offset :]
        if chunk:
            self._attempt_buffer += chunk

    def _drain_pending(self) -> None:
        """Drain buffered out-of-order chunks as soon as contiguous prefix fills."""
        while self._pending:
            ready_offsets = sorted(
                off for off in self._pending if off <= len(self._attempt_buffer)
            )
            if not ready_offsets:
                break
            for off in ready_offsets:
                pending_chunk = self._pending.pop(off)
                self._merge_at_offset(off, pending_chunk)

    def feed(
        self,
        chunk: str,
        *,
        attempt: Optional[int] = None,
        offset: Optional[int] = None,
    ) -> List[str]:
        """Ingest one text chunk and return newly completed, verified lines."""
        eff_attempt = self._attempt if attempt is None else int(attempt)
        if eff_attempt < self._attempt:
            raise StreamDivergedError(
                f"Stale stream attempt {eff_attempt} < active attempt {self._attempt}"
            )
        if eff_attempt > self._attempt:
            self._attempt = eff_attempt
            self._attempt_buffer = ""
            self._pending.clear()

        if offset is not None:
            if offset < 0:
                raise ValueError(f"offset must be >= 0 (got {offset})")
            if offset > len(self._attempt_buffer):
                if offset in self._pending:
                    existing = self._pending[offset]
                    overlap_len = min(len(existing), len(chunk))
                    if existing[:overlap_len] != chunk[:overlap_len]:
                        raise StreamDivergedError(
                            f"Conflicting out-of-order chunk at offset {offset}: "
                            f"{chunk[:overlap_len]!r} != {existing[:overlap_len]!r}"
                        )
                    if len(chunk) > len(existing):
                        self._pending[offset] = chunk
                else:
                    if len(self._pending) >= self.max_pending:
                        raise StreamDivergedError(
                            f"StreamGuard out-of-order buffer exceeded max_pending={self.max_pending}"
                        )
                    self._pending[offset] = chunk
                return []
            self._merge_at_offset(offset, chunk)
            self._drain_pending()
        else:
            self._attempt_buffer += chunk
            self._drain_pending()

        check_len = min(len(self._attempt_buffer), len(self._committed_text))
        if self._attempt_buffer[:check_len] != self._committed_text[:check_len]:
            raise StreamDivergedError(
                "Retried stream diverged from previously committed prefix; aborting plan"
            )

        if len(self._attempt_buffer) <= self._emitted_offset:
            return []

        if len(self._attempt_buffer) > len(self._committed_text):
            self._committed_text = self._attempt_buffer

        emitted: List[str] = []
        while True:
            nl_idx = self._committed_text.find("\n", self._emitted_offset)
            if nl_idx == -1:
                break
            line = self._committed_text[self._emitted_offset : nl_idx]
            self._emitted_offset = nl_idx + 1
            self._pending_lines += 1
            if self._pending_lines > self.max_pending:
                raise StreamDivergedError(
                    f"StreamGuard exceeded max_pending={self.max_pending} lines"
                )
            emitted.append(line)

        return emitted

    def flush(self) -> List[str]:
        """Emit any trailing non-empty unterminated line at end-of-stream."""
        if self._pending:
            raise StreamDivergedError(
                f"Stream ended with {len(self._pending)} unfilled out-of-order chunk(s)"
            )
        if len(self._attempt_buffer) < len(self._committed_text):
            raise StreamDivergedError(
                "Retried stream ended shorter than already-committed prefix"
            )
        if self._emitted_offset >= len(self._committed_text):
            return []
        tail = self._committed_text[self._emitted_offset :]
        self._emitted_offset = len(self._committed_text)
        if not tail.strip():
            return []
        self._pending_lines += 1
        if self._pending_lines > self.max_pending:
            raise StreamDivergedError(
                f"StreamGuard exceeded max_pending={self.max_pending} lines"
            )
        return [tail]


def compute_action_signature(action: ComputerAction) -> str:
    """Compute a deterministic signature for deduplicating identical GUI actions."""
    payload = {
        "verb": action.verb,
        "point": (round(action.point.x, 1), round(action.point.y, 1)) if action.point else None,
        "end_point": (
            (round(action.end_point.x, 1), round(action.end_point.y, 1))
            if action.end_point
            else None
        ),
        "text": action.text,
        "key": action.key,
        "keys": list(action.keys),
        "delta_x": action.delta_x,
        "delta_y": action.delta_y,
        "target_ref": action.target_ref,
        "app_name": action.app_name,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


class IdempotencyLock:
    """Prevents double-execution of identical actions on the same frame.

    Blocks an action whenever::

        (sig in last_round_sigs and same_frame_hash) or (sig in current_round_sigs)
    """

    def __init__(
        self,
        settle_window_ms: int = 200,
        *,
        clock: Callable[[], float] = time.monotonic,
        settle_across_frames: bool = False,
    ) -> None:
        self.settle_window_ms = max(0, int(settle_window_ms))
        self._clock = clock
        self._settle_across_frames = bool(settle_across_frames)
        self._current_round_sigs: Set[str] = set()
        self._last_round_sigs: Set[str] = set()
        self._last_frame_hash: Optional[str] = None
        self._current_frame_hash: Optional[str] = None
        self._last_action_ts: float = 0.0
        self._last_sig_ts: Dict[str, float] = {}
        self._last_sig_frame: Dict[str, str] = {}

    def reset(self) -> None:
        self._current_round_sigs.clear()
        self._last_round_sigs.clear()
        self._last_frame_hash = None
        self._current_frame_hash = None
        self._last_action_ts = 0.0
        self._last_sig_ts.clear()
        self._last_sig_frame.clear()

    def begin_round(self, frame_hash: str) -> None:
        """Start a new observation/action round for ``frame_hash``."""
        if self._current_frame_hash is not None:
            self._last_round_sigs = set(self._current_round_sigs)
            self._last_frame_hash = self._current_frame_hash
        self._current_round_sigs.clear()
        self._current_frame_hash = str(frame_hash)

    def end_round(self) -> None:
        """Rotate current-round signatures into ``last_round_sigs``."""
        if self._current_frame_hash is not None:
            self._last_round_sigs = set(self._current_round_sigs)
            self._last_frame_hash = self._current_frame_hash
            self._current_round_sigs.clear()

    def _within_settle_window(self, sig: str, frame_key: str, ts: float) -> bool:
        if self.settle_window_ms <= 0:
            return False
        prev_ts = self._last_sig_ts.get(sig)
        if prev_ts is None:
            return False
        elapsed_ms = (ts - prev_ts) * 1000.0
        if not (0.0 <= elapsed_ms < float(self.settle_window_ms)):
            return False
        if self._settle_across_frames:
            return True
        if frame_key in ("", "no-frame"):
            return True
        return self._last_sig_frame.get(sig) == frame_key

    def is_blocked(
        self,
        action: ComputerAction,
        frame_hash: str,
        *,
        now: Optional[float] = None,
    ) -> bool:
        """Return True if executing ``action`` on ``frame_hash`` would duplicate work."""
        sig = compute_action_signature(action)
        frame_key = str(frame_hash)
        if sig in self._current_round_sigs:
            return True
        same_frame = self._last_frame_hash is not None and frame_key == self._last_frame_hash
        if same_frame and sig in self._last_round_sigs:
            return True
        ts = self._clock() if now is None else float(now)
        if self._within_settle_window(sig, frame_key, ts):
            return True
        return False

    def try_acquire(
        self,
        action: ComputerAction,
        frame_hash: str,
        *,
        now: Optional[float] = None,
    ) -> bool:
        """Attempt to claim execution rights for ``action`` on ``frame_hash``."""
        frame_key = str(frame_hash)
        ts = self._clock() if now is None else float(now)
        if self._current_frame_hash is None:
            self._current_frame_hash = frame_key
        elif self._current_frame_hash != frame_key:
            self.begin_round(frame_key)

        if self.is_blocked(action, frame_key, now=ts):
            return False

        sig = compute_action_signature(action)
        self._current_round_sigs.add(sig)
        self._last_action_ts = ts
        self._last_sig_ts[sig] = ts
        self._last_sig_frame[sig] = frame_key
        return True


__all__ = [
    "StreamDivergedError",
    "StreamGuard",
    "IdempotencyLock",
    "compute_action_signature",
]
