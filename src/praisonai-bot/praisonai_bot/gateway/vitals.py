"""Event-loop delay and CPU use of the running gateway (Issue #8522).

``LoopWatchdog`` is opt-in and ends a wedged process. This sampler only observes:
a timer on the loop notes how late it fired and the CPU time used so far.
``/metrics`` and ``/health`` run on the same loop, so they show a stall once it
is over; the values cover the last minute so that a scrape does not miss it.
"""

from __future__ import annotations

from collections import deque
from time import process_time
from typing import Any, Deque, Optional, Tuple

INTERVAL = 0.5
WINDOW = 60.0


class RuntimeVitals:
    """Sample the loop it was started on. Values are ``None`` until measured."""

    def __init__(self) -> None:
        # (loop time, CPU seconds used so far, seconds the timer was late). The
        # first one is where the window starts; its delay was before that.
        self._samples: Deque[Tuple[float, float, float]] = deque()
        self._timer: Any = None

    def start(self, loop: Any) -> None:
        """Start sampling on ``loop``, which must be the running loop."""
        self.stop()
        self._sample(loop, loop.time())

    def stop(self) -> None:
        """Stop and forget the samples (idempotent)."""
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        self._samples.clear()

    def _sample(self, loop: Any, due: float) -> None:
        now = loop.time()
        self._samples.append((now, process_time(), max(0.0, now - due)))
        while len(self._samples) > 2 and self._samples[1][0] <= now - WINDOW:
            self._samples.popleft()
        due = now + INTERVAL
        self._timer = loop.call_at(due, self._sample, loop, due)

    def last_delay(self) -> Optional[float]:
        """Delay of the most recent timer, in seconds."""
        samples = tuple(self._samples)
        return samples[-1][2] if len(samples) > 1 else None

    def recent_delays(self) -> Tuple[float, ...]:
        """Delays of the last up-to-three timers, oldest first (seconds).

        The first sample is the window anchor and carries no measured
        delay, so it never counts. Used by the sustained-lag readiness
        check, which must not flap on a single spike.
        """
        samples = tuple(self._samples)
        return tuple(sample[2] for sample in samples[1:][-3:])

    def loop_delay(self) -> Optional[float]:
        """Longest measured delay in the window, in seconds.

        Only the part of a stall after the timer was due counts: up to
        ``INTERVAL`` is missing, and a shorter stall can go unnoticed.
        """
        samples = tuple(self._samples)
        return max(s[2] for s in samples[1:]) if len(samples) > 1 else None

    def cpu_ratio(self) -> Optional[float]:
        """CPU seconds of all threads per second; 1.0 is one fully used core."""
        samples = tuple(self._samples)
        if len(samples) < 2:
            return None
        first, last = samples[0], samples[-1]
        return (last[1] - first[1]) / (last[0] - first[0])
