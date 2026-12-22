"""Lightweight acoustic echo gate with barge-in and voice-hold.

Tracks only ``(start, end, mean_square_power)`` per played TTS chunk (bounded
to ``MAX_CHUNKS = 1024`` and skipping silent TTS chunks) — never buffers raw
audio. Suppresses microphone echo during speaker playback plus a 150 ms
reverberation tail, passes mic audio freely when speaker output is below
``silence_power``, and unlocks immediately on user barge-in when mic power
exceeds ``speaker_power * barge_in_ratio`` (2.25 == 1.5x RMS) with a 400 ms
voice hold so barge-in utterances are not clipped.
"""

from __future__ import annotations

import array
import logging
import math
import sys
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, Optional, Tuple

logger = logging.getLogger(__name__)

_NEED_BYTESWAP = sys.byteorder != "little"

MAX_CHUNKS: int = 1024


def mean_square_power(pcm_bytes: bytes) -> float:
    """Compute mean-square power of signed 16-bit little-endian PCM."""
    if len(pcm_bytes) < 2:
        return 0.0
    usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
    samples = array.array("h")
    samples.frombytes(pcm_bytes[:usable])
    if _NEED_BYTESWAP:
        samples.byteswap()
    n = len(samples)
    if n == 0:
        return 0.0
    total = 0.0
    for s in samples:
        total += float(s) * float(s)
    return total / float(n)


@dataclass(frozen=True)
class EchoGateDecision:
    """Outcome of evaluating one microphone chunk against active TTS playback."""

    allow: bool
    barge_in: bool = False
    suppressed: bool = False
    mic_power: float = 0.0
    speaker_power: float = 0.0


class EchoGate:
    """Energy-based acoustic echo gate with barge-in detection."""

    MAX_CHUNKS: int = MAX_CHUNKS

    def __init__(
        self,
        echo_tail_s: float = 0.15,
        silence_power: float = 4096.0,
        barge_in_ratio: float = 2.25,
        voice_hold_s: float = 0.40,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.echo_tail_s = float(echo_tail_s)
        self.silence_power = float(silence_power)
        self.barge_in_ratio = float(barge_in_ratio)
        self.voice_hold_s = float(voice_hold_s)
        self._clock = clock
        self._windows: Deque[Tuple[float, float, float]] = deque(maxlen=self.MAX_CHUNKS)
        self._play_cursor: float = 0.0
        self._voice_hold_until: float = -math.inf
        self.barge_in_count: int = 0
        self.suppressed_count: int = 0

    def reset(self) -> None:
        """Clear tracked playback windows and voice-hold timers."""
        self._windows.clear()
        self._play_cursor = 0.0
        self._voice_hold_until = -math.inf

    def _prune(self, now: float) -> None:
        tail = self.echo_tail_s
        while self._windows and (self._windows[0][1] + tail) < now:
            self._windows.popleft()

    def record_playback(
        self,
        pcm_bytes: bytes,
        sample_rate: int = 24000,
        *,
        started_at: Optional[float] = None,
        duration_s: Optional[float] = None,
    ) -> Tuple[float, float, float]:
        """Register a played TTS chunk as ``(start, end, mean_square_power)``.

        Silent TTS chunks (``power <= silence_power``) advance the play cursor
        without being appended to the bounded ``_windows`` ring.
        """
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive (got {sample_rate})")
        now = self._clock() if started_at is None else float(started_at)
        self._prune(now)
        dur = (
            float(duration_s)
            if duration_s is not None
            else (len(pcm_bytes) // 2) / float(sample_rate)
        )
        start = max(now, self._play_cursor) if started_at is None else now
        end = start + max(0.0, dur)
        power = mean_square_power(pcm_bytes)
        entry = (start, end, power)
        if end > self._play_cursor:
            self._play_cursor = end
        if power > self.silence_power:
            self._windows.append(entry)
        return entry

    def active_speaker_power(self, *, now: Optional[float] = None) -> float:
        """Return max speaker mean-square power overlapping ``now`` (including tail)."""
        t = self._clock() if now is None else float(now)
        self._prune(t)
        tail = self.echo_tail_s
        peak = 0.0
        for start, end, power in self._windows:
            if start <= t <= (end + tail) and power > peak:
                peak = power
        return peak

    def allows_activity(self, now: Optional[float] = None) -> bool:
        """Return True if mic/VAD activity is currently permitted at ``now``."""
        t = self._clock() if now is None else float(now)
        if t <= self._voice_hold_until:
            return True
        return self.active_speaker_power(now=t) < self.silence_power

    def interrupted(self, now: Optional[float] = None) -> None:
        """Abort remaining queued playback windows on barge-in / TTS stop."""
        t = self._clock() if now is None else float(now)
        self._windows.clear()
        self._play_cursor = t
        self._voice_hold_until = -math.inf

    def evaluate(
        self,
        mic_pcm_bytes: bytes,
        *,
        now: Optional[float] = None,
    ) -> EchoGateDecision:
        """Evaluate whether a microphone PCM16 chunk should pass or be suppressed."""
        t = self._clock() if now is None else float(now)
        speaker_power = self.active_speaker_power(now=t)
        mic_power = mean_square_power(mic_pcm_bytes)

        if speaker_power < self.silence_power:
            return EchoGateDecision(
                allow=True,
                barge_in=False,
                suppressed=False,
                mic_power=mic_power,
                speaker_power=speaker_power,
            )

        if mic_power > speaker_power * self.barge_in_ratio:
            self._voice_hold_until = t + self.voice_hold_s
            self.barge_in_count += 1
            logger.debug(
                "EchoGate barge-in triggered (mic=%.1f speaker=%.1f ratio=%.2f)",
                mic_power,
                speaker_power,
                mic_power / max(speaker_power, 1.0),
            )
            return EchoGateDecision(
                allow=True,
                barge_in=True,
                suppressed=False,
                mic_power=mic_power,
                speaker_power=speaker_power,
            )

        if t <= self._voice_hold_until:
            return EchoGateDecision(
                allow=True,
                barge_in=False,
                suppressed=False,
                mic_power=mic_power,
                speaker_power=speaker_power,
            )

        self.suppressed_count += 1
        return EchoGateDecision(
            allow=False,
            barge_in=False,
            suppressed=True,
            mic_power=mic_power,
            speaker_power=speaker_power,
        )

    def should_pass(self, mic_pcm_bytes: bytes, *, now: Optional[float] = None) -> bool:
        """Return True if ``mic_pcm_bytes`` should be forwarded upstream."""
        return self.evaluate(mic_pcm_bytes, now=now).allow

    def filter_chunk(
        self,
        mic_pcm_bytes: bytes,
        *,
        now: Optional[float] = None,
    ) -> Optional[bytes]:
        """Return ``mic_pcm_bytes`` when allowed, else ``None``."""
        return mic_pcm_bytes if self.should_pass(mic_pcm_bytes, now=now) else None


__all__ = ["MAX_CHUNKS", "EchoGate", "EchoGateDecision", "mean_square_power"]
