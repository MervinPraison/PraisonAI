"""Exact integer-tick area-averaging PCM16 resampler and audio input config.

Pure Python standard library (``array``, ``math``, ``sys``) — zero third-party
dependencies and zero fractional drift across arbitrary audio callback sizes.
"""

from __future__ import annotations

import array
import logging
import math
import sys
from dataclasses import dataclass
from typing import Tuple

logger = logging.getLogger(__name__)

_PCM16_MIN = -32768
_PCM16_MAX = 32767
_NEED_BYTESWAP = sys.byteorder != "little"


@dataclass(frozen=True)
class AudioInputConfig:
    """Configuration for desktop microphone capture.

    Attributes:
        sample_rate: Hardware capture rate in Hz (typically 48000 on macOS).
        channels: Number of logical channels delivered to downstream consumers.
        channel_map: Hardware input channel selection. On macOS discrete
            microphones and multi-channel interfaces, pinning ``channel_map=(0,)``
            avoids array beamformer collapse and silent-channel mismatches.
        disable_voice_processing_when_no_tts: When True, avoids enabling
            CoreAudio VoiceProcessingIO while no TTS playback is active,
            preserving high-quality Bluetooth A2DP output instead of forcing
            macOS to downgrade headphones into 8/16 kHz HFP/SCO mode.
        chunk_ms: Target audio callback duration in milliseconds.
    """

    sample_rate: int = 48000
    channels: int = 1
    channel_map: Tuple[int, ...] = (0,)
    disable_voice_processing_when_no_tts: bool = True
    chunk_ms: int = 20

    def voice_processing_enabled(self, tts_active: bool) -> bool:
        """Return whether OS voice processing should be active right now."""
        if self.disable_voice_processing_when_no_tts and not tts_active:
            return False
        return True


def _clamp_i16(value: int) -> int:
    if value < _PCM16_MIN:
        return _PCM16_MIN
    if value > _PCM16_MAX:
        return _PCM16_MAX
    return value


def _round_div(num: int, den: int) -> int:
    """Exact integer round-half-away-from-zero division for signed ``num``."""
    if num >= 0:
        return (num + (den // 2)) // den
    return -((-num + (den // 2)) // den)


def _bytes_to_i16(pcm_bytes: bytes, channels: int) -> array.array:
    frame_bytes = 2 * channels
    if len(pcm_bytes) % frame_bytes != 0:
        raise ValueError(
            f"PCM16 byte length {len(pcm_bytes)} is not a multiple of frame size {frame_bytes}"
        )
    samples = array.array("h")
    samples.frombytes(pcm_bytes)
    if _NEED_BYTESWAP:
        samples.byteswap()
    return samples


def _i16_to_bytes(samples: array.array) -> bytes:
    if _NEED_BYTESWAP:
        out = array.array("h", samples)
        out.byteswap()
        return out.tobytes()
    return samples.tobytes()


class PCM16Resampler:
    """Stateful integer-tick area-averaging resampler for signed 16-bit LE PCM.

    Each input frame spans ``dst_step`` ticks and each output frame spans
    ``src_step`` ticks where ``g = gcd(src_rate, dst_rate)``,
    ``src_step = src_rate // g``, and ``dst_step = dst_rate // g``.
    Because all positions are tracked in exact integer ticks, streaming across
    arbitrary callback boundaries has strictly zero fractional drift.
    """

    def __init__(self, src_rate: int, dst_rate: int, *, channels: int = 1) -> None:
        if src_rate <= 0 or dst_rate <= 0:
            raise ValueError(f"Sample rates must be positive (got {src_rate} -> {dst_rate})")
        if channels < 1:
            raise ValueError(f"channels must be >= 1 (got {channels})")
        self.src_rate = int(src_rate)
        self.dst_rate = int(dst_rate)
        self.channels = int(channels)
        g = math.gcd(self.src_rate, self.dst_rate)
        self._src_step = self.src_rate // g
        self._dst_step = self.dst_rate // g
        self._acc = [0] * self.channels
        self._ticks_in_out = 0

    def reset(self) -> None:
        """Reset carry-over accumulator state."""
        self._acc = [0] * self.channels
        self._ticks_in_out = 0

    def process(self, pcm_bytes: bytes) -> bytes:
        """Resample the next chunk of PCM16 bytes without fractional drift."""
        if not pcm_bytes:
            return b""
        samples = _bytes_to_i16(pcm_bytes, self.channels)
        if self._src_step == self._dst_step:
            return bytes(pcm_bytes)

        ch = self.channels
        n_frames = len(samples) // ch
        src_step = self._src_step
        dst_step = self._dst_step
        out = array.array("h")

        # Fast path: mono exact integer downsampling (e.g. 48k -> 16k, 48k -> 24k)
        # when aligned with tick 0.
        if ch == 1 and dst_step == 1 and self._ticks_in_out == 0:
            full_out = n_frames // src_step
            idx = 0
            for _ in range(full_out):
                total = 0
                end = idx + src_step
                while idx < end:
                    total += samples[idx]
                    idx += 1
                out.append(_clamp_i16(_round_div(total, src_step)))
            # Carry any remainder frames into the stateful accumulator.
            while idx < n_frames:
                self._acc[0] += samples[idx]
                self._ticks_in_out += 1
                idx += 1
            return _i16_to_bytes(out)

        acc = self._acc
        ticks = self._ticks_in_out
        for frame_idx in range(n_frames):
            base = frame_idx * ch
            rem = dst_step
            while rem > 0:
                need = src_step - ticks
                take = rem if rem < need else need
                for c in range(ch):
                    acc[c] += samples[base + c] * take
                ticks += take
                rem -= take
                if ticks == src_step:
                    for c in range(ch):
                        out.append(_clamp_i16(_round_div(acc[c], src_step)))
                        acc[c] = 0
                    ticks = 0

        self._ticks_in_out = ticks
        return _i16_to_bytes(out)


def resample_pcm16(
    pcm_bytes: bytes,
    src_rate: int,
    dst_rate: int,
    *,
    channels: int = 1,
) -> bytes:
    """Resample signed 16-bit little-endian PCM using integer-tick area averaging.

    Example::
        # 20 ms at 48 kHz (960 samples = 1920 bytes) -> 20 ms at 16 kHz (320 samples = 640 bytes)
        out = resample_pcm16(chunk_48k, 48000, 16000)
    """
    if src_rate <= 0 or dst_rate <= 0:
        raise ValueError(f"Sample rates must be positive (got {src_rate} -> {dst_rate})")
    if channels < 1:
        raise ValueError(f"channels must be >= 1 (got {channels})")
    if not pcm_bytes:
        return b""
    if src_rate == dst_rate:
        # Still validate frame alignment.
        _bytes_to_i16(pcm_bytes, channels)
        return bytes(pcm_bytes)
    return PCM16Resampler(src_rate, dst_rate, channels=channels).process(pcm_bytes)


__all__ = ["AudioInputConfig", "PCM16Resampler", "resample_pcm16"]
