"""Adaptive Noise-Escape VAD, Smart Turn endpointing, and local EarlyTranscriber."""

from __future__ import annotations

import asyncio
import logging
import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, List, Optional, Tuple

from .echo_gate import mean_square_power

logger = logging.getLogger(__name__)

_MIN_DBFS = -96.0
_FULL_SCALE_SQ = 32768.0 * 32768.0
_INCOMPLETE_ENDINGS = frozenset(
    {
        "and",
        "or",
        "but",
        "because",
        "so",
        "then",
        "um",
        "uh",
        "like",
        "to",
        "of",
        "the",
        "a",
        "an",
        "in",
        "on",
        "for",
        "with",
        "that",
    }
)


def pcm16_dbfs(pcm_bytes: bytes) -> float:
    """Return RMS energy in dBFS (``[-96.0, 0.0]``) for signed 16-bit PCM."""
    power = mean_square_power(pcm_bytes)
    if power <= 0.0:
        return _MIN_DBFS
    ratio = max(power / _FULL_SCALE_SQ, 1e-12)
    db = 10.0 * math.log10(ratio)
    return max(_MIN_DBFS, min(0.0, db))


@dataclass(frozen=True)
class VADEvent:
    """Output of feeding one audio chunk into :class:`NoiseEscapeVAD`."""

    state: str  # "idle" | "speech_start" | "speech" | "speech_end" | "noise_escape"
    should_transmit: bool
    db: float
    noise_floor_db: float
    threshold_db: float
    audio_bytes: bytes = b""
    duration_ms: float = 0.0


class NoiseEscapeVAD:
    """Adaptive EMA noise-floor VAD with Noise Escape and $0 idle gating.

    Tracks ``_peak_db`` during active speech so steady background noise (laptop
    fans, HVAC, hum) that remains below ``_peak_db - noise_escape_db`` (or a
    completely flat constant noise floor from idle) re-anchors the noise floor
    and emits ``VADEvent(state="noise_escape", should_transmit=True, audio_bytes=payload)``
    preserving any spoken utterance rather than dropping it.
    """

    def __init__(
        self,
        margin_db: float = 12.0,
        min_db: float = -45.0,
        start_ms: int = 90,
        hangover_ms: int = 500,
        pre_roll_chunks: int = 10,
        max_utterance_s: float = 20.0,
        noise_escape_ms: int = 750,
        noise_escape_db: float = 10.0,
        noise_steady_db: float = 6.0,
        *,
        sample_rate: int = 16000,
        ema_alpha: float = 0.05,
        initial_floor_db: float = -65.0,
    ) -> None:
        self.margin_db = float(margin_db)
        self.min_db = float(min_db)
        self.start_ms = int(start_ms)
        self.hangover_ms = int(hangover_ms)
        self.pre_roll_chunks = max(0, int(pre_roll_chunks))
        self.max_utterance_s = float(max_utterance_s)
        self.noise_escape_ms = int(noise_escape_ms)
        self.noise_escape_db = float(noise_escape_db)
        self.noise_steady_db = float(noise_steady_db)
        self.sample_rate = int(sample_rate)
        self.ema_alpha = float(ema_alpha)

        self._noise_floor_db: float = float(initial_floor_db)
        self._floor_initialized: bool = False
        self._in_speech: bool = False
        self._onset_ms: float = 0.0
        self._onset_chunks: List[bytes] = []
        self._silence_ms: float = 0.0
        self._utterance_ms: float = 0.0
        self._utterance_chunks: List[bytes] = []
        self._peak_db: float = _MIN_DBFS
        self._utterance_min_db: float = 0.0
        self._pre_roll: Deque[bytes] = deque(maxlen=self.pre_roll_chunks)
        self._active_window: Deque[Tuple[float, float]] = deque()  # (chunk_ms, db)
        self._active_window_ms: float = 0.0
        self.noise_escape_count: int = 0

    @property
    def noise_floor_db(self) -> float:
        return self._noise_floor_db

    @property
    def threshold_db(self) -> float:
        return max(self.min_db, self._noise_floor_db + self.margin_db)

    @property
    def in_speech(self) -> bool:
        return self._in_speech

    @property
    def peak_db(self) -> float:
        return self._peak_db

    def reset(self) -> None:
        self._in_speech = False
        self._onset_ms = 0.0
        self._onset_chunks.clear()
        self._silence_ms = 0.0
        self._utterance_ms = 0.0
        self._utterance_chunks.clear()
        self._peak_db = _MIN_DBFS
        self._utterance_min_db = 0.0
        self._pre_roll.clear()
        self._active_window.clear()
        self._active_window_ms = 0.0

    def _chunk_duration_ms(self, pcm_bytes: bytes) -> float:
        if self.sample_rate <= 0:
            return 0.0
        samples = len(pcm_bytes) // 2
        return (samples / float(self.sample_rate)) * 1000.0

    def _update_noise_floor(self, db: float) -> None:
        if not self._floor_initialized:
            self._noise_floor_db = db
            self._floor_initialized = True
            return
        # Track quiet floor gently; never let sudden spikes pull it up while idle.
        alpha = self.ema_alpha
        self._noise_floor_db = (1.0 - alpha) * self._noise_floor_db + alpha * db

    def _push_active_window(self, chunk_ms: float, db: float) -> None:
        self._active_window.append((chunk_ms, db))
        self._active_window_ms += chunk_ms
        # Retain roughly the noise_escape_ms window (keep at least enough to cover it).
        while (
            len(self._active_window) > 1
            and (self._active_window_ms - self._active_window[0][0]) >= self.noise_escape_ms
        ):
            dropped_ms, _ = self._active_window.popleft()
            self._active_window_ms -= dropped_ms

    def _check_noise_escape(self, db: float) -> Optional[float]:
        if self._active_window_ms < self.noise_escape_ms or len(self._active_window) < 2:
            return None
        dbs = [entry[1] for entry in self._active_window]
        lo = min(dbs)
        hi = max(dbs)
        avg = sum(dbs) / float(len(dbs))
        if (hi - lo) > self.noise_steady_db:
            return None
        # Primary: speech peaked louder and has now dropped into a steady noise bed
        # at least ``noise_escape_db`` below ``_peak_db``.
        if db <= (self._peak_db - self.noise_escape_db) and avg <= (
            self._peak_db - self.noise_escape_db
        ):
            return avg
        # Secondary: pure flat constant noise (zero speech modulation since onset, e.g. fan hum).
        if (
            avg >= (self._noise_floor_db + self.noise_escape_db)
            and (self._peak_db - self._utterance_min_db) <= 0.1
        ):
            return avg
        return None

    def process_chunk(self, pcm_bytes: bytes) -> VADEvent:
        """Feed one PCM16 chunk and return the resulting :class:`VADEvent`."""
        chunk_ms = self._chunk_duration_ms(pcm_bytes)
        db = pcm16_dbfs(pcm_bytes)
        thresh = self.threshold_db

        if not self._in_speech:
            if db >= thresh:
                self._onset_ms += chunk_ms
                self._onset_chunks.append(pcm_bytes)
                self._push_active_window(chunk_ms, db)
                if self._onset_ms >= self.start_ms:
                    self._in_speech = True
                    self._silence_ms = 0.0
                    self._utterance_chunks = list(self._pre_roll) + list(self._onset_chunks)
                    onset_dbs = [entry[1] for entry in self._active_window] or [db]
                    self._peak_db = max(onset_dbs)
                    self._utterance_min_db = min(onset_dbs)
                    self._pre_roll.clear()
                    self._onset_chunks.clear()
                    self._utterance_ms = self._onset_ms
                    self._onset_ms = 0.0
                    return VADEvent(
                        state="speech_start",
                        should_transmit=True,
                        db=db,
                        noise_floor_db=self._noise_floor_db,
                        threshold_db=thresh,
                        audio_bytes=b"".join(self._utterance_chunks),
                        duration_ms=self._utterance_ms,
                    )
                # Still inside onset confirmation window: hold audio locally ($0).
                return VADEvent(
                    state="idle",
                    should_transmit=False,
                    db=db,
                    noise_floor_db=self._noise_floor_db,
                    threshold_db=thresh,
                )

            # Quiet chunk while idle: cancel partial onset, update noise floor, $0 transmit.
            if self._onset_chunks:
                for ch in self._onset_chunks:
                    self._pre_roll.append(ch)
                self._onset_chunks.clear()
                self._onset_ms = 0.0
                self._active_window.clear()
                self._active_window_ms = 0.0
            self._pre_roll.append(pcm_bytes)
            self._update_noise_floor(db)
            return VADEvent(
                state="idle",
                should_transmit=False,
                db=db,
                noise_floor_db=self._noise_floor_db,
                threshold_db=self.threshold_db,
            )

        # Currently inside active speech
        self._utterance_chunks.append(pcm_bytes)
        self._utterance_ms += chunk_ms
        if db > self._peak_db:
            self._peak_db = db
        if db < self._utterance_min_db:
            self._utterance_min_db = db
        self._push_active_window(chunk_ms, db)

        # Noise Escape check: preserve spoken utterance BEFORE re-anchoring floor.
        escaped_floor = self._check_noise_escape(db)
        if escaped_floor is not None:
            payload = b"".join(self._utterance_chunks)
            dur = self._utterance_ms
            self._noise_floor_db = escaped_floor
            self._floor_initialized = True
            self.noise_escape_count += 1
            logger.debug(
                "NoiseEscapeVAD triggered noise escape: new_floor=%.1f dBFS (peak=%.1f dBFS)",
                self._noise_floor_db,
                self._peak_db,
            )
            self.reset()
            return VADEvent(
                state="noise_escape",
                should_transmit=True,
                db=db,
                noise_floor_db=self._noise_floor_db,
                threshold_db=self.threshold_db,
                audio_bytes=payload,
                duration_ms=dur,
            )

        if db < thresh:
            self._silence_ms += chunk_ms
        else:
            self._silence_ms = 0.0

        max_ms = self.max_utterance_s * 1000.0
        if self._silence_ms >= self.hangover_ms or self._utterance_ms >= max_ms:
            payload = b"".join(self._utterance_chunks)
            dur = self._utterance_ms
            self.reset()
            return VADEvent(
                state="speech_end",
                should_transmit=True,
                db=db,
                noise_floor_db=self._noise_floor_db,
                threshold_db=thresh,
                audio_bytes=payload,
                duration_ms=dur,
            )

        return VADEvent(
            state="speech",
            should_transmit=True,
            db=db,
            noise_floor_db=self._noise_floor_db,
            threshold_db=thresh,
            audio_bytes=pcm_bytes,
            duration_ms=self._utterance_ms,
        )


@dataclass(frozen=True)
class TurnEndpointResult:
    """Semantic turn completion prediction from :class:`SmartTurnEndpointDetector`."""

    is_complete: bool
    probability: float
    used_onnx: bool = False
    reason: str = ""


class SmartTurnEndpointDetector:
    """Optional lazy ONNX / heuristic wrapper for Smart Turn v3 (8 MB) semantic VAD."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        *,
        threshold: float = 0.55,
        min_pause_ms: int = 300,
    ) -> None:
        self.model_path = model_path
        self.threshold = float(threshold)
        self.min_pause_ms = int(min_pause_ms)
        self._session: Any = None
        self._onnx_attempted: bool = False

    def _ensure_session(self) -> Any:
        if self._onnx_attempted:
            return self._session
        self._onnx_attempted = True
        if not self.model_path:
            return None
        try:
            import onnxruntime as ort  # type: ignore

            self._session = ort.InferenceSession(
                self.model_path,
                providers=["CPUExecutionProvider"],
            )
        except Exception as exc:
            logger.debug("SmartTurn ONNX unavailable (%s); using heuristic fallback", exc)
            self._session = None
        return self._session

    def predict(
        self,
        pcm_bytes: bytes,
        *,
        sample_rate: int = 16000,
        trailing_silence_ms: float = 0.0,
        transcript: str = "",
    ) -> TurnEndpointResult:
        """Estimate whether the speaker has finished their turn."""
        session = self._ensure_session()
        if session is not None:
            try:
                input_name = session.get_inputs()[0].name
                samples = [
                    int.from_bytes(pcm_bytes[i : i + 2], "little", signed=True) / 32768.0
                    for i in range(0, len(pcm_bytes) - (len(pcm_bytes) % 2), 2)
                ]
                outputs = session.run(None, {input_name: [samples]})
                prob = float(outputs[0][0])
                return TurnEndpointResult(
                    is_complete=prob >= self.threshold,
                    probability=max(0.0, min(1.0, prob)),
                    used_onnx=True,
                    reason="onnx",
                )
            except Exception as exc:
                logger.warning("SmartTurn ONNX inference failed (%s); falling back", exc)

        # Deterministic heuristic fallback
        score = 0.25
        reason = "pause"
        if trailing_silence_ms >= self.min_pause_ms:
            score += min(0.55, (trailing_silence_ms / max(self.min_pause_ms, 1)) * 0.35)

        cleaned = (transcript or "").strip()
        if cleaned:
            if cleaned[-1] in ".?!":
                score += 0.30
                reason = "terminal_punctuation"
            else:
                last_word = cleaned.split()[-1].lower().strip(",;:-")
                if last_word in _INCOMPLETE_ENDINGS:
                    score -= 0.35
                    reason = f"trailing_conjunction:{last_word}"

        if len(pcm_bytes) == 0 and not cleaned:
            score = 0.0
            reason = "empty"

        prob = max(0.0, min(1.0, score))
        return TurnEndpointResult(
            is_complete=prob >= self.threshold,
            probability=prob,
            used_onnx=False,
            reason=reason,
        )


@dataclass
class EarlyStats:
    """Lifecycle telemetry counters for :class:`EarlyTranscriber`."""

    started: int = 0
    completed: int = 0
    used: int = 0
    cancelled: int = 0
    discarded: int = 0
    misses: int = 0


@dataclass
class EarlyTranscriber:
    """Speculative local-only transcriber triggered on brief mid-turn pauses.

    Strictly enforces local STT only (``is_local=True``) so speculative early
    transcriptions incur zero cloud double-billing. Supports both synchronous
    ``feed()`` and non-blocking async task lifecycle (``feed(..., non_blocking=True)``
    / ``async take()`` / ``cancel()``) with 3-tier ``_level()`` gating.
    """

    transcribe_fn: Callable[[bytes, int], Any]
    pause_ms: int = 250
    quiet_margin_db: float = 3.0
    after_margin_db: float = 6.0
    after_min_db: float = -52.0
    sample_rate: int = 16000
    is_local: bool = True
    async_mode: bool = False
    _quiet_ms: float = field(default=0.0, init=False, repr=False)
    _buffer: List[bytes] = field(default_factory=list, init=False, repr=False)
    _fired_for_pause: bool = field(default=False, init=False, repr=False)
    _task: Optional[asyncio.Task[Any]] = field(default=None, init=False, repr=False)
    _ready_transcript: Optional[str] = field(default=None, init=False, repr=False)
    last_transcript: str = field(default="", init=False)
    speculative_runs: int = field(default=0, init=False)
    stats: EarlyStats = field(default_factory=EarlyStats, init=False)

    def __post_init__(self) -> None:
        if not self.is_local:
            raise ValueError(
                "EarlyTranscriber is restricted to local STT only to guarantee zero double-billing"
            )
        if self.sample_rate <= 0:
            raise ValueError(
                f"EarlyTranscriber sample_rate must be positive (got {self.sample_rate})"
            )

    def _level(
        self,
        db: float,
        *,
        threshold_db: float,
        noise_floor_db: Optional[float] = None,
    ) -> str:
        """Classify chunk energy into 3 tiers: ``'voice'``, ``'sound'``, or ``'quiet'``."""
        if db >= threshold_db:
            return "voice"
        if noise_floor_db is not None:
            after_cutoff = max(self.after_min_db, noise_floor_db + self.after_margin_db)
        else:
            after_cutoff = max(self.after_min_db, threshold_db - self.after_margin_db)
        quiet_cutoff = min(threshold_db - self.quiet_margin_db, after_cutoff)
        if db <= quiet_cutoff:
            return "quiet"
        return "sound"

    def cancel(self) -> bool:
        """Cancel any in-flight speculative transcription task and discard stale result."""
        did_cancel = False
        if self._task is not None and not self._task.done():
            self._task.cancel()
            self._task = None
            self.stats.cancelled += 1
            did_cancel = True
        elif self._task is not None:
            self._task = None
        if self._ready_transcript is not None:
            self._ready_transcript = None
            self.stats.discarded += 1
            did_cancel = True
        return did_cancel

    def reset(self) -> None:
        self.cancel()
        self._quiet_ms = 0.0
        self._buffer.clear()
        self._fired_for_pause = False
        self.last_transcript = ""

    async def _run_async_transcribe(self, audio_bytes: bytes) -> str:
        res = self.transcribe_fn(audio_bytes, self.sample_rate)
        if asyncio.iscoroutine(res):
            text = str(await res or "")
        else:
            text = str(await asyncio.to_thread(lambda: res) if False else (res or ""))
        self.last_transcript = text
        self._ready_transcript = text
        self.stats.completed += 1
        return text

    async def _run_sync_in_thread(self, audio_bytes: bytes) -> str:
        text = str(await asyncio.to_thread(self.transcribe_fn, audio_bytes, self.sample_rate) or "")
        self.last_transcript = text
        self._ready_transcript = text
        self.stats.completed += 1
        return text

    def _spawn_task(self, audio_bytes: bytes) -> None:
        if asyncio.iscoroutinefunction(self.transcribe_fn):
            coro = self._run_async_transcribe(audio_bytes)
        else:
            coro = self._run_sync_in_thread(audio_bytes)
        self._task = asyncio.create_task(coro)

    def feed(
        self,
        pcm_bytes: bytes,
        *,
        threshold_db: float,
        noise_floor_db: Optional[float] = None,
        non_blocking: Optional[bool] = None,
    ) -> Optional[str]:
        """Feed an active-speech chunk; runs local STT on strict quiet pause.

        When ``non_blocking=True`` (or ``self.async_mode=True``), launches a
        non-blocking background ``asyncio.Task`` retrievable via ``await take()``.
        Otherwise runs synchronously and returns the transcript directly.
        """
        self._buffer.append(pcm_bytes)
        chunk_ms = ((len(pcm_bytes) // 2) / float(self.sample_rate)) * 1000.0
        db = pcm16_dbfs(pcm_bytes)
        tier = self._level(db, threshold_db=threshold_db, noise_floor_db=noise_floor_db)

        if tier == "quiet":
            self._quiet_ms += chunk_ms
            if self._quiet_ms >= self.pause_ms and not self._fired_for_pause:
                self._fired_for_pause = True
                self.speculative_runs += 1
                self.stats.started += 1
                audio_payload = b"".join(self._buffer)
                use_async = self.async_mode if non_blocking is None else bool(non_blocking)
                if use_async:
                    self._spawn_task(audio_payload)
                    return None
                res = self.transcribe_fn(audio_payload, self.sample_rate)
                self.last_transcript = str(res or "")
                self._ready_transcript = self.last_transcript
                self.stats.completed += 1
                return self.last_transcript
        elif tier == "voice":
            if self._task is not None or self._ready_transcript is not None:
                self.cancel()
            self._quiet_ms = 0.0
            self._fired_for_pause = False
        else:
            # "sound" tier: brief ambient/breath murmur resets quiet timer without cancelling ready work.
            self._quiet_ms = 0.0
        return None

    async def take(self, timeout_s: Optional[float] = None) -> Optional[str]:
        """Await any in-flight speculative transcription and consume the ready transcript."""
        task = self._task
        if task is not None:
            self._task = None
            try:
                if timeout_s is not None:
                    await asyncio.wait_for(task, timeout=float(timeout_s))
                else:
                    await task
            except asyncio.CancelledError:
                self.stats.misses += 1
                return None
            except asyncio.TimeoutError:
                task.cancel()
                self.stats.cancelled += 1
                self.stats.misses += 1
                return None
            except Exception as exc:
                logger.warning("EarlyTranscriber background task failed: %s", exc)
                self.stats.misses += 1
                return None

        if self._ready_transcript is not None:
            result = self._ready_transcript
            self._ready_transcript = None
            self.stats.used += 1
            return result

        self.stats.misses += 1
        return None


__all__ = [
    "pcm16_dbfs",
    "VADEvent",
    "NoiseEscapeVAD",
    "TurnEndpointResult",
    "SmartTurnEndpointDetector",
    "EarlyStats",
    "EarlyTranscriber",
]
