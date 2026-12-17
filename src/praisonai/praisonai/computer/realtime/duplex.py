"""Full-duplex local voice orchestrator (NoiseEscapeVAD + EchoGate + semantic echo + TTS barge-in)."""

from __future__ import annotations

import asyncio
import logging
import re
import threading
from dataclasses import dataclass
from typing import Any, AsyncIterator, Callable, Iterable, List, Optional, Union

from praisonaiagents.computer.protocols import RealtimeEvent

from ..audio.echo_gate import EchoGate
from ..audio.utterance import clean_transcript, is_stop
from ..audio.vad import NoiseEscapeVAD, VADEvent

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?。\n])\s+")


def _token_overlap(transcript: str, last_spoken: str) -> float:
    """Return fraction of ``transcript`` tokens appearing in ``last_spoken`` (``[0.0, 1.0]``).

    Used for semantic acoustic-echo rejection: when ``>= 0.6``, the ASR
    transcript is almost certainly leaked TTS playback rather than user speech.
    """
    t_tokens = set(_TOKEN_RE.findall((transcript or "").lower()))
    if not t_tokens:
        return 0.0
    s_tokens = set(_TOKEN_RE.findall((last_spoken or "").lower()))
    if not s_tokens:
        return 0.0
    return len(t_tokens & s_tokens) / float(len(t_tokens))


def _split_sentences(text: str) -> List[str]:
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(cleaned) if p.strip()]
    return parts or [cleaned]


@dataclass
class DuplexConfig:
    """Configuration for :class:`LocalDuplexSession`."""

    sample_rate: int = 16000
    tts_sample_rate: int = 24000
    echo_overlap_threshold: float = 0.6
    max_spoken_history: int = 4
    async_dispatch: bool = False


class LocalDuplexSession:
    """Full-duplex local voice orchestrator for hands-free Computer Use.

    Composes:
    - :class:`NoiseEscapeVAD` for adaptive onset/hangover & speech-preserving noise escape.
    - :class:`EchoGate` for acoustic playback suppression + instant barge-in.
    - ``clean_transcript`` and 11-language ``is_stop`` for noise filtering & instant halt.
    - Semantic ``_token_overlap(transcript, last_spoken) >= 0.6`` echo rejection.
    - Sentence-streaming TTS with instant barge-in ``stop()``.
    - Mid-flight voice correction (``"Previous request: X; correction: Y"``).
    """

    def __init__(
        self,
        config: Optional[DuplexConfig] = None,
        *,
        vad: Optional[NoiseEscapeVAD] = None,
        echo_gate: Optional[EchoGate] = None,
        stt_fn: Optional[Callable[[bytes, int], Any]] = None,
        tts_fn: Optional[Callable[[str], Any]] = None,
        play_fn: Optional[Callable[[bytes, int], Any]] = None,
        on_request: Optional[Callable[[str], Any]] = None,
        on_stop: Optional[Callable[[str], Any]] = None,
    ) -> None:
        self.config = config or DuplexConfig()
        self.vad = vad or NoiseEscapeVAD(sample_rate=self.config.sample_rate)
        self.echo_gate = echo_gate or EchoGate()
        self._stt_fn = stt_fn
        self._tts_fn = tts_fn
        self._play_fn = play_fn
        self._on_request = on_request
        self._on_stop = on_stop

        self._callbacks: List[Callable[[RealtimeEvent], Any]] = []
        self._stop_event = threading.Event()
        self._speaking: bool = False
        self._spoken_history: List[str] = []
        self._active_request: Optional[str] = None
        self._dispatch_tasks: set[asyncio.Task[Any]] = set()

        self.echo_rejected_count: int = 0
        self.stop_count: int = 0
        self.correction_count: int = 0
        self.spoken_sentences: List[str] = []

    @property
    def last_spoken(self) -> str:
        """Recently spoken TTS text used for semantic echo overlap checks."""
        return " ".join(self._spoken_history)

    @property
    def is_speaking(self) -> bool:
        return self._speaking

    @property
    def active_request(self) -> Optional[str]:
        return self._active_request

    def on_event(self, callback: Callable[[RealtimeEvent], Any]) -> None:
        self._callbacks.append(callback)

    async def _emit(self, event: RealtimeEvent) -> None:
        for cb in list(self._callbacks):
            try:
                res = cb(event)
                if asyncio.iscoroutine(res):
                    await res
            except Exception as exc:
                logger.warning("LocalDuplexSession callback failed: %s", exc)

    def _record_spoken(self, sentence: str) -> None:
        s = (sentence or "").strip()
        if not s:
            return
        self.spoken_sentences.append(s)
        self._spoken_history.append(s)
        cap = max(1, int(self.config.max_spoken_history))
        if len(self._spoken_history) > cap:
            del self._spoken_history[: len(self._spoken_history) - cap]

    def complete_request(self) -> None:
        """Mark the current in-flight request finished."""
        self._active_request = None

    def stop(self, reason: str = "stop") -> None:
        """Immediately halt TTS output, interrupt EchoGate, cancel background dispatches, and clear active turn."""
        self._stop_event.set()
        self._speaking = False
        self._active_request = None
        for task in list(self._dispatch_tasks):
            if not task.done():
                task.cancel()
        self._dispatch_tasks.clear()
        self.echo_gate.interrupted()
        self.vad.reset()
        self.stop_count += 1
        if self._on_stop is not None:
            try:
                self._on_stop(reason)
            except Exception as exc:
                logger.warning("LocalDuplexSession on_stop callback failed: %s", exc)

    async def speak(
        self,
        text_or_stream: Union[str, Iterable[str], AsyncIterator[str]],
    ) -> List[str]:
        """Stream sentences to TTS with instant barge-in ``stop()`` support."""
        self._stop_event.clear()
        self._speaking = True
        delivered: List[str] = []

        async def _deliver_sentence(sentence: str) -> bool:
            if self._stop_event.is_set():
                return False
            s = sentence.strip()
            if not s:
                return True
            self._record_spoken(s)
            delivered.append(s)
            audio_bytes = b""
            if self._tts_fn is not None:
                if self.config.async_dispatch and not asyncio.iscoroutinefunction(self._tts_fn):
                    res = await asyncio.to_thread(self._tts_fn, s)
                else:
                    res = self._tts_fn(s)
                if asyncio.iscoroutine(res):
                    res = await res
                audio_bytes = bytes(res) if res else b""
            if self._stop_event.is_set():
                return False
            if audio_bytes:
                self.echo_gate.record_playback(
                    audio_bytes,
                    sample_rate=self.config.tts_sample_rate,
                )
                if self._play_fn is not None:
                    if self.config.async_dispatch and not asyncio.iscoroutinefunction(self._play_fn):
                        play_res = await asyncio.to_thread(
                            self._play_fn, audio_bytes, self.config.tts_sample_rate
                        )
                    else:
                        play_res = self._play_fn(audio_bytes, self.config.tts_sample_rate)
                    if asyncio.iscoroutine(play_res):
                        await play_res
            await self._emit(
                RealtimeEvent(
                    kind="tts_sentence",
                    text=s,
                    audio_bytes=audio_bytes,
                )
            )
            return not self._stop_event.is_set()

        try:
            if isinstance(text_or_stream, str):
                for sentence in _split_sentences(text_or_stream):
                    if not await _deliver_sentence(sentence):
                        break
            elif hasattr(text_or_stream, "__aiter__"):
                buf = ""
                async for chunk in text_or_stream:  # type: ignore[union-attr]
                    if self._stop_event.is_set():
                        break
                    buf += str(chunk)
                    while True:
                        m = _SENTENCE_SPLIT_RE.search(buf)
                        if m is None:
                            break
                        sentence = buf[: m.start()].strip()
                        buf = buf[m.end() :]
                        if sentence and not await _deliver_sentence(sentence):
                            return delivered
                if buf.strip() and not self._stop_event.is_set():
                    await _deliver_sentence(buf.strip())
            else:
                buf = ""
                for chunk in text_or_stream:
                    if self._stop_event.is_set():
                        break
                    buf += str(chunk)
                    while True:
                        m = _SENTENCE_SPLIT_RE.search(buf)
                        if m is None:
                            break
                        sentence = buf[: m.start()].strip()
                        buf = buf[m.end() :]
                        if sentence and not await _deliver_sentence(sentence):
                            return delivered
                if buf.strip() and not self._stop_event.is_set():
                    await _deliver_sentence(buf.strip())
        finally:
            self._speaking = False

        return delivered

    async def process_transcript(self, raw_transcript: str) -> Optional[RealtimeEvent]:
        """Clean, stop-check, semantic-echo-filter, and dispatch a user transcript."""
        cleaned = clean_transcript(raw_transcript)
        if not cleaned:
            return None

        # 1. Instant 11-language stop/cancel command (bypasses echo filter so user can always halt).
        if is_stop(cleaned):
            self.stop(reason=cleaned)
            ev = RealtimeEvent(kind="stop", text=cleaned)
            await self._emit(ev)
            return ev

        # 2. Semantic echo rejection against recently spoken TTS text.
        if self.last_spoken:
            overlap = _token_overlap(cleaned, self.last_spoken)
            if overlap >= self.config.echo_overlap_threshold:
                self.echo_rejected_count += 1
                logger.debug(
                    "LocalDuplexSession rejected semantic echo (overlap=%.2f): %r",
                    overlap,
                    cleaned,
                )
                ev = RealtimeEvent(
                    kind="echo_rejected",
                    text=cleaned,
                    raw={"overlap": overlap, "last_spoken": self.last_spoken},
                )
                await self._emit(ev)
                return ev

        # 3. Mid-flight voice correction if a request is already active.
        if self._active_request:
            prev = self._active_request
            combined = f"Previous request: {prev}; correction: {cleaned}"
            self._stop_event.set()
            self._speaking = False
            self.echo_gate.interrupted()
            self._active_request = combined
            self.correction_count += 1
            if self._on_request is not None:
                res = self._on_request(combined)
                if asyncio.iscoroutine(res):
                    await res
            ev = RealtimeEvent(
                kind="correction",
                text=combined,
                raw={"previous": prev, "correction": cleaned},
            )
            await self._emit(ev)
            return ev

        # 4. Normal user request dispatch.
        self._active_request = cleaned
        if self._on_request is not None:
            res = self._on_request(cleaned)
            if asyncio.iscoroutine(res):
                await res
        ev = RealtimeEvent(kind="user_transcript", text=cleaned)
        await self._emit(ev)
        return ev

    async def _run_stt_and_dispatch(
        self,
        audio_bytes: bytes,
        sample_rate: int,
        *,
        offload_sync_stt: bool = False,
    ) -> Optional[RealtimeEvent]:
        """Run STT and ``process_transcript`` for a VAD-segmented utterance."""
        assert self._stt_fn is not None
        try:
            if offload_sync_stt and not asyncio.iscoroutinefunction(self._stt_fn):
                stt_res = await asyncio.to_thread(self._stt_fn, audio_bytes, sample_rate)
            else:
                stt_res = self._stt_fn(audio_bytes, sample_rate)
            if asyncio.iscoroutine(stt_res):
                transcript = str(await stt_res or "")
            else:
                transcript = str(stt_res or "")
            return await self.process_transcript(transcript)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("LocalDuplexSession STT/dispatch failed: %s", exc)
            await self._emit(RealtimeEvent(kind="error", text=f"stt_dispatch_error:{exc}"))
            return None

    def _schedule_stt_dispatch(self, audio_bytes: bytes, sample_rate: int) -> asyncio.Task[Any]:
        task = asyncio.create_task(
            self._run_stt_and_dispatch(audio_bytes, sample_rate, offload_sync_stt=True),
            name="local-duplex-stt-dispatch",
        )
        self._dispatch_tasks.add(task)
        task.add_done_callback(self._dispatch_tasks.discard)
        return task

    async def _handle_audio_frame(
        self,
        pcm_bytes: bytes,
        *,
        sample_rate: Optional[int] = None,
        now: Optional[float] = None,
        nonblocking: bool = False,
    ) -> Optional[RealtimeEvent]:
        sr = int(sample_rate or self.config.sample_rate)
        gate_dec = self.echo_gate.evaluate(pcm_bytes, now=now)
        if not gate_dec.allow:
            return None

        if gate_dec.barge_in and self._speaking:
            self._stop_event.set()
            self._speaking = False
            self.echo_gate.interrupted(now=now)
            if self._on_stop is not None:
                try:
                    self._on_stop("barge_in")
                except Exception as exc:
                    logger.warning("LocalDuplexSession on_stop barge_in callback failed: %s", exc)
            await self._emit(RealtimeEvent(kind="barge_in"))

        vad_ev: VADEvent = self.vad.process_chunk(pcm_bytes)
        if vad_ev.state in ("speech_end", "noise_escape") and vad_ev.should_transmit and vad_ev.audio_bytes:
            if self._stt_fn is None:
                return RealtimeEvent(
                    kind="speech_audio",
                    audio_bytes=vad_ev.audio_bytes,
                    raw={"vad_state": vad_ev.state, "duration_ms": vad_ev.duration_ms},
                )
            if nonblocking:
                self._schedule_stt_dispatch(vad_ev.audio_bytes, sr)
                return RealtimeEvent(
                    kind="speech_dispatched",
                    audio_bytes=vad_ev.audio_bytes,
                    raw={"vad_state": vad_ev.state, "duration_ms": vad_ev.duration_ms},
                )
            return await self._run_stt_and_dispatch(
                vad_ev.audio_bytes, sr, offload_sync_stt=False
            )

        return None

    async def feed_audio(
        self,
        pcm_bytes: bytes,
        *,
        sample_rate: Optional[int] = None,
        now: Optional[float] = None,
    ) -> Optional[RealtimeEvent]:
        """Feed one microphone PCM16 chunk through EchoGate -> NoiseEscapeVAD -> STT."""
        return await self._handle_audio_frame(
            pcm_bytes,
            sample_rate=sample_rate,
            now=now,
            nonblocking=bool(self.config.async_dispatch),
        )

    async def feed_audio_nonblocking(
        self,
        pcm_bytes: bytes,
        *,
        sample_rate: Optional[int] = None,
        now: Optional[float] = None,
    ) -> Optional[RealtimeEvent]:
        """Feed one microphone PCM16 chunk, dispatching STT + ``on_request`` on a background task."""
        return await self._handle_audio_frame(
            pcm_bytes,
            sample_rate=sample_rate,
            now=now,
            nonblocking=True,
        )


__all__ = [
    "_token_overlap",
    "DuplexConfig",
    "LocalDuplexSession",
]
