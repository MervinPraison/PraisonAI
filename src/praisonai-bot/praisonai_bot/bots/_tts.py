"""
Shared text-to-speech (TTS) / voice-reply helpers for gateway bots (Issue #3623).

Inbound speech-to-text is a first-class, on-by-default, cross-platform gateway
feature (:mod:`_stt`). This module supplies the missing *outbound* counterpart:
a config-driven "reply in voice" path that mirrors ``stt`` exactly, so a bot can
speak back on any adapter that exposes a voice-send primitive — without the agent
hand-building ``MEDIA:/path [[audio_as_voice]]`` markers.

Two pieces, deliberately symmetrical with :mod:`_stt`:

- :func:`resolve_tts_config` — read the operator's ``voice`` (alias ``tts``) block
  (carried through :class:`BotConfig.metadata` the same way ``stt`` is) into a
  small :class:`TtsConfig`. Off by default (opt-in), unlike ``stt``.
- :func:`synthesize_voice_reply` — synthesise the agent's final text to a local
  voice-note file via the existing ``tools.audio.tts_tool`` (which wraps the core
  ``AudioAgent.speech``), so the heavy TTS provider dependency stays in tools and
  out of core and the bot layer.

Delivery of the produced file as a *native* voice note is left to the adapter
(Telegram ``send_voice``, WhatsApp voice note, Discord/Slack audio upload) — the
same graceful-degradation contract as media delivery. The agent keeps returning
plain text; voice is a transport concern the gateway owns, exactly like STT.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Iterable, Iterator, Optional

logger = logging.getLogger(__name__)

# Delivery modes (parallel to the STT on/off switch, but with the intuitive
# symmetry mode that only speaks back when the user spoke first):
#   "off"           — never reply in voice (default; today's behaviour).
#   "always"        — every reply is also sent as a voice note.
#   "match_inbound" — reply in voice only when the incoming message was a voice
#                     memo (the natural mirror of inbound STT).
MODE_OFF = "off"
MODE_ALWAYS = "always"
MODE_MATCH_INBOUND = "match_inbound"
_VALID_MODES = {MODE_OFF, MODE_ALWAYS, MODE_MATCH_INBOUND}


@dataclass
class TtsConfig:
    """Resolved outbound voice-reply policy for a channel.

    Attributes:
        enabled: Master switch. Off by default (opt-in), the mirror of STT's
            on-by-default inbound transcription.
        mode: ``off`` | ``always`` | ``match_inbound``. Ignored when
            ``enabled`` is ``False``.
        model: Optional TTS model override (default: ``openai/gpt-audio-1.5``).
        voice: Optional voice name (e.g. ``"alloy"``).
        speed: Optional speaking-rate multiplier passed through to the provider.
        format: Output audio format. ``ogg``/``opus`` are the voice-note native
            formats (default ``ogg``).
        max_chars: Skip TTS for replies longer than this many characters
            (``0`` disables the cap). Keeps very long text from being narrated.
        stream: Opt-in incremental synthesis. When ``True`` the reply is
            chunked into sentences and each is synthesised and delivered as it
            becomes available, so time-to-first-audio is first-sentence latency
            instead of full-response latency. Falls back to a single whole-clip
            synth when off (default) or unavailable.
    """

    enabled: bool = False
    mode: str = MODE_OFF
    model: Optional[str] = None
    voice: Optional[str] = None
    speed: Optional[float] = None
    format: str = "ogg"
    max_chars: int = 4000
    stream: bool = False


# String tokens treated as booleans for text-backed config (YAML/env).
_TRUE_TOKENS = {"true", "1", "yes", "on"}
_FALSE_TOKENS = {"false", "0", "no", "off"}


def _coerce_bool(value: Any, default: bool) -> bool:
    """Coerce ``value`` to a bool without ``bool("false") is True`` surprises."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        token = value.strip().lower()
        if token in _TRUE_TOKENS:
            return True
        if token in _FALSE_TOKENS:
            return False
    return default


def _coerce_mode(value: Any, default: str) -> str:
    """Normalise a mode string; unknown values fall back to ``default``."""
    if isinstance(value, str):
        token = value.strip().lower().replace("-", "_")
        if token in _VALID_MODES:
            return token
    return default


def _coerce_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _coerce_float(value: Any, default: Optional[float]) -> Optional[float]:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _from_mapping(get: Any) -> TtsConfig:
    """Build a :class:`TtsConfig` from a ``get(key, default)`` accessor."""
    base = TtsConfig()
    enabled = _coerce_bool(get("enabled", base.enabled), base.enabled)
    # A bare ``mode`` other than "off" implies the operator wants voice on, so
    # honour it even if ``enabled`` was omitted — the intuitive shorthand.
    mode = _coerce_mode(get("mode", base.mode), base.mode)
    if not enabled and mode != MODE_OFF and get("enabled", None) is None:
        enabled = True
    return TtsConfig(
        enabled=enabled,
        mode=mode,
        model=get("model", base.model),
        voice=get("voice", base.voice),
        speed=_coerce_float(get("speed", base.speed), base.speed),
        format=str(get("format", base.format) or base.format),
        max_chars=_coerce_int(get("max_chars", base.max_chars), base.max_chars),
        stream=_coerce_bool(get("stream", base.stream), base.stream),
    )


def resolve_tts_config(config: Any) -> TtsConfig:
    """Resolve the effective :class:`TtsConfig` for a runtime bot config.

    The core ``BotConfig`` dataclass has no ``voice`` field, so an operator's
    ``voice`` (or ``tts``) block flows through its ``metadata`` passthrough dict
    — mirroring how ``stt`` is resolved in :func:`_stt.resolve_stt_config`.

    Resolution order:

    1. ``config.metadata["voice"]`` / ``["tts"]`` (operator override),
    2. a direct ``config.voice`` / ``config.tts`` attribute, then
    3. the off-by-default :class:`TtsConfig`.

    A bare boolean (``voice: true``) is accepted as ``{"enabled": <bool>}``.
    """
    raw: Any = None

    metadata = getattr(config, "metadata", None)
    if isinstance(metadata, dict):
        if "voice" in metadata:
            raw = metadata["voice"]
        elif "tts" in metadata:
            raw = metadata["tts"]
    if raw is None:
        raw = getattr(config, "voice", None)
    if raw is None:
        raw = getattr(config, "tts", None)

    if raw is None:
        return TtsConfig()

    if isinstance(raw, bool):
        return TtsConfig(enabled=raw, mode=MODE_ALWAYS if raw else MODE_OFF)

    if isinstance(raw, TtsConfig):
        return raw

    if isinstance(raw, dict):
        return _from_mapping(lambda k, d=None: raw.get(k, d))

    # Unknown shape (e.g. a pydantic model): read attributes defensively.
    return _from_mapping(lambda k, d=None: getattr(raw, k, d))


def should_voice_reply(cfg: TtsConfig, *, inbound_was_voice: bool) -> bool:
    """Return True if this reply should be spoken, given the resolved policy.

    Centralises the mode logic so every adapter branches identically:
    ``off`` never speaks, ``always`` always speaks, and ``match_inbound`` speaks
    only when the incoming message was itself a voice memo.
    """
    if not cfg.enabled or cfg.mode == MODE_OFF:
        return False
    if cfg.mode == MODE_MATCH_INBOUND:
        return bool(inbound_was_voice)
    return True


def synthesize_voice_reply(text: str, cfg: TtsConfig) -> Optional[str]:
    """Synthesise ``text`` to a local voice-note file, or ``None`` on skip/fail.

    Reuses ``tools.audio.tts_tool`` (which wraps the core ``AudioAgent.speech``)
    so the heavy TTS provider dependency stays in tools. Returns the path to the
    produced audio file, or ``None`` when there is nothing to say, the reply is
    too long, or synthesis is unavailable/fails — callers fall back to plain
    text rather than dropping the reply.
    """
    if not text or not text.strip():
        return None
    if cfg.max_chars and cfg.max_chars > 0 and len(text) > cfg.max_chars:
        logger.info(
            "Skipping voice reply: %d chars exceeds max_chars=%d",
            len(text),
            cfg.max_chars,
        )
        return None

    try:
        from praisonai_bot.tools.audio import tts_tool
    except Exception as e:  # pragma: no cover — optional heavy deps
        logger.warning("TTS tool unavailable: %s", e)
        return None

    try:
        result = tts_tool(
            text,
            voice=cfg.voice,
            model=cfg.model,
            output_format=cfg.format or "ogg",
            speed=cfg.speed,
        )
    except Exception as e:
        logger.error("Voice reply synthesis error: %s", e)
        return None

    if result.get("success"):
        path = result.get("audio_path")
        if path:
            logger.info("Synthesised voice reply: %s", path)
            return path
        return None

    logger.warning("TTS failed: %s", result.get("error"))
    return None


# Sentence boundary: end punctuation (. ! ? … and their CJK forms) plus any
# trailing closing quotes/brackets, followed by whitespace or end-of-text. The
# closing quotes are consumed (kept with the sentence); the whitespace/EOT is a
# lookahead so it stays with the next clause. Deliberately simple — the goal is
# low time-to-first-audio, not perfect prosody.
_SENTENCE_END_RE = re.compile(r"[.!?…。！？][\"'”’)\]]*(?=\s|$)")


def split_sentences(text: str) -> list[str]:
    """Split ``text`` into sentence-ish clauses for incremental synthesis.

    Splits on end punctuation followed by whitespace, keeping the punctuation
    with its sentence. Trailing text without a terminator is returned as a final
    clause so nothing is dropped. Empty/whitespace-only input yields ``[]``.
    """
    if not text or not text.strip():
        return []
    clauses: list[str] = []
    start = 0
    for match in _SENTENCE_END_RE.finditer(text):
        end = match.end()
        clause = text[start:end].strip()
        if clause:
            clauses.append(clause)
        start = end
    tail = text[start:].strip()
    if tail:
        clauses.append(tail)
    return clauses


def iter_sentences(
    text_chunks: Iterable[str], *, flush_remainder: bool = True
) -> Iterator[str]:
    """Yield complete sentences from a stream of text deltas as they close.

    Buffers incoming deltas and emits a clause the moment its terminator
    arrives, so a caller can synthesise sentence-by-sentence while the model is
    still generating. Any unterminated remainder is yielded once the source is
    exhausted (unless ``flush_remainder`` is ``False``).
    """
    buffer = ""
    for chunk in text_chunks:
        if not chunk:
            continue
        buffer += chunk
        while True:
            match = _SENTENCE_END_RE.search(buffer)
            if not match:
                break
            end = match.end()
            # A terminator sitting at the very end of the buffer is ambiguous:
            # the next delta may continue it (e.g. "3." + "14" → "3.14"). Hold it
            # until more text confirms the boundary; the trailing flush emits it
            # if the source is exhausted.
            if end == len(buffer):
                break
            clause = buffer[:end].strip()
            buffer = buffer[end:]
            if clause:
                yield clause
    if flush_remainder:
        tail = buffer.strip()
        if tail:
            yield tail


def stream_voice_reply_clips(
    text_chunks: Iterable[str], cfg: TtsConfig
) -> Iterator[str]:
    """Synthesise voice-note clips sentence-by-sentence from streamed text.

    Consumes an iterable of text deltas (the same deltas the text stream
    consumer sees), groups them into sentences via :func:`iter_sentences`, and
    yields the path to a synthesised clip for each sentence as it completes —
    the incremental counterpart to :func:`synthesize_voice_reply`.

    Failure semantics are audible-output-aware: a synthesis failure for a clause
    is skipped (logged) rather than aborting the whole turn, so partial audio
    already delivered is never replayed. Callers that need whole-file fallback
    should detect an empty stream (no clips yielded) and fall back to
    :func:`synthesize_voice_reply` on the full text.
    """
    for sentence in iter_sentences(text_chunks):
        path = synthesize_voice_reply(sentence, cfg)
        if path:
            yield path


def audio_mime_type(path: str) -> str:
    """MIME type to upload a voice clip under; ``ogg`` and ``opus`` both hold Ogg Opus."""
    ext = os.path.splitext(path)[1].lower().lstrip(".")
    return {"mp3": "audio/mpeg", "opus": "audio/ogg", "m4a": "audio/mp4"}.get(ext, f"audio/{ext or 'ogg'}")


def _discard(path: Optional[str]) -> None:
    if path and os.path.exists(path):
        try:
            os.remove(path)
        except OSError as e:
            logger.debug("Could not remove voice clip %s: %s", path, e)


async def deliver_voice_reply(
    text: str,
    config: Any,
    deliver: Callable[[str], Awaitable[Any]],
    *,
    inbound_was_voice: bool = False,
) -> bool:
    """Synthesise ``text`` per the ``voice`` policy and hand clips to ``deliver``.

    The platform-neutral outbound-voice path shared by every adapter: the
    adapter only supplies ``deliver(path)`` (its native voice/audio send). With
    ``stream`` on, multi-sentence replies are delivered clip by clip; if nothing
    has played yet a failure falls back to one whole-file clip, and once audio
    has played it is never replayed. Best-effort: errors are logged, the text
    reply already sent stands, and clips are deleted after delivery. Returns
    ``True`` when at least one clip was delivered.
    """
    if not text or not text.strip():
        return False
    try:
        cfg = resolve_tts_config(config)
    except (TypeError, ValueError, OverflowError) as exc:
        logger.warning("Invalid voice reply configuration: %s", type(exc).__name__)
        return False
    if not should_voice_reply(cfg, inbound_was_voice=inbound_was_voice):
        return False

    delivered_any = False
    over_cap = bool(cfg.max_chars and cfg.max_chars > 0 and len(text) > cfg.max_chars)
    if cfg.stream and not over_cap:
        sentences = split_sentences(text)
        if len(sentences) > 1:
            try:
                for sentence in sentences:
                    clip = await asyncio.to_thread(synthesize_voice_reply, sentence, cfg)
                    if not clip or not os.path.exists(clip):
                        if delivered_any:
                            continue
                        break
                    try:
                        await deliver(clip)
                    finally:
                        _discard(clip)
                    delivered_any = True
            except Exception as e:
                logger.error("Failed to stream voice reply: %s", e)
            if delivered_any:
                return True

    audio_path: Optional[str] = None
    try:
        audio_path = await asyncio.to_thread(synthesize_voice_reply, text, cfg)
        if not audio_path or not os.path.exists(audio_path):
            return False
        await deliver(audio_path)
        return True
    except Exception as e:
        logger.error("Failed to send voice reply: %s", e)
        return False
    finally:
        _discard(audio_path)


__all__ = [
    "TtsConfig",
    "audio_mime_type",
    "deliver_voice_reply",
    "MODE_OFF",
    "MODE_ALWAYS",
    "MODE_MATCH_INBOUND",
    "resolve_tts_config",
    "should_voice_reply",
    "synthesize_voice_reply",
    "split_sentences",
    "iter_sentences",
    "stream_voice_reply_clips",
]
