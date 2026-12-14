"""
Shared speech-to-text (STT) helpers for gateway bots (Issue #2721).

Inbound voice notes are a first-class gateway experience, but the transcription
plumbing used to be off by default, un-wired, and inconsistent across channels.
This module centralises the two pieces every adapter needs so Telegram, Slack
and WhatsApp all transcribe inbound audio the same way:

- :func:`resolve_stt_config` — read the operator's ``stt`` block (carried through
  :class:`BotConfig.metadata` the same way ``max_inbound_media_bytes`` is) into a
  small :class:`SttConfig` with sane, on-by-default values.
- :func:`transcribe_media_path` — transcribe a local audio file via the existing
  ``tools.audio.stt_tool`` (which wraps the core ``AudioAgent.transcribe``), so the
  heavy whisper/litellm dependency stays in tools and out of core.

The design goal is graceful degradation: when STT is disabled or transcription
fails, callers fall back to a visible placeholder (e.g. ``"[Voice message
received]"``) instead of silently dropping the user's message.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional

logger = logging.getLogger(__name__)

# Default placeholder used when a voice note cannot be transcribed (STT off or
# failure). Keeps the turn reaching the agent instead of being dropped.
DEFAULT_VOICE_PLACEHOLDER = "[Voice message received]"


@dataclass
class SttConfig:
    """Resolved inbound speech-to-text policy for a channel.

    Attributes:
        enabled: Transcribe inbound audio. On by default (Issue #2721).
        echo_transcripts: Echo the recognised text back to the user.
        language: Optional forced language code (``"en"``, ``"es"`` …).
        model: Optional STT model override. Its provider prefix picks the
            provider (``openai/whisper-1``, ``groq/whisper-large-v3`` …). When
            unset, the first provider with a credential in the environment is
            used (see :func:`resolve_stt_model`).
    """

    enabled: bool = True
    echo_transcripts: bool = False
    language: Optional[str] = None
    model: Optional[str] = None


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


def resolve_stt_config(config: Any) -> SttConfig:
    """Resolve the effective :class:`SttConfig` for a runtime bot config.

    The core ``BotConfig`` dataclass has no ``stt`` field, so an operator's
    ``stt`` block (from YAML/CLI) is carried through its ``metadata`` passthrough
    dict — mirroring how ``max_inbound_media_bytes`` flows in ``_media.py``.

    Resolution order:

    1. ``config.metadata["stt"]`` (operator override; dict or bool),
    2. a direct ``config.stt`` attribute (schema-backed configs), then
    3. the on-by-default :class:`SttConfig`.

    A bare boolean (``stt: true`` / ``stt: false``) is accepted as a shorthand
    for ``{"enabled": <bool>}``.
    """
    raw: Any = None

    metadata = getattr(config, "metadata", None)
    if isinstance(metadata, dict) and "stt" in metadata:
        raw = metadata["stt"]
    if raw is None:
        raw = getattr(config, "stt", None)

    if raw is None:
        return SttConfig()

    if isinstance(raw, bool):
        return SttConfig(enabled=raw)

    if isinstance(raw, SttConfig):
        return raw

    if isinstance(raw, dict):
        base = SttConfig()
        return SttConfig(
            enabled=_coerce_bool(raw.get("enabled", base.enabled), base.enabled),
            echo_transcripts=_coerce_bool(
                raw.get("echo_transcripts", base.echo_transcripts),
                base.echo_transcripts,
            ),
            language=raw.get("language", base.language),
            model=raw.get("model", base.model),
        )

    # Unknown shape (e.g. a pydantic model): read attributes defensively.
    base = SttConfig()
    return SttConfig(
        enabled=_coerce_bool(getattr(raw, "enabled", base.enabled), base.enabled),
        echo_transcripts=_coerce_bool(
            getattr(raw, "echo_transcripts", base.echo_transcripts),
            base.echo_transcripts,
        ),
        language=getattr(raw, "language", base.language),
        model=getattr(raw, "model", base.model),
    )


# Cloud STT providers tried, in order, when no ``stt.model`` is configured
# (Issue #7628): the first one whose credential is present wins.
_STT_MODELS_BY_KEY = (
    ("OPENAI_API_KEY", "openai/whisper-1"),
    ("GROQ_API_KEY", "groq/whisper-large-v3"),
)

# Degraded-owner identity surfaced by ``gateway status``/``doctor``/``health()``.
_STT_OWNER = ("capability", "stt")


def resolve_stt_model(model: Optional[str] = None) -> Optional[str]:
    """Return the STT model to use, or ``None`` when no provider is available.

    An explicit ``model`` always wins. Otherwise the first provider in
    ``_STT_MODELS_BY_KEY`` whose API key is set is chosen, so a gateway with
    only a Groq key transcribes without extra configuration.
    """
    import os

    if model:
        return model
    for env_var, candidate in _STT_MODELS_BY_KEY:
        if os.environ.get(env_var):
            return candidate
    return None


def _stt_registry() -> Any:
    """The process-local degraded registry merged into gateway ``health()``."""
    try:
        from ._session import _DURABILITY_REGISTRY
    except Exception as e:  # pragma: no cover - defensive
        logger.debug("Degraded registry unavailable: %s", e)
        return None
    return _DURABILITY_REGISTRY


def _mark_stt_degraded(reason: str) -> None:
    registry = _stt_registry()
    if registry is None:
        return
    try:
        from praisonaiagents.gateway import DegradedOwner

        registry.mark(
            DegradedOwner(
                owner_kind=_STT_OWNER[0],
                owner_id=_STT_OWNER[1],
                state="cold",
                reason=reason,
                retry_hint=(
                    "set OPENAI_API_KEY or GROQ_API_KEY (or stt.model), "
                    "then run: praisonai gateway doctor"
                ),
            )
        )
    except Exception as e:  # pragma: no cover - defensive
        logger.debug("Could not record STT degradation: %s", e)


def _clear_stt_degraded() -> None:
    registry = _stt_registry()
    if registry is None:
        return
    try:
        registry.clear(*_STT_OWNER)
    except Exception as e:  # pragma: no cover - defensive
        logger.debug("Could not clear STT degradation: %s", e)


def transcribe_media_path(
    audio_path: str,
    *,
    language: Optional[str] = None,
    model: Optional[str] = None,
) -> Optional[str]:
    """Transcribe a local audio file to text via the shared STT tool.

    Reuses ``tools.audio.stt_tool`` (which wraps the core
    ``AudioAgent.transcribe``) so the heavy whisper/litellm dependency stays in
    tools. Returns the transcript, or ``None`` when transcription is
    unavailable or fails — callers should fall back to a placeholder rather than
    drop the message.

    When no model is configured and no provider credential is present, the call
    is skipped and an ``stt`` degraded capability is recorded so the gap shows
    up in ``gateway status``/``doctor`` instead of only as a placeholder.
    """
    if not audio_path:
        return None
    resolved = resolve_stt_model(model)
    if resolved is None:
        logger.warning(
            "Inbound voice not transcribed: no STT provider available. "
            "Set OPENAI_API_KEY or GROQ_API_KEY, or configure stt.model."
        )
        _mark_stt_degraded("no speech-to-text provider credential configured")
        return None
    model = resolved
    try:
        from praisonai_bot.tools.audio import stt_tool
    except Exception as e:  # pragma: no cover — optional heavy deps
        logger.warning("STT tool unavailable: %s", e)
        return None

    try:
        result = stt_tool(audio_path, language=language, model=model)
    except Exception as e:
        logger.error("Audio transcription error: %s", e)
        return None

    if result.get("success"):
        _clear_stt_degraded()
        text = (result.get("text") or "").strip()
        if text:
            logger.info("Transcribed voice message: %s...", text[:50])
            return text
        return None

    logger.warning("STT failed: %s", result.get("error"))
    return None


async def transcribe_audio_bytes(
    data: bytes,
    config: Any,
    *,
    filename: Optional[str] = None,
) -> str:
    """Cache, transcribe and clean up downloaded inbound audio (Issue #5929).

    One call for adapters that already hold the audio bytes (Discord, Signal),
    so they share the size cap, STT policy and graceful degradation with
    Telegram/Slack/WhatsApp. Always returns agent-consumable text: the
    transcript on success, otherwise :data:`DEFAULT_VOICE_PLACEHOLDER` so the
    voice note is never silently dropped.
    """
    import asyncio
    import os

    from ._media import cache_inbound_media, resolve_max_inbound_media_bytes

    stt_cfg = resolve_stt_config(config)
    max_bytes = resolve_max_inbound_media_bytes(config)
    if not stt_cfg.enabled or not data or not max_bytes or len(data) > max_bytes:
        return DEFAULT_VOICE_PLACEHOLDER

    try:
        path = cache_inbound_media(
            data, kind="audio", max_bytes=max_bytes, filename=filename
        )
    except Exception as e:
        logger.warning("Could not cache inbound audio: %s", e)
        return DEFAULT_VOICE_PLACEHOLDER
    try:
        text = await asyncio.to_thread(
            transcribe_media_path,
            path,
            language=stt_cfg.language,
            model=stt_cfg.model,
        )
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
    if not text:
        return DEFAULT_VOICE_PLACEHOLDER
    return f"[Voice message]: {text}" if stt_cfg.echo_transcripts else text


__all__ = [
    "SttConfig",
    "DEFAULT_VOICE_PLACEHOLDER",
    "resolve_stt_config",
    "resolve_stt_model",
    "transcribe_media_path",
    "transcribe_audio_bytes",
]
