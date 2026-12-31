"""Zero-extra STT, TTS, and provider-agnostic VLM action planner factories.

Uses only Python stdlib plus already-required ``praisonaiagents`` dependencies
(``openai`` lazily imported when OpenAI endpoints are used, and
``praisonaiagents.tools.url_safety.safe_fetch`` for Anthropic/Gemini REST).
"""

from __future__ import annotations

import base64
import importlib.util
import io
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
import wave
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from praisonaiagents.computer.protocols import (
    A11yTree,
    ComputerAction,
    FrameEnvelope,
    NormPoint,
)

from .resampler import resample_pcm16

logger = logging.getLogger(__name__)

DEFAULT_VLM_SYSTEM_PROMPT: str = (
    "You are a precise desktop computer-use vision planner. "
    "Use normalized NORM1000 coordinates in [0, 1000] where (0, 0) is top-left "
    "and (1000, 1000) is bottom-right. "
    "Respond ONLY with a single strict JSON object matching this schema:\n"
    "{\n"
    '  "verb": "click|double_click|right_click|move|drag|scroll|type|press|hotkey|wait|launch|stop",\n'
    '  "x": number or null,\n'
    '  "y": number or null,\n'
    '  "end_x": number or null,\n'
    '  "end_y": number or null,\n'
    '  "text": string or "",\n'
    '  "app_name": "<optional app name for launch>",\n'
    '  "key": string or "",\n'
    '  "keys": [string, ...],\n'
    '  "delta_x": integer or 0,\n'
    '  "delta_y": integer or 0,\n'
    '  "duration_ms": integer or 0,\n'
    '  "target_ref": string or null,\n'
    '  "label": "short human-readable label for overlay",\n'
    '  "thought": "brief reasoning",\n'
    '  "done": boolean,\n'
    '  "final_answer": string or ""\n'
    "}\n"
    "Guidelines:\n"
    '- Use "key" for verb="press" (e.g. "Return", "Escape", "Tab"), "keys" for verb="hotkey", and "duration_ms" for verb="wait".\n'
    '- For verb="scroll", use pixel units in "delta_x" and "delta_y": negative delta_y scrolls down (e.g. -300), positive delta_y scrolls up; negative delta_x scrolls left, positive delta_x scrolls right.\n'
    '- Match runtime OS shortcuts: on macOS use "cmd" (e.g. ["cmd", "l"]); on Windows/Linux use "ctrl" (e.g. ["ctrl", "l"]).\n'
    "- When the Accessibility Tree includes @(x,y) coordinates for a matching control, prefer those exact coordinates over visual estimation (and set target_ref when available).\n"
    '- To open or switch to an application (including as step 1 of a multi-step goal like "Open Chrome and search..."), use verb: "launch" with app_name.\n'
    "- Set done=true and verb='stop' when the goal is complete."
)

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

_CLOUD_PREFIXES = (
    "openai/",
    "anthropic/",
    "gemini/",
    "google/",
    "openrouter/",
    "azure/",
    "bedrock/",
    "vertex_ai/",
    "groq/",
    "mistral/",
    "cohere/",
    "together/",
    "deepseek/",
    "xai/",
    "fireworks/",
    "perplexity/",
)

_BARE_CLOUD_MODEL_PREFIXES = (
    "gpt-",
    "chatgpt-",
    "o1",
    "o3",
    "o4",
)

_REASONING_TOKEN_MODEL_RE = re.compile(
    r"^(?:gpt-[56](?:$|[^0-9])|o[134](?:$|[-:_.\s]|mini|pro|preview))"
)

_REASONING_NONE_EFFORT_MODEL_RE = re.compile(
    r"^(?:gpt-6(?:$|[^0-9])|gpt-5\.[1-9][0-9]*(?:$|[^0-9]))"
)

_WINDOWS_SAPI_TTS_SCRIPT = (
    "[Console]::InputEncoding = [System.Text.UTF8Encoding]::new($false); "
    "Add-Type -AssemblyName System.Speech; "
    "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
    "try { "
    "$s.SetOutputToWaveFile($env:PRAISONAI_TTS_OUT); "
    "$text = [Console]::In.ReadToEnd(); "
    "$s.Speak($text); "
    "} finally { $s.Dispose(); }"
)

_LOCAL_OLLAMA_PREFIXES = (
    "ollama/",
    "ollama_chat/",
    "mertkayacs/",
    "qwen3-vl",
    "qwen2.5vl",
    "qwen2.5-vl",
    "qwen2-vl",
    "gemma4",
    "gemma3",
    "minicpm-v",
    "llava",
    "moondream",
    "llama3.2-vision",
    "bakllava",
)

_CODE_FENCE_RE = re.compile(r"^```[a-zA-Z0-9_-]*\s*|\s*```$", re.MULTILINE)


def pcm16_to_wav_bytes(
    pcm_bytes: bytes,
    sample_rate: int = 16000,
    channels: int = 1,
) -> bytes:
    """Wrap raw 16-bit signed little-endian PCM bytes in a standard RIFF WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(max(1, int(channels)))
        wf.setsampwidth(2)
        wf.setframerate(max(1, int(sample_rate)))
        wf.writeframes(bytes(pcm_bytes or b""))
    return buf.getvalue()


def _wav_bytes_to_pcm16(
    wav_bytes: bytes,
    *,
    target_sample_rate: Optional[int] = None,
) -> bytes:
    """Extract raw 16-bit LE mono PCM bytes from WAV bytes, resampling if requested."""
    raw = bytes(wav_bytes or b"")
    if not raw:
        return b""
    try:
        with wave.open(io.BytesIO(raw), "rb") as wf:
            src_rate = wf.getframerate()
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            frames = wf.readframes(wf.getnframes())
    except wave.Error:
        # Fallback: strip standard 44-byte RIFF/WAVE header if present.
        if raw.startswith(b"RIFF") and len(raw) > 44:
            return raw[44:]
        return raw

    if sampwidth == 2 and channels > 1:
        # Downmix interleaved multi-channel PCM16 to mono by keeping channel 0.
        step = channels * 2
        frames = b"".join(frames[i : i + 2] for i in range(0, len(frames) - (len(frames) % step), step))
    if target_sample_rate is not None and src_rate != target_sample_rate and frames:
        frames = resample_pcm16(frames, src_rate, target_sample_rate)
    return frames


def _is_loopback_url(url: Optional[str]) -> bool:
    if not url:
        return False
    raw = str(url).strip()
    if not raw:
        return False
    parsed = urllib.parse.urlparse(raw if "://" in raw else f"http://{raw}")
    if (parsed.scheme or "").lower() not in ("http", "https"):
        return False
    host = (parsed.hostname or "").strip().lower().strip("[]")
    return host in _LOOPBACK_HOSTS


def _is_ollama_or_local_model(model: str) -> bool:
    raw = (model or "").strip().lower()
    if not raw:
        return False
    if raw.startswith(("ollama/", "ollama_chat/")):
        return True
    if (
        raw.startswith(_CLOUD_PREFIXES)
        or _is_anthropic_model(raw)
        or _is_gemini_model(raw)
        or _is_openrouter_model(raw)
        or raw.startswith(_BARE_CLOUD_MODEL_PREFIXES)
    ):
        return False
    if raw.startswith(_LOCAL_OLLAMA_PREFIXES):
        return True
    if ":" in raw:
        return True
    return False


def _normalize_openai_model_id(model_name: str) -> str:
    """Strip optional ``openrouter/`` and ``openai/`` prefixes and lowercase."""
    raw = (model_name or "").strip().lower()
    if raw.startswith("openrouter/"):
        raw = raw[len("openrouter/") :]
    if raw.startswith("openai/"):
        raw = raw[len("openai/") :]
    return raw


def _uses_max_completion_tokens(model_name: str) -> bool:
    """Return True for OpenAI GPT-5/GPT-6 and o1/o3/o4 reasoning models."""
    return bool(_REASONING_TOKEN_MODEL_RE.match(_normalize_openai_model_id(model_name)))


def _default_reasoning_effort(model_name: str) -> Optional[str]:
    """Return the lowest-latency ``reasoning_effort`` for OpenAI reasoning models.

    GPT-6 and GPT-5.1+/5.2+/5.4+ support ``"none"`` to avoid hidden reasoning tokens
    exhausting ``max_completion_tokens`` or adding multi-second VLM latency; earlier
    GPT-5 and o-series reasoning models use ``"low"``. Non-reasoning models return ``None``.
    """
    raw = _normalize_openai_model_id(model_name)
    if not _REASONING_TOKEN_MODEL_RE.match(raw):
        return None
    if _REASONING_NONE_EFFORT_MODEL_RE.match(raw):
        return "none"
    return "low"


def _is_bad_request_error(exc: BaseException) -> bool:
    """Return True only when *exc* represents an HTTP 400 / OpenAI BadRequestError."""
    if getattr(exc, "status_code", None) == 400:
        return True
    resp = getattr(exc, "response", None)
    if resp is not None and getattr(resp, "status_code", None) == 400:
        return True
    if type(exc).__name__ == "BadRequestError":
        return True
    try:
        import openai

        bad_req_cls = getattr(openai, "BadRequestError", None)
        if isinstance(bad_req_cls, type) and isinstance(exc, bad_req_cls):
            return True
    except Exception as imp_exc:
        logger.debug("Unable to inspect openai.BadRequestError: %s", imp_exc)
    return False


def _is_anthropic_model(model: str) -> bool:
    raw = (model or "").strip().lower()
    return raw.startswith("anthropic/") or raw.startswith("claude-")


def _is_gemini_model(model: str) -> bool:
    raw = (model or "").strip().lower()
    return raw.startswith(("gemini/", "google/", "gemini-"))


def _is_openrouter_model(model: str) -> bool:
    raw = (model or "").strip().lower()
    return raw.startswith("openrouter/")


# ---------------------------------------------------------------------------
# STT Factory
# ---------------------------------------------------------------------------


def build_default_stt_fn(
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    local_only: bool = False,
) -> Tuple[Optional[Callable[[bytes, int], str]], str, Optional[str]]:
    """Build a zero-extra STT callable returning ``(stt_fn, backend_name, error_hint)``.

    Order:
    1. When ``not local_only`` and an OpenAI key is available (explicit or ``OPENAI_API_KEY``),
       calls ``/v1/audio/transcriptions`` with ``gpt-transcribe`` (falling back to local STT
       on OpenAI, or ``whisper-1`` only for non-OpenAI compatible ``base_url`` servers).
    2. Local probe order: ``mlx_whisper``, ``faster_whisper``, ``whisper-cli`` / ``whisper``.
    3. Otherwise returns ``(None, "unavailable", actionable_hint)``.
    """
    resolved_key = (api_key or os.environ.get("OPENAI_API_KEY") or "").strip()
    if not local_only and resolved_key:
        client_kwargs: Dict[str, Any] = {"api_key": resolved_key}
        if base_url:
            client_kwargs["base_url"] = base_url

        def _openai_stt(pcm_bytes: bytes, sample_rate: int = 16000) -> str:
            if not pcm_bytes:
                return ""
            from openai import OpenAI
            from urllib.parse import urlparse

            client = OpenAI(**client_kwargs)
            wav_bytes = pcm16_to_wav_bytes(pcm_bytes, sample_rate=sample_rate, channels=1)
            buf = io.BytesIO(wav_bytes)
            buf.name = "audio.wav"
            client_base = str(
                getattr(client, "base_url", None)
                or base_url
                or os.environ.get("OPENAI_BASE_URL")
                or "https://api.openai.com/v1/"
            )
            host = (urlparse(client_base).hostname or "").lower()
            is_openai = host == "api.openai.com" or host.endswith(".openai.com")
            if is_openai:
                try:
                    resp = client.audio.transcriptions.create(
                        model="gpt-transcribe",
                        file=buf,
                    )
                except Exception as exc:
                    # OpenAI retires whisper-1 on Feb 26, 2027; never fall back to it on OpenAI.
                    local_stt, backend, _hint = build_default_stt_fn(local_only=True)
                    if local_stt is None:
                        raise
                    logger.warning(
                        "OpenAI transcription failed (%s, status %s); using %s instead.",
                        type(exc).__name__,
                        getattr(exc, "status_code", None),
                        backend,
                    )
                    return local_stt(pcm_bytes, sample_rate)
            else:
                # A server that copies OpenAI's API, set through the base URL.
                try:
                    resp = client.audio.transcriptions.create(
                        model="gpt-transcribe",
                        file=buf,
                    )
                except Exception as primary_exc:
                    logger.debug(
                        "gpt-transcribe failed (%s); falling back to whisper-1",
                        primary_exc,
                    )
                    buf.seek(0)
                    resp = client.audio.transcriptions.create(
                        model="whisper-1",
                        file=buf,
                    )
            text = getattr(resp, "text", None)
            if text is None:
                text = resp.get("text", "") if isinstance(resp, Mapping) else str(resp)
            return str(text or "").strip()

        return _openai_stt, "openai", None

    # Local STT probe 1: mlx_whisper
    if importlib.util.find_spec("mlx_whisper") is not None:
        def _mlx_whisper_stt(pcm_bytes: bytes, sample_rate: int = 16000) -> str:
            if not pcm_bytes:
                return ""
            prev_hf_offline = os.environ.get("HF_HUB_OFFLINE")
            prev_tf_offline = os.environ.get("TRANSFORMERS_OFFLINE")
            hf_constants = sys.modules.get("huggingface_hub.constants")
            prev_hf_const: Optional[bool] = None
            if local_only:
                os.environ["HF_HUB_OFFLINE"] = "1"
                os.environ["TRANSFORMERS_OFFLINE"] = "1"
                if hf_constants is not None and hasattr(hf_constants, "HF_HUB_OFFLINE"):
                    prev_hf_const = bool(hf_constants.HF_HUB_OFFLINE)
                    hf_constants.HF_HUB_OFFLINE = True

            wav_bytes = pcm16_to_wav_bytes(pcm_bytes, sample_rate=sample_rate, channels=1)
            tmp_path = ""
            try:
                import mlx_whisper  # type: ignore[import-not-found]

                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                    tf.write(wav_bytes)
                    tmp_path = tf.name
                try:
                    res = mlx_whisper.transcribe(tmp_path)
                except Exception as exc:
                    if local_only:
                        raise RuntimeError(
                            "local_only_blocked: mlx-whisper model files are missing from the "
                            "local offline cache. Pre-download the Whisper model while online "
                            f"before using Local-Only mode ({exc})."
                        ) from exc
                    raise
                if isinstance(res, Mapping):
                    return str(res.get("text", "") or "").strip()
                return str(res or "").strip()
            finally:
                if local_only:
                    if prev_hf_offline is None:
                        os.environ.pop("HF_HUB_OFFLINE", None)
                    else:
                        os.environ["HF_HUB_OFFLINE"] = prev_hf_offline
                    if prev_tf_offline is None:
                        os.environ.pop("TRANSFORMERS_OFFLINE", None)
                    else:
                        os.environ["TRANSFORMERS_OFFLINE"] = prev_tf_offline
                    if hf_constants is not None and prev_hf_const is not None:
                        hf_constants.HF_HUB_OFFLINE = prev_hf_const
                    elif hf_constants is None and prev_hf_offline != "1":
                        loaded_const = sys.modules.get("huggingface_hub.constants")
                        if loaded_const is not None and hasattr(loaded_const, "HF_HUB_OFFLINE"):
                            loaded_const.HF_HUB_OFFLINE = False
                if tmp_path and os.path.exists(tmp_path):
                    try:
                        os.unlink(tmp_path)
                    except OSError as exc:
                        logger.debug("Failed to unlink temp STT wav %s: %s", tmp_path, exc)

        return _mlx_whisper_stt, "mlx_whisper", None

    # Local STT probe 2: faster_whisper
    if importlib.util.find_spec("faster_whisper") is not None:
        _fw_model_box: List[Any] = []

        def _faster_whisper_stt(pcm_bytes: bytes, sample_rate: int = 16000) -> str:
            if not pcm_bytes:
                return ""
            from faster_whisper import WhisperModel  # type: ignore[import-not-found]

            if not _fw_model_box:
                try:
                    if local_only:
                        _fw_model_box.append(
                            WhisperModel("base", compute_type="int8", local_files_only=True)
                        )
                    else:
                        _fw_model_box.append(WhisperModel("base", compute_type="int8"))
                except Exception as exc:
                    if local_only:
                        raise RuntimeError(
                            "local_only_blocked: faster-whisper model 'base' is missing from "
                            "the local offline cache. Pre-download the model while online "
                            f"before using Local-Only mode ({exc})."
                        ) from exc
                    raise
            model = _fw_model_box[0]
            wav_bytes = pcm16_to_wav_bytes(pcm_bytes, sample_rate=sample_rate, channels=1)
            tmp_path = ""
            try:
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                    tf.write(wav_bytes)
                    tmp_path = tf.name
                segments, _info = model.transcribe(tmp_path)
                return " ".join(str(getattr(seg, "text", "")).strip() for seg in segments).strip()
            finally:
                if tmp_path and os.path.exists(tmp_path):
                    try:
                        os.unlink(tmp_path)
                    except OSError as exc:
                        logger.debug("Failed to unlink temp STT wav %s: %s", tmp_path, exc)

        return _faster_whisper_stt, "faster_whisper", None

    # Local STT probe 3: whisper-cli / whisper binary
    whisper_bin = shutil.which("whisper-cli") or shutil.which("whisper")
    if whisper_bin:
        is_cpp_cli = os.path.basename(whisper_bin).startswith("whisper-cli")

        def _whisper_cli_stt(pcm_bytes: bytes, sample_rate: int = 16000) -> str:
            if not pcm_bytes:
                return ""
            wav_bytes = pcm16_to_wav_bytes(pcm_bytes, sample_rate=sample_rate, channels=1)
            tmp_path = ""
            try:
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                    tf.write(wav_bytes)
                    tmp_path = tf.name
                cmd = (
                    [whisper_bin, "-nt", "-f", tmp_path]
                    if is_cpp_cli
                    else [whisper_bin, tmp_path, "--output_format", "txt"]
                )
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=60.0,
                    check=True,
                )
                return (proc.stdout or "").strip()
            finally:
                if tmp_path and os.path.exists(tmp_path):
                    try:
                        os.unlink(tmp_path)
                    except OSError as exc:
                        logger.debug("Failed to unlink temp STT wav %s: %s", tmp_path, exc)

        return _whisper_cli_stt, "whisper_cli", None

    return (
        None,
        "unavailable",
        "Local-Only mode requires mlx-whisper, faster-whisper, or whisper-cli "
        "— or disable Local-Only with an OpenAI API key.",
    )


# ---------------------------------------------------------------------------
# TTS Factory (always returns 24 kHz 16-bit LE mono PCM bytes)
# ---------------------------------------------------------------------------


def build_default_tts_fn(
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    local_only: bool = False,
) -> Tuple[Optional[Callable[[str], bytes]], str]:
    """Build a zero-extra TTS callable returning 24 kHz 16-bit LE mono PCM bytes.

    Returns ``(tts_fn, backend_name)``.
    """
    resolved_key = (api_key or os.environ.get("OPENAI_API_KEY") or "").strip()
    if not local_only and resolved_key:
        client_kwargs: Dict[str, Any] = {"api_key": resolved_key}
        if base_url:
            client_kwargs["base_url"] = base_url

        def _openai_tts(text: str) -> bytes:
            cleaned = str(text or "").strip()
            if not cleaned:
                return b""
            from openai import OpenAI
            from praisonaiagents.llm.speech import (
                chat_audio_bytes,
                chat_audio_request,
                default_speech_model,
                uses_chat_audio,
            )

            client = OpenAI(**client_kwargs)
            client_base = str(
                getattr(client, "base_url", None)
                or base_url
                or os.environ.get("OPENAI_BASE_URL")
                or "https://api.openai.com/v1/"
            )
            model = default_speech_model(client_base)
            if uses_chat_audio(model, client_base):
                try:
                    resp = client.chat.completions.create(
                        model=model.removeprefix("openai/"),
                        **chat_audio_request(cleaned, response_format="pcm"),
                    )
                    return chat_audio_bytes(resp, cleaned)
                except Exception as exc:
                    # Free-tier keys have no access to this model.
                    local_tts, backend = build_default_tts_fn(local_only=True)
                    if local_tts is None:
                        raise
                    logger.warning(
                        "OpenAI speech failed (%s, status %s); using %s instead.",
                        type(exc).__name__,
                        getattr(exc, "status_code", None),
                        backend,
                    )
                    return local_tts(cleaned)
            # A server that copies OpenAI's API, set through the base URL.
            try:
                resp = client.audio.speech.create(
                    model="gpt-4o-mini-tts",
                    voice="alloy",
                    input=cleaned,
                    response_format="pcm",
                )
            except Exception as primary_exc:
                logger.debug(
                    "gpt-4o-mini-tts failed (%s); falling back to tts-1",
                    primary_exc,
                )
                resp = client.audio.speech.create(
                    model="tts-1",
                    voice="alloy",
                    input=cleaned,
                    response_format="pcm",
                )
            if hasattr(resp, "content") and isinstance(resp.content, (bytes, bytearray)):
                return bytes(resp.content)
            if hasattr(resp, "read"):
                return bytes(resp.read())
            return bytes(resp or b"")

        return _openai_tts, "openai"

    if sys.platform == "darwin" and shutil.which("say"):
        say_bin = shutil.which("say") or "say"

        def _macos_say_tts(text: str) -> bytes:
            cleaned = str(text or "").strip()
            if not cleaned:
                return b""
            tmp_path = ""
            try:
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                    tmp_path = tf.name
                subprocess.run(
                    [say_bin, "-o", tmp_path, "--data-format=LEI16@24000", "-f", "-"],
                    input=cleaned.encode("utf-8"),
                    capture_output=True,
                    timeout=30.0,
                    check=True,
                )
                with open(tmp_path, "rb") as fh:
                    wav_bytes = fh.read()
                return _wav_bytes_to_pcm16(wav_bytes, target_sample_rate=24000)
            finally:
                if tmp_path and os.path.exists(tmp_path):
                    try:
                        os.unlink(tmp_path)
                    except OSError as exc:
                        logger.debug("Failed to unlink temp TTS wav %s: %s", tmp_path, exc)

        return _macos_say_tts, "macos_say"

    if sys.platform.startswith("linux"):
        espeak_bin = shutil.which("espeak-ng") or shutil.which("espeak")
        if espeak_bin:
            def _espeak_tts(text: str) -> bytes:
                cleaned = str(text or "").strip()
                if not cleaned:
                    return b""
                proc = subprocess.run(
                    [espeak_bin, "--stdout", "--stdin"],
                    input=cleaned.encode("utf-8"),
                    capture_output=True,
                    timeout=30.0,
                    check=True,
                )
                return _wav_bytes_to_pcm16(proc.stdout, target_sample_rate=24000)

            return _espeak_tts, "espeak-ng"

        piper_bin = shutil.which("piper")
        if piper_bin:
            def _piper_tts(text: str) -> bytes:
                cleaned = str(text or "").strip()
                if not cleaned:
                    return b""
                proc = subprocess.run(
                    [piper_bin, "--output_raw"],
                    input=cleaned.encode("utf-8"),
                    capture_output=True,
                    timeout=30.0,
                    check=True,
                )
                return resample_pcm16(proc.stdout, 22050, 24000)

            return _piper_tts, "piper"

    if sys.platform == "win32":
        ps_bin = shutil.which("powershell") or shutil.which("pwsh")
        if ps_bin:
            def _windows_sapi_tts(text: str) -> bytes:
                cleaned = str(text or "").strip()
                if not cleaned:
                    return b""
                tmp_path = ""
                try:
                    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                        tmp_path = tf.name
                    env = dict(os.environ)
                    env["PRAISONAI_TTS_OUT"] = tmp_path
                    subprocess.run(
                        [ps_bin, "-NoProfile", "-NonInteractive", "-Command", _WINDOWS_SAPI_TTS_SCRIPT],
                        input=cleaned.encode("utf-8"),
                        env=env,
                        capture_output=True,
                        timeout=30.0,
                        check=True,
                    )
                    with open(tmp_path, "rb") as fh:
                        wav_bytes = fh.read()
                    return _wav_bytes_to_pcm16(wav_bytes, target_sample_rate=24000)
                finally:
                    if tmp_path and os.path.exists(tmp_path):
                        try:
                            os.unlink(tmp_path)
                        except OSError as exc:
                            logger.debug("Failed to unlink temp TTS wav %s: %s", tmp_path, exc)

            return _windows_sapi_tts, "windows_sapi"

    return None, "unavailable"


# ---------------------------------------------------------------------------
# Provider-Agnostic VLM Action Planner
# ---------------------------------------------------------------------------


def _extract_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
    cleaned = str(raw_text or "").strip()
    if not cleaned:
        return None
    if cleaned.startswith("```"):
        cleaned = _CODE_FENCE_RE.sub("", cleaned).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return None
    return None


_EXTRA_VLM_VERB_ALIASES: Dict[str, str] = {
    "open": "launch",
    "open_app": "launch",
    "launch_app": "launch",
    "start_app": "launch",
    "finish": "stop",
    "finished": "stop",
    "done": "stop",
    "complete": "stop",
    "completed": "stop",
    "terminate": "stop",
}


def _safe_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        parsed = float(val)
        return parsed if math.isfinite(parsed) else None
    except (TypeError, ValueError):
        return None


def _safe_int(val: Any, default: int = 0) -> int:
    parsed = _safe_float(val)
    return int(round(parsed)) if parsed is not None else default


def _is_unit_interval_coords(values: Sequence[float]) -> bool:
    """Return True only when all coords are in [0.0, 1.0] and at least one is strictly fractional.

    Integers (0, 1), integer strings ("0", "1"), and NORM1000 strings ("500", "250")
    are never mistaken for [0.0, 1.0] unit-interval fractions.
    """
    return all(0.0 <= v <= 1.0 for v in values) and any(0.0 < v < 1.0 for v in values)


def _make_norm_point(raw_x: Any, raw_y: Any) -> Optional[NormPoint]:
    fx = _safe_float(raw_x)
    fy = _safe_float(raw_y)
    if fx is None or fy is None:
        return None
    if _is_unit_interval_coords((fx, fy)):
        fx *= 1000.0
        fy *= 1000.0
    return NormPoint(x=fx, y=fy).clamped()


def _extract_point_from_value(val: Any) -> Optional[NormPoint]:
    if isinstance(val, (list, tuple)) and len(val) >= 2:
        return _make_norm_point(val[0], val[1])
    if isinstance(val, Mapping) and "x" in val and "y" in val:
        return _make_norm_point(val["x"], val["y"])
    return None


def _extract_bbox_center_point(val: Any) -> Optional[NormPoint]:
    if not isinstance(val, (list, tuple)) or len(val) < 4:
        return None
    x1 = _safe_float(val[0])
    y1 = _safe_float(val[1])
    x2 = _safe_float(val[2])
    y2 = _safe_float(val[3])
    if x1 is None or y1 is None or x2 is None or y2 is None:
        return None
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    if _is_unit_interval_coords((x1, y1, x2, y2)):
        cx *= 1000.0
        cy *= 1000.0
    return NormPoint(x=cx, y=cy).clamped()


def _parse_vlm_response_to_action(
    raw_text: str,
    frame: Optional[FrameEnvelope] = None,
) -> Optional[ComputerAction]:
    """Convert strict JSON VLM planner response (or fallback DSL line) into ``ComputerAction``."""
    from ..realtime.streaming_vlm import VERB_ALIASES, parse_action_line

    frame_disp = (
        (frame.display_id or (frame.geometry.display_id if frame.geometry is not None else None))
        if frame is not None
        else None
    )

    data = _extract_json_object(raw_text)
    if data is None:
        fallback_act = parse_action_line(raw_text)
        if fallback_act is not None and frame is not None:
            if fallback_act.generation_id is None:
                fallback_act.generation_id = frame.generation_id
            if frame_disp and not getattr(fallback_act, "display_id", None):
                fallback_act.display_id = frame_disp
        return fallback_act

    # Unwrap tool-call style {"name": "...", "arguments": {...}} envelopes.
    if "arguments" in data:
        args_val = data.get("arguments")
        if isinstance(args_val, str):
            try:
                args_val = json.loads(args_val)
            except json.JSONDecodeError:
                args_val = None
        if isinstance(args_val, Mapping):
            merged: Dict[str, Any] = dict(args_val)
            for carry_key in ("done", "display_id", "label", "thought", "final_answer"):
                if carry_key not in merged and carry_key in data:
                    merged[carry_key] = data[carry_key]
            if not any(merged.get(k) for k in ("verb", "action", "type", "name")):
                if data.get("name"):
                    merged["name"] = data["name"]
            data = merged

    done = bool(data.get("done", False))
    raw_verb = str(
        data.get("verb")
        or data.get("action")
        or data.get("type")
        or data.get("name")
        or ("stop" if done else "")
    ).strip().lower()
    if done and not raw_verb:
        raw_verb = "stop"
    if not raw_verb:
        return None
    verb = _EXTRA_VLM_VERB_ALIASES.get(
        raw_verb, VERB_ALIASES.get(raw_verb, raw_verb)
    )

    # Resilient coordinate extraction (flat x/y, from_x/from_y, point, coordinate(s), start, bbox).
    point = _make_norm_point(data.get("x"), data.get("y"))
    if point is None:
        point = _make_norm_point(data.get("from_x"), data.get("from_y"))
    if point is None:
        for key_name in ("point", "coordinate", "coordinates", "start", "start_coordinate"):
            if key_name in data:
                point = _extract_point_from_value(data.get(key_name))
                if point is not None:
                    break
    if point is None:
        for bbox_key in ("bbox_2d", "bbox"):
            if bbox_key in data:
                point = _extract_bbox_center_point(data.get(bbox_key))
                if point is not None:
                    break

    end_point = _make_norm_point(data.get("end_x"), data.get("end_y"))
    if end_point is None:
        end_point = _make_norm_point(data.get("to_x"), data.get("to_y"))
    if end_point is None:
        for end_key in ("end", "to", "end_coordinate", "end_point"):
            if end_key in data:
                end_point = _extract_point_from_value(data.get(end_key))
                if end_point is not None:
                    break

    raw_keys = data.get("keys")
    if isinstance(raw_keys, (list, tuple)):
        keys = tuple(str(k).strip() for k in raw_keys if str(k).strip())
    elif isinstance(raw_keys, str) and raw_keys.strip():
        keys = tuple(k.strip() for k in raw_keys.split("+") if k.strip())
    else:
        keys = ()

    text = str(data.get("text") or "")
    key = str(data.get("key") or "").strip()
    if verb == "press" and not key:
        if len(keys) == 1:
            key = keys[0]
            keys = ()
        elif not keys and text.strip():
            key = text.strip()

    final_answer = str(data.get("final_answer") or "")
    if verb == "stop" and not text and final_answer:
        text = final_answer

    app_name = str(data.get("app_name") or "").strip()
    if verb == "launch":
        app_name = str(
            data.get("app_name") or data.get("target") or data.get("text") or ""
        ).strip()
        if app_name:
            text = app_name

    delta_x = _safe_int(data.get("delta_x"), 0)
    delta_y = _safe_int(data.get("delta_y"), 0)
    if verb == "scroll" and delta_x == 0 and delta_y == 0:
        direction = str(data.get("direction") or "").strip().lower()
        amount = abs(_safe_int(data.get("amount"), 300)) or 300
        if direction == "down":
            delta_y = -amount
        elif direction == "up":
            delta_y = amount
        elif direction == "left":
            delta_x = -amount
        elif direction == "right":
            delta_x = amount
    duration_ms = max(0, _safe_int(data.get("duration_ms"), 0))

    metadata: Dict[str, Any] = {
        "tier": "T3",
        "label": str(data.get("label") or ""),
        "thought": str(data.get("thought") or ""),
        "done": done or verb == "stop",
        "final_answer": final_answer,
    }
    if data.get("target_ref"):
        target_ref: Optional[str] = str(data["target_ref"])
    else:
        target_ref = None

    raw_disp = data.get("display_id")
    resolved_disp = (
        str(raw_disp).strip()
        if raw_disp is not None and str(raw_disp).strip()
        else None
    ) or frame_disp or None
    return ComputerAction(
        verb=verb,
        point=point,
        end_point=end_point,
        text=text,
        key=key,
        keys=keys,
        delta_x=delta_x,
        delta_y=delta_y,
        target_ref=target_ref,
        app_name=app_name,
        generation_id=frame.generation_id if frame is not None else None,
        display_id=resolved_disp,
        duration_ms=duration_ms,
        metadata=metadata,
    )


def _encode_frame_for_vlm(frame: Optional[FrameEnvelope]) -> Tuple[Optional[str], str]:
    """Encode ``FrameEnvelope`` into ``(base64_str, mime_type)``."""
    if frame is None or not frame.image_bytes:
        return None, "image/jpeg"
    from ..perception.image_codec import ensure_png_or_jpeg

    encoded_bytes, mime = ensure_png_or_jpeg(frame)
    return base64.b64encode(encoded_bytes).decode("ascii"), mime or "image/jpeg"


def _human_os_name() -> str:
    if sys.platform == "darwin":
        return "macOS"
    if sys.platform == "win32":
        return "Windows"
    return "Linux"


def _build_vlm_user_prompt(
    instruction: str,
    a11y_tree: Optional[A11yTree] = None,
    *,
    mode: Optional[str] = None,
    previous_steps: Optional[Sequence[Any]] = None,
    frame: Optional[FrameEnvelope] = None,
) -> str:
    parts: List[str] = []
    env_bits: List[str] = [f"OS: {_human_os_name()}"]
    if frame is not None:
        disp_id = frame.display_id or (
            frame.geometry.display_id if frame.geometry is not None else ""
        )
        geom = frame.geometry
        disp_desc_parts: List[str] = []
        if disp_id:
            disp_desc_parts.append(f"id={disp_id}")
        if geom is not None:
            disp_desc_parts.append(
                f"{int(round(geom.width_pt))}x{int(round(geom.height_pt))}pt"
            )
            disp_desc_parts.append(f"scale={geom.scale_factor:g}x")
        elif frame.width and frame.height:
            disp_desc_parts.append(f"{frame.width}x{frame.height}px")
        if disp_desc_parts:
            env_bits.append("Display: " + " ".join(disp_desc_parts))
    if mode:
        env_bits.append(f"Execution mode: {mode}")
    parts.append(" | ".join(env_bits))
    if a11y_tree is not None:
        from ..realtime.ollama_vision import _format_a11y_summary

        summary = _format_a11y_summary(a11y_tree)
        if summary:
            parts.append(summary)
    if previous_steps:
        step_lines = [f"- {step}" for step in previous_steps[-8:]]
        parts.append("Previous steps:\n" + "\n".join(step_lines))
    parts.append(f"Goal: {instruction}")
    return "\n\n".join(parts)


def build_vlm_action_planner(
    model: str,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    local_only: bool = False,
) -> Callable[..., Optional[ComputerAction]]:
    """Build a provider-agnostic multimodal VLM action planner callable.

    Strictly enforces ``local_only=True`` by raising ``PermissionError("local_only_blocked")``
    on any non-loopback endpoint or cloud model.
    """
    target_model = str(model or "").strip()
    if not target_model:
        raise ValueError("model must be a non-empty model identifier")

    is_ollama = _is_ollama_or_local_model(target_model)
    has_loopback_base = _is_loopback_url(base_url)

    if local_only:
        if base_url and not has_loopback_base:
            raise PermissionError(
                f"local_only_blocked: non-loopback endpoint {base_url!r} is forbidden in Local-Only mode"
            )
        if not is_ollama and not has_loopback_base:
            raise PermissionError(
                f"local_only_blocked: cloud model {target_model!r} is forbidden in Local-Only mode"
            )

    # 1. Local Ollama / Ollama-compatible vision model
    if is_ollama and not _is_anthropic_model(target_model) and not _is_gemini_model(target_model):
        from ..realtime.ollama_vision import (
            OllamaVisionClient,
            OllamaVisionConfig,
            resolve_ollama_base_url,
        )

        effective_ollama_url = resolve_ollama_base_url(base_url)
        if local_only and not _is_loopback_url(effective_ollama_url):
            raise PermissionError(
                f"local_only_blocked: non-loopback Ollama endpoint {effective_ollama_url!r} "
                "is forbidden in Local-Only mode"
            )

        ollama_client = OllamaVisionClient(
            OllamaVisionConfig(
                model=target_model,
                base_url=effective_ollama_url,
            )
        )

        def _ollama_planner(
            instruction: str,
            frame: Optional[FrameEnvelope] = None,
            a11y_tree: Optional[A11yTree] = None,
            *,
            mode: Optional[str] = None,
            previous_steps: Optional[Sequence[Any]] = None,
            **_extra: Any,
        ) -> Optional[ComputerAction]:
            prompt = instruction
            if previous_steps:
                recent = "; ".join(str(s) for s in previous_steps[-4:])
                prompt = f"{instruction} (previous steps: {recent})"
            return ollama_client.plan_action(prompt, frame, a11y_tree)

        return _ollama_planner

    # 2. Anthropic Claude multimodal REST planner (via safe_fetch)
    if _is_anthropic_model(target_model):
        model_id = (
            target_model[len("anthropic/") :]
            if target_model.lower().startswith("anthropic/")
            else target_model
        )
        endpoint = (base_url.rstrip("/") + "/v1/messages") if base_url else "https://api.anthropic.com/v1/messages"
        if local_only and not _is_loopback_url(endpoint):
            raise PermissionError(
                f"local_only_blocked: non-loopback Anthropic endpoint {endpoint!r} "
                "is forbidden in Local-Only mode"
            )
        resolved_key = (api_key or os.environ.get("ANTHROPIC_API_KEY") or "").strip()

        def _anthropic_planner(
            instruction: str,
            frame: Optional[FrameEnvelope] = None,
            a11y_tree: Optional[A11yTree] = None,
            *,
            mode: Optional[str] = None,
            previous_steps: Optional[Sequence[Any]] = None,
            **_extra: Any,
        ) -> Optional[ComputerAction]:
            from praisonaiagents.tools.url_safety import safe_fetch

            b64_img, mime = _encode_frame_for_vlm(frame)
            user_prompt = _build_vlm_user_prompt(
                instruction, a11y_tree, mode=mode, previous_steps=previous_steps, frame=frame
            )
            content_blocks: List[Dict[str, Any]] = []
            if b64_img:
                content_blocks.append(
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": mime,
                            "data": b64_img,
                        },
                    }
                )
            content_blocks.append({"type": "text", "text": user_prompt})
            payload = {
                "model": model_id,
                "max_tokens": 512,
                "system": DEFAULT_VLM_SYSTEM_PROMPT,
                "messages": [{"role": "user", "content": content_blocks}],
            }
            headers = {
                "x-api-key": resolved_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            }
            resp = safe_fetch(
                endpoint,
                method="POST",
                headers=headers,
                json=payload,
                timeout=60.0,
                allow_local=_is_loopback_url(endpoint),
            )
            resp.raise_for_status()
            body = resp.json()
            text_chunks = [
                str(block.get("text", ""))
                for block in body.get("content", [])
                if isinstance(block, Mapping) and block.get("type") == "text"
            ]
            return _parse_vlm_response_to_action("\n".join(text_chunks), frame=frame)

        return _anthropic_planner

    # 3. Gemini native multimodal REST planner (via safe_fetch)
    if _is_gemini_model(target_model):
        model_id = target_model
        for prefix in ("gemini/", "google/"):
            if model_id.lower().startswith(prefix):
                model_id = model_id[len(prefix) :]
                break
        base_ep = (
            base_url.rstrip("/")
            if base_url
            else "https://generativelanguage.googleapis.com/v1beta"
        )
        endpoint = f"{base_ep}/models/{model_id}:generateContent"
        if local_only and not _is_loopback_url(endpoint):
            raise PermissionError(
                f"local_only_blocked: non-loopback Gemini endpoint {endpoint!r} "
                "is forbidden in Local-Only mode"
            )
        resolved_key = (
            api_key
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
            or ""
        ).strip()

        def _gemini_planner(
            instruction: str,
            frame: Optional[FrameEnvelope] = None,
            a11y_tree: Optional[A11yTree] = None,
            *,
            mode: Optional[str] = None,
            previous_steps: Optional[Sequence[Any]] = None,
            **_extra: Any,
        ) -> Optional[ComputerAction]:
            from praisonaiagents.tools.url_safety import safe_fetch

            b64_img, mime = _encode_frame_for_vlm(frame)
            user_prompt = _build_vlm_user_prompt(
                instruction, a11y_tree, mode=mode, previous_steps=previous_steps, frame=frame
            )
            parts: List[Dict[str, Any]] = [{"text": user_prompt}]
            if b64_img:
                parts.append({"inline_data": {"mime_type": mime, "data": b64_img}})
            payload = {
                "system_instruction": {"parts": [{"text": DEFAULT_VLM_SYSTEM_PROMPT}]},
                "contents": [{"role": "user", "parts": parts}],
                "generationConfig": {
                    "temperature": 0.0,
                    "responseMimeType": "application/json",
                },
            }
            headers = {
                "x-goog-api-key": resolved_key,
                "content-type": "application/json",
            }
            resp = safe_fetch(
                endpoint,
                method="POST",
                headers=headers,
                json=payload,
                timeout=60.0,
                allow_local=_is_loopback_url(endpoint),
            )
            resp.raise_for_status()
            body = resp.json()
            candidates = body.get("candidates") or []
            raw_parts = (
                candidates[0].get("content", {}).get("parts", [])
                if candidates and isinstance(candidates[0], Mapping)
                else []
            )
            text_chunks = [
                str(p.get("text", ""))
                for p in raw_parts
                if isinstance(p, Mapping) and "text" in p
            ]
            return _parse_vlm_response_to_action("\n".join(text_chunks), frame=frame)

        return _gemini_planner

    # 4. OpenAI / OpenAI-compatible (gpt-*, o1*, o3*, o4*, openai/*, openrouter/*, custom base_url)
    model_id = target_model
    resolved_base_url = base_url
    if _is_openrouter_model(target_model):
        model_id = target_model[len("openrouter/") :]
        resolved_base_url = resolved_base_url or "https://openrouter.ai/api/v1"
        resolved_key = (
            api_key
            or os.environ.get("OPENROUTER_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or ""
        ).strip()
    else:
        if model_id.lower().startswith("openai/"):
            model_id = model_id[len("openai/") :]
        resolved_key = (api_key or os.environ.get("OPENAI_API_KEY") or "").strip()

    effective_openai_endpoint = (
        resolved_base_url
        or os.environ.get("OPENAI_BASE_URL")
        or "https://api.openai.com/v1"
    )
    if local_only and not _is_loopback_url(effective_openai_endpoint):
        raise PermissionError(
            f"local_only_blocked: non-loopback OpenAI endpoint {effective_openai_endpoint!r} "
            "is forbidden in Local-Only mode"
        )

    client_kwargs: Dict[str, Any] = {}
    if resolved_key:
        client_kwargs["api_key"] = resolved_key
    elif has_loopback_base:
        # Local OpenAI-compatible servers (vLLM / LM Studio / llama.cpp) accept a dummy key.
        client_kwargs["api_key"] = "local"
    if resolved_base_url:
        client_kwargs["base_url"] = resolved_base_url

    def _call_openai_compat(
        client: Any,
        req_model: str,
        messages: List[Dict[str, Any]],
    ) -> Any:
        use_completion_tokens = _uses_max_completion_tokens(req_model)
        create_kwargs: Dict[str, Any] = {
            "model": req_model,
            "messages": messages,
            "response_format": {"type": "json_object"},
        }
        if use_completion_tokens:
            create_kwargs["max_completion_tokens"] = 2048
            default_effort = _default_reasoning_effort(req_model)
            if default_effort:
                create_kwargs["reasoning_effort"] = default_effort
        else:
            create_kwargs["temperature"] = 0.0
            create_kwargs["max_tokens"] = 512

        for attempt in range(3):
            try:
                return client.chat.completions.create(**create_kwargs)
            except Exception as exc:
                if not _is_bad_request_error(exc) or attempt >= 2:
                    raise
                err_lower = str(exc).lower()
                reasoning_rejected = "reasoning_effort" in create_kwargs and (
                    "reasoning_effort" in err_lower or "reasoning effort" in err_lower
                )
                format_rejected = "response_format" in create_kwargs and (
                    "response_format" in err_lower or "json_object" in err_lower
                )
                dropped: List[str] = []
                if reasoning_rejected:
                    create_kwargs.pop("reasoning_effort", None)
                    dropped.append("reasoning_effort")
                if format_rejected:
                    create_kwargs.pop("response_format", None)
                    dropped.append("response_format")
                if not dropped:
                    if "response_format" in create_kwargs:
                        create_kwargs.pop("response_format", None)
                        dropped.append("response_format")
                        if "temperature" in create_kwargs:
                            create_kwargs.pop("temperature", None)
                            dropped.append("temperature")
                    elif "reasoning_effort" in create_kwargs:
                        create_kwargs.pop("reasoning_effort", None)
                        dropped.append("reasoning_effort")
                    elif "temperature" in create_kwargs:
                        create_kwargs.pop("temperature", None)
                        dropped.append("temperature")
                    else:
                        raise
                logger.debug(
                    "Retrying OpenAI VLM planner after HTTP 400 without %s: %s",
                    ", ".join(dropped),
                    exc,
                )
        raise RuntimeError("OpenAI VLM planner retry loop exhausted unexpectedly")

    def _openai_vlm_planner(
        instruction: str,
        frame: Optional[FrameEnvelope] = None,
        a11y_tree: Optional[A11yTree] = None,
        *,
        mode: Optional[str] = None,
        previous_steps: Optional[Sequence[Any]] = None,
        **_extra: Any,
    ) -> Optional[ComputerAction]:
        from openai import OpenAI

        client = OpenAI(**client_kwargs)
        b64_img, mime = _encode_frame_for_vlm(frame)
        user_prompt = _build_vlm_user_prompt(
            instruction, a11y_tree, mode=mode, previous_steps=previous_steps, frame=frame
        )
        user_content: Union[str, List[Dict[str, Any]]]
        if b64_img:
            user_content = [
                {"type": "text", "text": user_prompt},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{mime};base64,{b64_img}",
                        "detail": "high",
                    },
                },
            ]
        else:
            user_content = user_prompt

        messages = [
            {"role": "system", "content": DEFAULT_VLM_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        resp = _call_openai_compat(client, model_id, messages)
        choice = resp.choices[0] if getattr(resp, "choices", None) else None
        raw_content = getattr(getattr(choice, "message", None), "content", "") if choice else ""
        return _parse_vlm_response_to_action(str(raw_content or ""), frame=frame)

    return _openai_vlm_planner


__all__ = [
    "DEFAULT_VLM_SYSTEM_PROMPT",
    "pcm16_to_wav_bytes",
    "build_default_stt_fn",
    "build_default_tts_fn",
    "build_vlm_action_planner",
]
