"""Audio resampling, acoustic echo gating, utterance cleanup, speculation, and noise-escape VAD."""

from __future__ import annotations

from .echo_gate import MAX_CHUNKS, EchoGate, EchoGateDecision, mean_square_power
from .providers import (
    DEFAULT_VLM_SYSTEM_PROMPT,
    build_default_stt_fn,
    build_default_tts_fn,
    build_vlm_action_planner,
    pcm16_to_wav_bytes,
)
from .resampler import AudioInputConfig, PCM16Resampler, resample_pcm16
from .speculation import SAFE_MID_SENTENCE_VERBS, SpeculationPolicy, levenshtein_similarity
from .utterance import STOP_PHRASES, clean_transcript, heard_speech, is_stop
from .vad import (
    EarlyStats,
    EarlyTranscriber,
    NoiseEscapeVAD,
    SmartTurnEndpointDetector,
    TurnEndpointResult,
    VADEvent,
    pcm16_dbfs,
)

__all__ = [
    "AudioInputConfig",
    "PCM16Resampler",
    "resample_pcm16",
    "MAX_CHUNKS",
    "EchoGate",
    "EchoGateDecision",
    "mean_square_power",
    "pcm16_dbfs",
    "NoiseEscapeVAD",
    "VADEvent",
    "SmartTurnEndpointDetector",
    "TurnEndpointResult",
    "EarlyStats",
    "EarlyTranscriber",
    "STOP_PHRASES",
    "heard_speech",
    "clean_transcript",
    "is_stop",
    "SAFE_MID_SENTENCE_VERBS",
    "levenshtein_similarity",
    "SpeculationPolicy",
    "DEFAULT_VLM_SYSTEM_PROMPT",
    "pcm16_to_wav_bytes",
    "build_default_stt_fn",
    "build_default_tts_fn",
    "build_vlm_action_planner",
]
