"""Bidirectional multimodal realtime sessions and streaming VLM DSL loop."""

from __future__ import annotations

from .duplex import DuplexConfig, LocalDuplexSession, _token_overlap
from .gemini_live import (
    MALFORMED_CALL_LIMIT,
    RESUMPTION_HANDLE_TTL_S,
    GeminiLiveConfig,
    GeminiLiveSession,
)
from .ollama_vision import (
    DEFAULT_COMPACTION_HIGH_WATER,
    DEFAULT_COMPACTION_LOW_WATER,
    OllamaDeciderClient,
    OllamaMotorClient,
    OllamaVisionClient,
    OllamaVisionConfig,
    OllamaVisionSession,
    compact_ollama_messages,
    ensure_ollama_image_bytes,
    normalize_ollama_model,
    resolve_ollama_base_url,
)
from .openai_realtime import (
    ROLLOVER_INTERVAL_S,
    OpenAIRealtimeConfig,
    OpenAIRealtimeSession,
)
from .streaming_vlm import (
    SUPPORTED_VERBS,
    StreamingVLMLoop,
    parse_action_line,
)

__all__ = [
    "DuplexConfig",
    "LocalDuplexSession",
    "_token_overlap",
    "RESUMPTION_HANDLE_TTL_S",
    "MALFORMED_CALL_LIMIT",
    "GeminiLiveConfig",
    "GeminiLiveSession",
    "DEFAULT_COMPACTION_HIGH_WATER",
    "DEFAULT_COMPACTION_LOW_WATER",
    "OllamaVisionConfig",
    "OllamaVisionClient",
    "OllamaVisionSession",
    "OllamaDeciderClient",
    "OllamaMotorClient",
    "compact_ollama_messages",
    "ensure_ollama_image_bytes",
    "normalize_ollama_model",
    "resolve_ollama_base_url",
    "ROLLOVER_INTERVAL_S",
    "OpenAIRealtimeConfig",
    "OpenAIRealtimeSession",
    "SUPPORTED_VERBS",
    "parse_action_line",
    "StreamingVLMLoop",
]
