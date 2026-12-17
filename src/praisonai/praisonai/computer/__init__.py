"""Real-time desktop visual guidance and computer-use engine."""

from __future__ import annotations

import importlib
from typing import Any, Dict, List, Tuple

_LAZY_EXPORTS: Dict[str, Tuple[str, str]] = {
    "__version__": ("..version", "__version__"),
    "Computer": (".computer", "Computer"),
    "ComputerTools": (".tools", "ComputerTools"),
    "ComputerRunJournal": (".journal", "ComputerRunJournal"),
    "LatencyEngine": (".engine.latency", "LatencyEngine"),
    "HybridExecutionRouter": (".engine.router", "HybridExecutionRouter"),
    "PostActionVerifier": (".engine.verify", "PostActionVerifier"),
    "SafetyFirewall": (".safety", "SafetyFirewall"),
    "PreemptionController": (".preemption", "PreemptionController"),
    "FrameGate": (".frame_gate", "FrameGate"),
    "DisplayFrameFence": (".geometry", "DisplayFrameFence"),
    "AXDiffEngine": (".perception.ax_diff", "AXDiffEngine"),
    "ScreenshotTriggerPolicy": (".perception.ax_diff", "ScreenshotTriggerPolicy"),
    "EchoGate": (".audio.echo_gate", "EchoGate"),
    "NoiseEscapeVAD": (".audio.vad", "NoiseEscapeVAD"),
    "SpeculationPolicy": (".audio.speculation", "SpeculationPolicy"),
    "is_stop": (".audio.utterance", "is_stop"),
    "clean_transcript": (".audio.utterance", "clean_transcript"),
    "heard_speech": (".audio.utterance", "heard_speech"),
    "GeminiLiveSession": (".realtime.gemini_live", "GeminiLiveSession"),
    "OpenAIRealtimeSession": (".realtime.openai_realtime", "OpenAIRealtimeSession"),
    "LocalDuplexSession": (".realtime.duplex", "LocalDuplexSession"),
    "OllamaVisionConfig": (".realtime.ollama_vision", "OllamaVisionConfig"),
    "OllamaVisionClient": (".realtime.ollama_vision", "OllamaVisionClient"),
    "OllamaVisionSession": (".realtime.ollama_vision", "OllamaVisionSession"),
    "OllamaDeciderClient": (".realtime.ollama_vision", "OllamaDeciderClient"),
    "OllamaMotorClient": (".realtime.ollama_vision", "OllamaMotorClient"),
    "StreamingVLMLoop": (".realtime.streaming_vlm", "StreamingVLMLoop"),
    "MockComputerDriver": (".drivers", "MockComputerDriver"),
    "DesktopBridgeDriver": (".drivers", "DesktopBridgeDriver"),
}

__all__ = list(_LAZY_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = importlib.import_module(module_name, package=__name__)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> List[str]:
    return sorted(set(globals().keys()) | set(_LAZY_EXPORTS.keys()))
