"""4-tier latency engine, local hardware profiles, decider, motor, and hybrid router."""

from __future__ import annotations

from .decider import DeciderResult, MalformedDecision, System1Decider
from .latency import ExecutionMode, InstantCommandGrammar, LatencyEngine
from .local_profiles import (
    GPUInferenceSemaphore,
    HardwareTier,
    LocalHardwareProfile,
    apply_local_quirk_guards,
    detect_hardware_profile,
    detect_ram_gb,
)
from .motor import (
    DeixisMotorAdapter,
    DexterWSAdapter,
    MotorAdapter,
    MotorPrediction,
    UITarsMotorAdapter,
    parse_uitars_action,
    rasterize_synthetic_cursor,
    smart_resize,
)
from .router import (
    BatchExecutionResult,
    BatchStep,
    HybridExecutionRouter,
    RouteDecision,
    RouteTarget,
)
from .stream_guard import IdempotencyLock, StreamDivergedError, StreamGuard

__all__ = [
    "HardwareTier",
    "LocalHardwareProfile",
    "GPUInferenceSemaphore",
    "detect_ram_gb",
    "detect_hardware_profile",
    "apply_local_quirk_guards",
    "MalformedDecision",
    "DeciderResult",
    "System1Decider",
    "MotorPrediction",
    "MotorAdapter",
    "DeixisMotorAdapter",
    "DexterWSAdapter",
    "UITarsMotorAdapter",
    "smart_resize",
    "parse_uitars_action",
    "rasterize_synthetic_cursor",
    "StreamDivergedError",
    "StreamGuard",
    "IdempotencyLock",
    "ExecutionMode",
    "InstantCommandGrammar",
    "LatencyEngine",
    "RouteTarget",
    "RouteDecision",
    "BatchStep",
    "BatchExecutionResult",
    "HybridExecutionRouter",
]
