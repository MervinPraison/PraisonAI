"""4-tier latency engine, local hardware profiles, decider, motor, and hybrid router.

Public names are loaded lazily (PEP 562) so importing one submodule, such as
``local_profiles`` for the zero-egress ``computer doctor``, does not import
the whole engine stack.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any, Dict

if TYPE_CHECKING:  # pragma: no cover - static typing only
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

_EXPORTS: Dict[str, str] = {
    "HardwareTier": ".local_profiles",
    "LocalHardwareProfile": ".local_profiles",
    "GPUInferenceSemaphore": ".local_profiles",
    "detect_ram_gb": ".local_profiles",
    "detect_hardware_profile": ".local_profiles",
    "apply_local_quirk_guards": ".local_profiles",
    "MalformedDecision": ".decider",
    "DeciderResult": ".decider",
    "System1Decider": ".decider",
    "MotorPrediction": ".motor",
    "MotorAdapter": ".motor",
    "DeixisMotorAdapter": ".motor",
    "DexterWSAdapter": ".motor",
    "UITarsMotorAdapter": ".motor",
    "smart_resize": ".motor",
    "parse_uitars_action": ".motor",
    "rasterize_synthetic_cursor": ".motor",
    "StreamDivergedError": ".stream_guard",
    "StreamGuard": ".stream_guard",
    "IdempotencyLock": ".stream_guard",
    "ExecutionMode": ".latency",
    "InstantCommandGrammar": ".latency",
    "LatencyEngine": ".latency",
    "RouteTarget": ".router",
    "RouteDecision": ".router",
    "BatchStep": ".router",
    "BatchExecutionResult": ".router",
    "HybridExecutionRouter": ".router",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module_name, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list:
    return sorted(set(globals()) | set(__all__))
