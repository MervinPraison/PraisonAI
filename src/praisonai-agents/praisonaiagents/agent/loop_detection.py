"""
Tool Loop Detection for PraisonAI Agents.

Detects when an agent is stuck calling the same tool repeatedly with
identical arguments and no progress.

Inspired by OpenClaw's tool-loop-detection.ts (624 lines, 4 detectors).
Adapted to Python with PraisonAI's protocol-driven, zero-dep philosophy.

Zero Performance Impact:
- Disabled by default (enabled=False)
- Uses stdlib only: hashlib, json
- History is per turn or autonomous run; outside a turn it is per agent
  and clear_history() resets it (no global mutable state)

Usage:
    from praisonaiagents.agent.loop_detection import (
        LoopDetectionConfig, detect_tool_loop, record_tool_call, record_tool_outcome
    )
"""

from __future__ import annotations

import hashlib
import json
from praisonaiagents._logging import get_logger
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, TypedDict

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class LoopDetectionConfig:
    """
    Configuration for tool loop detection.

    Attributes:
        enabled: Whether loop detection is active. Default False (opt-in).
        history_size: Sliding window size for tool call history.
        warn_threshold: Number of identical (tool, args) calls before warning.
        critical_threshold: Number before critical/circuit-break. Must > warn.
        detectors: Which detectors are active.
    """
    enabled: bool = False
    history_size: int = 30
    warn_threshold: int = 10
    critical_threshold: int = 20
    detectors: Dict[str, bool] = field(default_factory=lambda: {
        "generic_repeat": True,
        "poll_no_progress": True,
        "ping_pong": True,
    })

    def __post_init__(self) -> None:
        # Auto-correct: critical must always be > warn
        if self.critical_threshold <= self.warn_threshold:
            self.critical_threshold = self.warn_threshold + 1

# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------

class LoopDetectionResult(TypedDict, total=False):
    stuck: bool
    level: Optional[Literal["warning", "critical"]]
    detector: Optional[str]
    message: Optional[str]
    count: int

_NOT_STUCK: LoopDetectionResult = {"stuck": False}

# ---------------------------------------------------------------------------
# History record
# ---------------------------------------------------------------------------

class ToolCallRecord(TypedDict, total=False):
    tool_name: str
    args_hash: str
    result_hash: Optional[str]
    timestamp: float

# ---------------------------------------------------------------------------
# Hashing helpers
# ---------------------------------------------------------------------------

def _safe_str(obj: Any) -> str:
    try:
        return str(obj)
    except Exception:
        return "<unserializable>"


def _stable_json_fallback(value: Any) -> str:
    """Recursive fallback for values ``json.dumps`` cannot sort/encode directly."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return json.dumps(value)
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(_stable_json_fallback(v) for v in value) + "]"
    if isinstance(value, dict):
        try:
            keys = sorted(value.keys())
        except TypeError:
            keys = sorted(value.keys(), key=lambda k: (type(k).__qualname__, _safe_str(k)))
        parts = []
        for k in keys:
            try:
                key_json = json.dumps(k)
            except TypeError:
                key_json = json.dumps(_safe_str(k))
            parts.append(key_json + ":" + _stable_json_fallback(value[k]))
        return "{" + ",".join(parts) + "}"
    return json.dumps(_safe_str(value))


def _has_only_string_keys(value: Any) -> bool:
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str) or not _has_only_string_keys(item):
                return False
    elif isinstance(value, (list, tuple)):
        for item in value:
            if not _has_only_string_keys(item):
                return False
    return True


def _stable_json(value: Any) -> str:
    """Deterministic JSON serialization (sorted keys, str fallback)."""
    # The JSON encoder coerces numeric keys to strings, losing their identity.
    if not _has_only_string_keys(value):
        return _stable_json_fallback(value)
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), default=_safe_str)
    except TypeError:
        return _stable_json_fallback(value)

def _sha256_hex(text: str, prefix_len: int = 16) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:prefix_len]

def hash_tool_call(tool_name: str, args: Any) -> str:
    """
    Compute a stable hash for a (tool_name, args) pair.

    Args:
        tool_name: Name of the tool being called
        args: Arguments dict or any serializable value

    Returns:
        16-character hex string
    """
    stable = _stable_json({"t": tool_name, "a": args})
    return _sha256_hex(stable)

def _hash_result(result: Any) -> Optional[str]:
    """Hash a tool result for no-progress detection."""
    if result is None:
        return None
    try:
        stable = _stable_json(result)
        return _sha256_hex(stable)
    except Exception:
        return None

# ---------------------------------------------------------------------------
# Record tool call / outcome
# ---------------------------------------------------------------------------

def record_tool_call(
    history: List[ToolCallRecord],
    tool_name: str,
    args: Any,
    config: Optional[LoopDetectionConfig] = None,
) -> None:
    """
    Append a tool call to the history (before execution).

    Args:
        history: Mutable list of ToolCallRecord
        tool_name: Tool being called
        args: Tool arguments
        config: Loop detection config (for history_size)
    """
    max_size = config.history_size if config else 30
    history.append(ToolCallRecord(
        tool_name=tool_name,
        args_hash=hash_tool_call(tool_name, args),
        result_hash=None,
        timestamp=time.time(),
    ))
    # Trim to sliding window
    if len(history) > max_size:
        del history[: len(history) - max_size]

def reset_matching_history(
    history: List[ToolCallRecord],
    tool_name: str,
    args: Any,
) -> int:
    """Drop every record for this exact ``(tool_name, args)`` pair in-place.

    Used when a critical loop is *explicitly approved* to continue: simply
    popping the just-recorded call would leave the streak one below the
    threshold, so the very next identical call would re-trigger the gate. By
    removing the whole matching streak, an approved legitimate repeat gets a
    fresh window (another full ``critical_threshold`` run) before it is flagged
    again. Records for *other* tools/args are preserved, so concurrent activity
    on the same agent is unaffected.

    Returns the number of records removed.
    """
    args_hash = hash_tool_call(tool_name, args)
    before = len(history)
    history[:] = [
        rec for rec in history
        if not (rec.get("tool_name") == tool_name and rec.get("args_hash") == args_hash)
    ]
    return before - len(history)


def record_tool_outcome(
    history: List[ToolCallRecord],
    tool_name: str,
    args: Any,
    result: Any,
    config: Optional[LoopDetectionConfig] = None,
) -> None:
    """
    Update the most recent matching record with result hash (after execution).

    Args:
        history: Mutable list of ToolCallRecord
        tool_name: Tool that was called
        args: Arguments that were passed
        result: The return value of the tool
        config: Loop detection config
    """
    args_hash = hash_tool_call(tool_name, args)
    result_hash = _hash_result(result)
    if result_hash is None:
        return

    # Find the latest matching record without a result_hash
    for i in range(len(history) - 1, -1, -1):
        rec = history[i]
        if rec["tool_name"] == tool_name and rec["args_hash"] == args_hash and rec.get("result_hash") is None:
            history[i] = ToolCallRecord(
                tool_name=rec["tool_name"],
                args_hash=rec["args_hash"],
                result_hash=result_hash,
                timestamp=rec["timestamp"],
            )
            return

# ---------------------------------------------------------------------------
# Detectors
# ---------------------------------------------------------------------------

def _known_poll_tool(tool_name: str) -> bool:
    """Heuristic: tools whose names suggest polling/waiting."""
    _poll_keywords = ("status", "poll", "check", "wait", "ping", "health", "command_status")
    name_lower = tool_name.lower()
    return any(kw in name_lower for kw in _poll_keywords)

def _count_generic_repeat(
    history: List[ToolCallRecord],
    args_hash: str,
    tool_name: str,
) -> int:
    """Count how many times this exact (tool, args) appears in history."""
    return sum(
        1 for rec in history
        if rec["tool_name"] == tool_name and rec["args_hash"] == args_hash
    )

def _no_progress_streak(
    history: List[ToolCallRecord],
    args_hash: str,
    tool_name: str,
) -> int:
    """
    Count consecutive tail records with identical (args_hash, result_hash).
    Returns 0 if any record has no result_hash or a different result_hash.
    """
    streak = 0
    first_result_hash: Optional[str] = None

    for rec in reversed(history):
        if rec["tool_name"] != tool_name or rec["args_hash"] != args_hash:
            continue
        rh = rec.get("result_hash")
        if rh is None:
            continue
        if first_result_hash is None:
            first_result_hash = rh
            streak = 1
        elif rh == first_result_hash:
            streak += 1
        else:
            break  # result changed — no longer a streak

    return streak

def _ping_pong_streak(
    history: List[ToolCallRecord],
    current_hash: str,
) -> int:
    """
    Detect alternating pattern: A, B, A, B, ...
    Returns count of consecutive alternating tail entries, 0 if not ping-pong.
    """
    # The current call is the last record (see detect_tool_loop's call_recorded).
    if len(history) < 2 or history[-1]["args_hash"] != current_hash:
        return 0

    other_hash = history[-2]["args_hash"]
    if other_hash == current_hash:
        return 0

    count = 0
    for i, rec in enumerate(reversed(history)):
        expected = current_hash if i % 2 == 0 else other_hash
        if rec["args_hash"] != expected:
            break
        count += 1
    return count

# ---------------------------------------------------------------------------
# Main detection function
# ---------------------------------------------------------------------------

def detect_tool_loop(
    history: List[ToolCallRecord],
    tool_name: str,
    args: Any,
    config: Optional[LoopDetectionConfig] = None,
    *,
    call_recorded: bool = True,
) -> LoopDetectionResult:
    """
    Detect if agent is stuck in a tool call loop.

    Args:
        history: Mutable sliding window of ToolCallRecord
        tool_name: Tool being called now
        args: Arguments for this call
        config: Loop detection configuration
        call_recorded: Whether this call is already the last entry in history.
            Pass False when detecting before record_tool_call; the verdict is
            then computed on the window recording would leave, evictions
            included, without mutating history.

    Returns:
        LoopDetectionResult with stuck=False (safe) or stuck=True (warning/critical)
    """
    if config is None or not config.enabled:
        return _NOT_STUCK

    args_hash = hash_tool_call(tool_name, args)
    if not call_recorded:
        # Detect on the window as recording would leave it (the plugin
        # detects before recording; the agent paths detect after): the
        # current call appended, oldest entries evicted past history_size.
        # Every detector then sees exactly what the record-then-detect
        # paths see, instead of counting an entry recording would evict
        # from a full window. The caller's history is left untouched.
        history = [
            *history,
            ToolCallRecord(tool_name=tool_name, args_hash=args_hash),
        ]
        if len(history) > config.history_size:
            del history[: len(history) - config.history_size]
    detectors = config.detectors or {}
    warn = config.warn_threshold
    critical = config.critical_threshold

    is_poll_tool = _known_poll_tool(tool_name)
    # A critical verdict from a later detector outranks an earlier warning.
    warning: Optional[LoopDetectionResult] = None
    streak = None
    if tool_name.lower() == "get_command_output":
        # Hooks that only observe calls still need the generic repeat limit.
        streak = _no_progress_streak(history, args_hash, tool_name)
        is_poll_tool = streak > 0

    # --- poll_no_progress detector ---
    if detectors.get("poll_no_progress", True) and is_poll_tool:
        if streak is None:
            streak = _no_progress_streak(history, args_hash, tool_name)
        if streak >= critical:
            msg = (
                f"CRITICAL: '{tool_name}' called {streak} times with identical args "
                f"and identical result. Detected stuck polling loop. Stop and report failure."
            )
            logger.error(f"[loop_detection] {msg}")
            return LoopDetectionResult(
                stuck=True, level="critical",
                detector="poll_no_progress", message=msg, count=streak,
            )
        if streak >= warn:
            msg = (
                f"WARNING: '{tool_name}' has returned identical results {streak} times. "
                f"This looks like a stuck poll. Increase wait time or report failure."
            )
            logger.warning(f"[loop_detection] {msg}")
            warning = LoopDetectionResult(
                stuck=True, level="warning",
                detector="poll_no_progress", message=msg, count=streak,
            )

    # --- ping_pong detector ---
    if detectors.get("ping_pong", True):
        pp_count = _ping_pong_streak(history, args_hash)
        if pp_count >= critical:
            msg = (
                f"CRITICAL: Ping-pong loop detected ({pp_count} alternating calls). "
                f"Agent is oscillating between two tool states. Stop and report failure."
            )
            logger.error(f"[loop_detection] {msg}")
            return LoopDetectionResult(
                stuck=True, level="critical",
                detector="ping_pong", message=msg, count=pp_count,
            )
        if warning is None and pp_count >= warn:
            msg = (
                f"WARNING: Alternating tool pattern detected ({pp_count} calls). "
                f"Stop ping-pong and try a different approach."
            )
            logger.warning(f"[loop_detection] {msg}")
            warning = LoopDetectionResult(
                stuck=True, level="warning",
                detector="ping_pong", message=msg, count=pp_count,
            )

    # --- generic_repeat detector ---
    if detectors.get("generic_repeat", True) and not is_poll_tool:
        count = _count_generic_repeat(history, args_hash, tool_name)
        if count >= critical:
            msg = (
                f"CRITICAL: '{tool_name}' called {count} times with identical args. "
                f"Agent is stuck. Execution blocked."
            )
            logger.error(f"[loop_detection] {msg}")
            return LoopDetectionResult(
                stuck=True, level="critical",
                detector="generic_repeat", message=msg, count=count,
            )
        if warning is None and count >= warn:
            msg = (
                f"WARNING: '{tool_name}' called {count} times with identical args. "
                f"If not making progress, stop and report failure."
            )
            logger.warning(f"[loop_detection] {msg}")
            return LoopDetectionResult(
                stuck=True, level="warning",
                detector="generic_repeat", message=msg, count=count,
            )

    return warning or _NOT_STUCK
