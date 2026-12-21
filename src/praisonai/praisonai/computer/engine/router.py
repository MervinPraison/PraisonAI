"""Hybrid Execution Router: Native Tool -> MCP -> Coding Agent -> Browser CDP -> Desktop GUI."""

from __future__ import annotations

import importlib.util
import logging
import re
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

from praisonaiagents.computer.protocols import A11yTree, ActionResult, ComputerAction

from .coding_bridge import (
    CodingAgentBridge,
    detect_coding_agent_cue,
    is_coding_agent_available,
    is_coding_intent,
)
from .latency import LatencyEngine

logger = logging.getLogger(__name__)

_BROWSER_INTENT_RE = re.compile(
    r"(?:https?://|\b(?:open\s+url|browse|navigate\s+to|webpage|web\s+page|browser|tab|dom|selector)\b)",
    re.IGNORECASE,
)


class StaleRefEpochError(RuntimeError):
    """Raised when an agent attempts to act on an A11y ref from a stale app epoch."""


class AppLaneScheduler:
    """Per-app concurrency lock + foreground global lock + A11y ref epoch tracker.

    Prevents concurrent agents from stomping on foreground focus or mutating
    the same application simultaneously, and rejects stale A11y refs after
    another agent mutates an application.
    """

    def __init__(self) -> None:
        self._meta_lock = threading.Lock()
        self._foreground_lock = threading.RLock()
        self._app_locks: Dict[str, threading.RLock] = {}
        self._epochs: Dict[str, int] = {}

    @staticmethod
    def _norm_app(app_name: str) -> str:
        return (app_name or "default").strip().lower() or "default"

    def _get_app_lock(self, key: str) -> threading.RLock:
        with self._meta_lock:
            lock = self._app_locks.get(key)
            if lock is None:
                lock = threading.RLock()
                self._app_locks[key] = lock
            return lock

    def current_epoch(self, app_name: str) -> int:
        key = self._norm_app(app_name)
        with self._meta_lock:
            return self._epochs.get(key, 0)

    def bump_epoch(self, app_name: str) -> int:
        key = self._norm_app(app_name)
        with self._meta_lock:
            nxt = self._epochs.get(key, 0) + 1
            self._epochs[key] = nxt
            return nxt

    def validate_ref_epoch(self, app_name: str, expected_epoch: Optional[int]) -> bool:
        if expected_epoch is None:
            return True
        return self.current_epoch(app_name) == int(expected_epoch)

    @contextmanager
    def acquire_lane(
        self,
        app_name: str,
        *,
        foreground: bool = True,
        expected_epoch: Optional[int] = None,
        mutate: bool = False,
    ) -> Iterator[int]:
        """Acquire foreground + per-app lane locks in deadlock-free order.

        Validates ``expected_epoch`` before yielding the current epoch; if
        ``mutate=True``, increments the app's A11y ref epoch on completion.
        """
        key = self._norm_app(app_name)
        app_lock = self._get_app_lock(key)
        if foreground:
            self._foreground_lock.acquire()
        try:
            app_lock.acquire()
            try:
                cur_epoch = self.current_epoch(key)
                if expected_epoch is not None and int(expected_epoch) != cur_epoch:
                    raise StaleRefEpochError(
                        f"Stale A11y ref epoch for {app_name!r}: "
                        f"expected {expected_epoch}, current is {cur_epoch}"
                    )
                yield cur_epoch
                if mutate:
                    self.bump_epoch(key)
            finally:
                app_lock.release()
        finally:
            if foreground:
                self._foreground_lock.release()


class RouteTarget(str, Enum):
    """Deterministic execution routing hierarchy."""

    NATIVE_TOOL = "native_tool"
    MCP = "mcp"
    CODING_AGENT = "coding_agent"
    BROWSER_CDP = "browser_cdp"
    DESKTOP_GUI = "desktop_gui"


@dataclass(frozen=True)
class RouteDecision:
    """Result of routing a task to the highest-priority structured channel."""

    target: RouteTarget
    handler_name: str
    reason: str = ""


@dataclass
class BatchStep:
    """Single step in an intent-level batched execution plan."""

    action: ComputerAction
    wait_predicate: Optional[Callable[[Any], bool]] = None
    timeout_s: float = 5.0
    poll_interval_s: float = 0.05
    description: str = ""
    readback_verify: Optional[str] = None
    readback_ref: Optional[str] = None
    readback_exact: bool = False


@dataclass
class BatchExecutionResult:
    """Outcome of running a sequence of :class:`BatchStep` locally."""

    success: bool
    completed_steps: int
    total_steps: int
    results: List[ActionResult] = field(default_factory=list)
    failed_step: Optional[int] = None
    error: str = ""


def _extract_readback_value(obs: Any, target_ref: Optional[str] = None) -> Optional[str]:
    """Extract typed/field value from an A11yTree, observation dict, or string."""
    if obs is None:
        return None
    if isinstance(obs, str):
        return obs
    if isinstance(obs, A11yTree):
        stack = list(reversed(obs.nodes))
        focused_val: Optional[str] = None
        while stack:
            node = stack.pop()
            if target_ref and node.ref_id == target_ref:
                return node.value if node.value else node.name
            if node.focused and focused_val is None:
                focused_val = node.value if node.value else node.name
            if node.children:
                stack.extend(reversed(node.children))
        return focused_val
    if isinstance(obs, Mapping):
        if "value" in obs and obs["value"] is not None:
            return str(obs["value"])
        if "text" in obs and obs["text"] is not None:
            return str(obs["text"])
        a11y = obs.get("a11y")
        if isinstance(a11y, A11yTree):
            return _extract_readback_value(a11y, target_ref=target_ref)
        nodes = a11y.get("nodes") if isinstance(a11y, Mapping) else obs.get("nodes")
        if isinstance(nodes, Sequence) and not isinstance(nodes, (str, bytes)):
            focused_val = None
            for node in nodes:
                if not isinstance(node, Mapping):
                    continue
                if target_ref and node.get("ref_id") == target_ref:
                    val = node.get("value")
                    return str(val if val is not None else node.get("name", ""))
                if node.get("focused") and focused_val is None:
                    val = node.get("value")
                    focused_val = str(val if val is not None else node.get("name", ""))
            if focused_val is not None:
                return focused_val
    return None


def is_praisonai_browser_available() -> bool:
    """Check whether ``praisonai_browser`` is installed without importing it."""
    return importlib.util.find_spec("praisonai_browser") is not None


class HybridExecutionRouter:
    """Routes tasks deterministically: Native Tool -> MCP -> Coding Agent -> Browser CDP -> Desktop GUI.

    Uses lazy ``importlib.util.find_spec(...)`` bridges so ``praisonai.computer``
    stays decoupled from ``praisonai-browser`` and ``praisonai-code``.
    """

    def __init__(
        self,
        *,
        latency_engine: Optional[LatencyEngine] = None,
        native_tools: Optional[Mapping[str, Callable[..., Any]]] = None,
        mcp_tools: Optional[Mapping[str, Callable[..., Any]]] = None,
        browser_handler: Optional[Callable[..., Any]] = None,
        browser_available: Optional[bool] = None,
        coding_bridge: Optional[CodingAgentBridge] = None,
        coding_handler: Optional[Callable[..., Any]] = None,
        coding_available: Optional[bool] = None,
        lane_scheduler: Optional[AppLaneScheduler] = None,
    ) -> None:
        self.latency_engine = latency_engine
        self.native_tools: Dict[str, Callable[..., Any]] = dict(native_tools or {})
        self.mcp_tools: Dict[str, Callable[..., Any]] = dict(mcp_tools or {})
        self.browser_handler = browser_handler
        self._browser_available_override = browser_available
        self.coding_bridge = coding_bridge
        self.coding_handler = coding_handler
        self._coding_available_override = coding_available
        self.lane_scheduler = lane_scheduler or AppLaneScheduler()

    @property
    def browser_available(self) -> bool:
        if self._browser_available_override is not None:
            return self._browser_available_override
        if self.browser_handler is not None:
            return True
        return is_praisonai_browser_available()

    @property
    def coding_available(self) -> bool:
        if self._coding_available_override is not None:
            return self._coding_available_override
        if self.coding_handler is not None:
            return True
        if self.coding_bridge is not None:
            return self.coding_bridge.available
        return is_coding_agent_available()

    def register_native_tool(self, name: str, fn: Callable[..., Any]) -> None:
        self.native_tools[name] = fn

    def register_mcp_tool(self, name: str, fn: Callable[..., Any]) -> None:
        self.mcp_tools[name] = fn

    def route(
        self,
        task: str,
        *,
        tool_name: Optional[str] = None,
        is_browser_task: Optional[bool] = None,
        is_coding_task: Optional[bool] = None,
    ) -> RouteDecision:
        """Select the highest-priority execution target for ``task``."""
        if tool_name and tool_name in self.native_tools:
            return RouteDecision(
                target=RouteTarget.NATIVE_TOOL,
                handler_name=tool_name,
                reason="matched_native_tool",
            )
        task_lower = (task or "").strip().lower()
        for name in self.native_tools:
            if name.lower() == task_lower:
                return RouteDecision(
                    target=RouteTarget.NATIVE_TOOL,
                    handler_name=name,
                    reason="matched_native_tool_name",
                )

        if tool_name and tool_name in self.mcp_tools:
            return RouteDecision(
                target=RouteTarget.MCP,
                handler_name=tool_name,
                reason="matched_mcp_tool",
            )
        for name in self.mcp_tools:
            if name.lower() == task_lower:
                return RouteDecision(
                    target=RouteTarget.MCP,
                    handler_name=name,
                    reason="matched_mcp_tool_name",
                )

        cue = detect_coding_agent_cue(task or "")
        coding_intent = (
            bool(is_coding_task)
            if is_coding_task is not None
            else (cue is not None or is_coding_intent(task or ""))
        )
        if coding_intent and self.coding_available:
            return RouteDecision(
                target=RouteTarget.CODING_AGENT,
                handler_name=cue or "praisonai_code.cli_backends",
                reason="matched_coding_cue" if cue else "matched_coding_intent",
            )

        browser_intent = (
            bool(is_browser_task)
            if is_browser_task is not None
            else bool(_BROWSER_INTENT_RE.search(task or ""))
        )
        if browser_intent and self.browser_available:
            return RouteDecision(
                target=RouteTarget.BROWSER_CDP,
                handler_name="praisonai_browser",
                reason="matched_browser_cdp",
            )

        return RouteDecision(
            target=RouteTarget.DESKTOP_GUI,
            handler_name="latency_engine",
            reason="fallback_desktop_gui",
        )

    def dispatch(
        self,
        task: str,
        *,
        tool_name: Optional[str] = None,
        tool_args: Optional[Mapping[str, Any]] = None,
        is_browser_task: Optional[bool] = None,
        is_coding_task: Optional[bool] = None,
        frame: Any = None,
        a11y_tree: Any = None,
    ) -> Tuple[RouteDecision, Any]:
        """Route and invoke the chosen backend."""
        decision = self.route(
            task,
            tool_name=tool_name,
            is_browser_task=is_browser_task,
            is_coding_task=is_coding_task,
        )
        kwargs = dict(tool_args or {})

        if decision.target is RouteTarget.NATIVE_TOOL:
            return decision, self.native_tools[decision.handler_name](**kwargs)

        if decision.target is RouteTarget.MCP:
            return decision, self.mcp_tools[decision.handler_name](**kwargs)

        if decision.target is RouteTarget.CODING_AGENT:
            if self.coding_handler is not None:
                return decision, self.coding_handler(task, **kwargs)
            bridge = self.coding_bridge or CodingAgentBridge()
            return decision, bridge.execute(task, **kwargs)

        if decision.target is RouteTarget.BROWSER_CDP:
            if self.browser_handler is not None:
                return decision, self.browser_handler(task, **kwargs)
            import praisonai_browser  # type: ignore

            return decision, {
                "browser_module": getattr(praisonai_browser, "__name__", "praisonai_browser"),
                "task": task,
            }

        if self.latency_engine is None:
            return decision, ActionResult(
                success=False,
                blocked_reason="no_latency_engine",
                message="Desktop GUI fallback requested without LatencyEngine configured",
            )
        return decision, self.latency_engine.run_instruction(
            task,
            frame=frame,
            a11y_tree=a11y_tree,
        )

    def execute_batched_plan(
        self,
        steps: Sequence[BatchStep],
        observer: Callable[[], Any],
        *,
        executor: Optional[Callable[[ComputerAction], ActionResult]] = None,
        frame: Optional[Any] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> BatchExecutionResult:
        """Execute a multi-step intent plan locally with fail-fast abort and readback verification."""
        results: List[ActionResult] = []
        total = len(steps)

        for idx, step in enumerate(steps):
            safety = getattr(self.latency_engine, "safety", None)
            if safety is not None and getattr(safety, "confirm_pill_active", False):
                res = ActionResult(
                    success=False,
                    blocked_reason="confirm_pill_active",
                    message="Blocked: ConfirmPill is active (synthetic HID frozen)",
                )
                results.append(res)
                return BatchExecutionResult(
                    success=False,
                    completed_steps=idx,
                    total_steps=total,
                    results=results,
                    failed_step=idx,
                    error="confirm_pill_active",
                )

            if executor is not None:
                res = executor(step.action)
            elif self.latency_engine is not None:
                res = self.latency_engine.execute_action(
                    step.action,
                    frame=frame,
                    tier="BATCH",
                    label=step.description,
                )
            else:
                return BatchExecutionResult(
                    success=False,
                    completed_steps=idx,
                    total_steps=total,
                    results=results,
                    failed_step=idx,
                    error="No executor or LatencyEngine configured",
                )

            results.append(res)
            # Abort trailing steps immediately on any denied, blocked, stale, or failed step.
            if not res.success or bool(res.blocked_reason) or bool(res.stale_fence):
                return BatchExecutionResult(
                    success=False,
                    completed_steps=idx,
                    total_steps=total,
                    results=results,
                    failed_step=idx,
                    error=res.blocked_reason or res.message or "step_failed",
                )

            # Optional A11y readback verification (e.g. confirm typed text BEFORE Submit).
            if step.readback_verify is not None:
                obs = observer()
                ref = step.readback_ref or step.action.target_ref
                actual = _extract_readback_value(obs, target_ref=ref)
                expected = str(step.readback_verify)
                ok = (
                    actual == expected
                    if step.readback_exact
                    else (actual is not None and expected in actual)
                )
                if not ok:
                    return BatchExecutionResult(
                        success=False,
                        completed_steps=idx,
                        total_steps=total,
                        results=results,
                        failed_step=idx,
                        error=(
                            f"readback_verify_mismatch at step {idx}: "
                            f"expected {expected!r}, got {actual!r}"
                        ),
                    )

            if step.wait_predicate is not None:
                deadline = clock() + max(0.0, float(step.timeout_s))
                matched = False
                while True:
                    obs = observer()
                    if step.wait_predicate(obs):
                        matched = True
                        break
                    if clock() >= deadline:
                        break
                    sleep_fn(max(0.0, float(step.poll_interval_s)))
                if not matched:
                    return BatchExecutionResult(
                        success=False,
                        completed_steps=idx,
                        total_steps=total,
                        results=results,
                        failed_step=idx,
                        error=f"wait_predicate timed out after {step.timeout_s}s at step {idx}",
                    )

        return BatchExecutionResult(
            success=True,
            completed_steps=total,
            total_steps=total,
            results=results,
        )


__all__ = [
    "StaleRefEpochError",
    "AppLaneScheduler",
    "RouteTarget",
    "RouteDecision",
    "BatchStep",
    "BatchExecutionResult",
    "is_praisonai_browser_available",
    "HybridExecutionRouter",
]
