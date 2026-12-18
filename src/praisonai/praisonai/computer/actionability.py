"""Pre-action actionability checks and monotonic rung execution.

Ensures targets are visible, geometrically stable, identity-verified, unoccluded
(via 5-point probing for physical pointer delivery, skipped for semantic AX/UIA
delivery), in the permitted foreground scope, and never double-clicked across
input fallback rungs.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Callable, List, Optional, Sequence, Tuple

from praisonaiagents.computer.protocols import (
    NORM_SCALE,
    A11yNode,
    ActionResult,
    ComputerAction,
    NormPoint,
    NormRect,
)
from praisonai.computer.safety import matches_app_name

logger = logging.getLogger(__name__)

_PROBE_OFFSETS: Tuple[Tuple[float, float], ...] = (
    (0.50, 0.50),  # center first
    (0.25, 0.25),  # top-left quadrant
    (0.75, 0.25),  # top-right quadrant
    (0.25, 0.75),  # bottom-left quadrant
    (0.75, 0.75),  # bottom-right quadrant
)

_READ_ONLY_VERBS = frozenset({"observe", "screenshot", "snapshot", "wait", "inspect"})
_READ_ONLY_MODES = frozenset({"observe", "dry-run", "guide"})


class ActionabilityStatus(str, Enum):
    """Tri-state outcome of an actionability pre-flight check."""

    PASS = "pass"
    FAIL = "fail"
    UNKNOWN = "unknown"


class PointerDelivery(str, Enum):
    """How the action will be delivered to the target element."""

    NOT_APPLICABLE = "not_applicable"
    SEMANTIC = "semantic"
    PHYSICAL = "physical"


@dataclass(frozen=True)
class ActionabilityVerdict:
    """Result of actionability pre-flight verification."""

    actionable: bool
    reason: str = ""
    target_point: Optional[NormPoint] = None
    occluder: Optional[str] = None
    status: ActionabilityStatus = ActionabilityStatus.PASS
    delivery: PointerDelivery = PointerDelivery.PHYSICAL


def verify_live_identity(
    expected_node: A11yNode,
    live_node: Optional[A11yNode],
) -> Tuple[bool, str]:
    """Re-validate ``role``, ``ref_id``, and ``name`` on the live element before dispatch."""
    if live_node is None:
        return False, "live_node_missing"
    if not live_node.enabled:
        return False, "live_node_disabled"
    exp_role = (expected_node.role or "").strip().lower()
    live_role = (live_node.role or "").strip().lower()
    if exp_role and live_role and exp_role != live_role:
        return False, f"role_mismatch:{expected_node.role}!={live_node.role}"
    if expected_node.ref_id and live_node.ref_id and expected_node.ref_id != live_node.ref_id:
        return False, f"ref_mismatch:{expected_node.ref_id}!={live_node.ref_id}"
    exp_name = (expected_node.name or "").strip()
    live_name = (live_node.name or "").strip()
    if exp_name and live_name and exp_name != live_name:
        return False, f"name_mismatch:{exp_name}!={live_name}"
    return True, ""


def _rect_signature(rect: NormRect, tolerance: float) -> Tuple[int, int, int, int]:
    step = tolerance if tolerance > 0 else 1.0
    return (
        int(round(rect.x / step)),
        int(round(rect.y / step)),
        int(round(rect.width / step)),
        int(round(rect.height / step)),
    )


def _matches_app(candidate: str, allowed: Sequence[str]) -> bool:
    return any(matches_app_name(candidate, entry) for entry in allowed)


class ActionabilityGate:
    """Pre-action verification and monotonic multi-rung execution gate."""

    def verify_live_identity(
        self,
        expected_node: A11yNode,
        live_node: Optional[A11yNode],
    ) -> Tuple[bool, str]:
        """Re-validate ``role``, ``ref_id``, and ``name`` before dispatching an action."""
        return verify_live_identity(expected_node, live_node)

    def check_visibility(self, node: A11yNode) -> bool:
        """Return True if ``node`` is enabled with positive on-screen bounds."""
        if not node.enabled or node.bounds is None:
            return False
        raw = node.bounds
        if raw.width <= 0.0 or raw.height <= 0.0:
            return False
        # Verify intersection with [0, 1000] x [0, 1000] viewport.
        x0 = max(0.0, raw.x)
        y0 = max(0.0, raw.y)
        x1 = min(NORM_SCALE, raw.x + raw.width)
        y1 = min(NORM_SCALE, raw.y + raw.height)
        return (x1 - x0) > 0.0 and (y1 - y0) > 0.0

    def check_stability(
        self,
        samples: Sequence[Optional[NormRect]],
        *,
        min_samples: int = 2,
        tolerance: float = 0.5,
    ) -> bool:
        """Return True when the trailing ``min_samples`` bounds have stabilized."""
        if min_samples < 1 or len(samples) < min_samples:
            return False
        tail = samples[-min_samples:]
        if any(r is None for r in tail):
            return False
        sigs = [_rect_signature(r, tolerance) for r in tail if r is not None]
        first = sigs[0]
        return all(s == first for s in sigs[1:])

    def hit_test_5_points(
        self,
        rect: NormRect,
        hit_tester: Callable[[NormPoint], bool],
    ) -> Tuple[bool, Optional[NormPoint]]:
        """Probe center ``(0.5, 0.5)`` + 4 quadrants ``(0.25/0.75)``.

        Returns ``(True, point)`` for the first unoccluded point, or
        ``(False, None)`` if all 5 probe points are occluded.
        """
        clamped = rect.clamped()
        if clamped.width <= 0.0 or clamped.height <= 0.0:
            return False, None

        for fx, fy in _PROBE_OFFSETS:
            candidate = NormPoint(
                x=clamped.x + clamped.width * fx,
                y=clamped.y + clamped.height * fy,
            ).clamped()
            if hit_tester(candidate):
                return True, candidate
        return False, None

    def check_foreground(
        self,
        action: ComputerAction,
        mode: str,
        frontmost_bundle: str,
        allowed_apps: Optional[Sequence[str]],
    ) -> Tuple[bool, str]:
        """Verify mode and foreground app scope before executing an action."""
        mode_norm = (mode or "assist").strip().lower().replace("_", "-")
        verb_norm = (action.verb or "").strip().lower()

        if mode_norm in _READ_ONLY_MODES and verb_norm not in _READ_ONLY_VERBS:
            return False, f"{mode_norm}_mode_read_only"

        if mode_norm == "background" and action.target_pid is not None:
            if allowed_apps is not None and action.app_name:
                if not _matches_app(action.app_name, allowed_apps):
                    return False, f"app_out_of_scope:{action.app_name}"
            return True, ""

        if allowed_apps is not None:
            if not _matches_app(frontmost_bundle, allowed_apps):
                return False, f"app_out_of_scope:{frontmost_bundle}"

        if action.app_name and frontmost_bundle:
            if not _matches_app(frontmost_bundle, (action.app_name,)):
                return (
                    False,
                    f"foreground_mismatch:{frontmost_bundle}!={action.app_name}",
                )

        return True, ""

    def evaluate_node(
        self,
        node: A11yNode,
        *,
        bounds_samples: Optional[Sequence[Optional[NormRect]]] = None,
        hit_tester: Optional[Callable[[NormPoint], bool]] = None,
        occluder_lookup: Optional[Callable[[NormPoint], Optional[str]]] = None,
        live_node: Optional[A11yNode] = None,
        delivery: PointerDelivery = PointerDelivery.PHYSICAL,
    ) -> ActionabilityVerdict:
        """Run visibility, live identity, stability, and (for physical delivery) 5-point hit-test."""
        if live_node is not None:
            id_ok, id_reason = verify_live_identity(node, live_node)
            if not id_ok:
                return ActionabilityVerdict(
                    actionable=False,
                    reason=id_reason,
                    status=ActionabilityStatus.FAIL,
                    delivery=delivery,
                )

        if not self.check_visibility(node):
            return ActionabilityVerdict(
                actionable=False,
                reason="not_visible_or_disabled",
                status=ActionabilityStatus.FAIL,
                delivery=delivery,
            )

        assert node.bounds is not None
        if bounds_samples is not None and not self.check_stability(bounds_samples):
            return ActionabilityVerdict(
                actionable=False,
                reason="bounds_unstable",
                status=ActionabilityStatus.FAIL,
                delivery=delivery,
            )

        # Semantic (AXPress/UIA Invoke) and non-pointer actions skip 5-point physical hit-test.
        if delivery in (PointerDelivery.SEMANTIC, PointerDelivery.NOT_APPLICABLE):
            return ActionabilityVerdict(
                actionable=True,
                target_point=node.bounds.center(),
                status=ActionabilityStatus.PASS,
                delivery=delivery,
            )

        if hit_tester is not None:
            try:
                ok, pt = self.hit_test_5_points(node.bounds, hit_tester)
            except Exception as exc:
                logger.debug("5-point hit-test failed (%s); returning UNKNOWN", exc)
                return ActionabilityVerdict(
                    actionable=False,
                    reason=f"hit_test_error:{exc}",
                    status=ActionabilityStatus.UNKNOWN,
                    delivery=delivery,
                )
            if not ok or pt is None:
                center = node.bounds.center()
                occluder = occluder_lookup(center) if occluder_lookup is not None else None
                return ActionabilityVerdict(
                    actionable=False,
                    reason="occluded",
                    target_point=None,
                    occluder=occluder,
                    status=ActionabilityStatus.FAIL,
                    delivery=delivery,
                )
            return ActionabilityVerdict(
                actionable=True,
                target_point=pt,
                status=ActionabilityStatus.PASS,
                delivery=delivery,
            )

        return ActionabilityVerdict(
            actionable=True,
            target_point=node.bounds.center(),
            status=ActionabilityStatus.PASS,
            delivery=delivery,
        )

    def execute_monotonic_chain(
        self,
        rungs: Sequence[Tuple[str, Callable[[], ActionResult]]],
    ) -> ActionResult:
        """Execute input rungs monotonically, stopping as soon as any rung delivers/attempts.

        A rung may fall through ONLY when it cleanly declines without sending an
        input event (``success=False``, empty ``delivered_via``, not marked
        ``metadata['attempted']=True``, no ``blocked_reason``, no ``stale_fence``).
        This guarantees we never double-click or double-type across fallback rungs.
        """
        tried: List[str] = []
        for rung_name, runner in rungs:
            tried.append(rung_name)
            result = runner()
            if result.success:
                if not result.delivered_via:
                    result.delivered_via = rung_name
                return result
            attempted = bool(result.metadata.get("attempted", False))
            if (
                result.delivered_via
                or attempted
                or result.blocked_reason
                or result.stale_fence
            ):
                logger.debug(
                    "Monotonic chain stopped at rung %s (delivered_via=%r attempted=%s blocked=%r stale=%s)",
                    rung_name,
                    result.delivered_via,
                    attempted,
                    result.blocked_reason,
                    result.stale_fence,
                )
                return result

        return ActionResult(
            success=False,
            message="all_rungs_exhausted",
            metadata={"tried_rungs": tried},
        )


__all__ = [
    "ActionabilityStatus",
    "PointerDelivery",
    "ActionabilityVerdict",
    "verify_live_identity",
    "ActionabilityGate",
]
