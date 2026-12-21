"""Unit tests for ActionabilityGate (visibility, stability, 5-point hit test, monotonic chain)."""

from __future__ import annotations

from praisonaiagents.computer.protocols import (
    A11yNode,
    ActionResult,
    ComputerAction,
    NormPoint,
    NormRect,
)
from praisonai.computer.actionability import ActionabilityGate


def test_visibility_checks():
    gate = ActionabilityGate()
    visible = A11yNode(
        ref_id="ok",
        role="AXButton",
        bounds=NormRect(100.0, 100.0, 80.0, 40.0),
        enabled=True,
    )
    disabled = A11yNode(
        ref_id="dis",
        role="AXButton",
        bounds=NormRect(100.0, 100.0, 80.0, 40.0),
        enabled=False,
    )
    zero_sized = A11yNode(
        ref_id="zero",
        role="AXButton",
        bounds=NormRect(100.0, 100.0, 0.0, 40.0),
        enabled=True,
    )
    offscreen = A11yNode(
        ref_id="off",
        role="AXButton",
        bounds=NormRect(1200.0, 100.0, 80.0, 40.0),
        enabled=True,
    )
    assert gate.check_visibility(visible) is True
    assert gate.check_visibility(disabled) is False
    assert gate.check_visibility(zero_sized) is False
    assert gate.check_visibility(offscreen) is False


def test_stability_checks():
    gate = ActionabilityGate()
    r1 = NormRect(100.0, 200.0, 50.0, 30.0)
    r2 = NormRect(100.1, 200.1, 50.0, 30.0)
    r_moved = NormRect(140.0, 200.0, 50.0, 30.0)

    assert gate.check_stability([r1]) is False
    assert gate.check_stability([r1, None]) is False
    assert gate.check_stability([r1, r_moved]) is False
    assert gate.check_stability([r_moved, r1, r2]) is True


def test_hit_test_5_points_falls_back_to_unoccluded_quadrant():
    gate = ActionabilityGate()
    rect = NormRect(100.0, 100.0, 200.0, 200.0)
    probed: list[NormPoint] = []

    def tester(pt: NormPoint) -> bool:
        probed.append(pt)
        # Center (200, 200) and top-left (150, 150) occluded; top-right (250, 150) clear!
        return pt.x > 220.0 and pt.y < 180.0

    ok, target = gate.hit_test_5_points(rect, tester)
    assert ok is True
    assert target == NormPoint(250.0, 150.0)
    assert len(probed) == 3

    # Fully occluded -> False, None
    ok2, target2 = gate.hit_test_5_points(rect, lambda _pt: False)
    assert ok2 is False
    assert target2 is None


def test_check_foreground_and_modes():
    gate = ActionabilityGate()
    click = ComputerAction(verb="click", point=NormPoint(500.0, 500.0))

    assert gate.check_foreground(click, "observe", "Safari", None)[0] is False
    assert (
        gate.check_foreground(
            ComputerAction(verb="observe"), "observe", "Safari", None
        )[0]
        is True
    )
    assert gate.check_foreground(click, "assist", "Safari", ["Safari", "Notes"])[0] is True
    assert gate.check_foreground(click, "assist", "Slack", ["Safari", "Notes"])[0] is False

    bg_click = ComputerAction(
        verb="click", point=NormPoint(500.0, 500.0), target_pid=4242, app_name="Notes"
    )
    assert gate.check_foreground(bg_click, "background", "Safari", ["Notes"])[0] is True


def test_execute_monotonic_chain_never_double_clicks():
    gate = ActionabilityGate()
    calls: list[str] = []

    # Rung 1 declines cleanly (not applicable), Rung 2 attempts and fails -> MUST NOT call Rung 3!
    def rung1() -> ActionResult:
        calls.append("rung1")
        return ActionResult(success=False, message="not_applicable")

    def rung2() -> ActionResult:
        calls.append("rung2")
        return ActionResult(
            success=False,
            message="post_failed_after_send",
            metadata={"attempted": True},
        )

    def rung3() -> ActionResult:
        calls.append("rung3")
        return ActionResult(success=True, delivered_via="hid")

    res = gate.execute_monotonic_chain(
        (("ax_press", rung1), ("post_to_pid", rung2), ("hid", rung3))
    )
    assert res.success is False
    assert calls == ["rung1", "rung2"]

    # Clean fallthrough succeeds on rung3
    calls.clear()
    res2 = gate.execute_monotonic_chain(
        (
            ("ax_press", rung1),
            ("hid", rung3),
        )
    )
    assert res2.success is True
    assert res2.delivered_via == "hid"
    assert calls == ["rung1", "rung3"]
