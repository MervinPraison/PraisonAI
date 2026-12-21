"""Unit tests for PreemptionController (Double-Esc, mouse travel, synthetic tag ignore, atexit)."""

from __future__ import annotations

from praisonaiagents.agent.interrupt import InterruptController
from praisonaiagents.agent.protocols import SteeringPriority
from praisonai.computer.preemption import PreemptionController


def test_double_esc_preemption_triggers_interrupt_modifiers_and_steer():
    now = [10.0]
    released = []
    cancelled = []
    steered = []
    ic = InterruptController()

    ctrl = PreemptionController(
        interrupt_controller=ic,
        steer_callback=steered.append,
        release_modifiers=lambda: released.append(True),
        double_esc_window_s=1.0,
        mouse_travel_px=30.0,
        clock=lambda: now[0],
        register_atexit=False,
    )
    ctrl.register_cancel_callback(cancelled.append)

    # First Esc does not preempt yet
    assert ctrl.on_physical_key("Esc") is False
    assert ctrl.is_preempted is False

    # Own synthetic Esc MUST be ignored
    now[0] = 10.2
    assert ctrl.on_physical_key("Esc", synthetic_tag=ctrl.event_tag) is False
    assert ctrl.is_preempted is False

    # Second physical Esc within 1.0s triggers full preemption
    now[0] = 10.5
    assert ctrl.on_physical_key("Escape") is True
    assert ctrl.is_preempted is True
    assert ctrl.last_reason == "double_esc"
    assert len(released) == 1
    assert cancelled == ["double_esc"]
    assert ic.is_set() is True
    assert ic.reason == "double_esc"
    assert len(steered) == 1
    assert steered[0].priority == SteeringPriority.INTERRUPT


def test_double_esc_outside_window_does_not_preempt():
    now = [0.0]
    ctrl = PreemptionController(
        double_esc_window_s=1.0, clock=lambda: now[0], register_atexit=False
    )
    assert ctrl.on_physical_key("esc") is False
    now[0] = 1.5
    assert ctrl.on_physical_key("esc") is False
    assert ctrl.is_preempted is False


def test_physical_mouse_travel_threshold_and_synthetic_tag_filtering():
    released = []
    ctrl = PreemptionController(
        release_modifiers=lambda: released.append(True),
        mouse_travel_px=30.0,
        register_atexit=False,
    )

    # Synthetic moves of 500px MUST be ignored
    assert ctrl.on_physical_mouse_move(0.0, 0.0, synthetic_tag=ctrl.event_tag) is False
    assert ctrl.on_physical_mouse_move(500.0, 500.0, synthetic_tag=ctrl.event_tag) is False
    assert ctrl.cumulative_mouse_px == 0.0
    assert ctrl.is_preempted is False

    # Physical moves accumulating >= 30px trigger preemption
    assert ctrl.on_physical_mouse_move(100.0, 100.0) is False
    assert ctrl.on_physical_mouse_move(115.0, 100.0) is False  # +15px
    assert ctrl.is_preempted is False
    assert ctrl.on_physical_mouse_move(115.0, 120.0) is True  # +20px -> 35px >= 30px
    assert ctrl.is_preempted is True
    assert ctrl.last_reason == "physical_mouse_takeover"
    assert len(released) == 1


def test_close_releases_modifiers_and_reset_clears_state():
    released = []
    ctrl = PreemptionController(
        release_modifiers=lambda: released.append(True),
        register_atexit=True,
    )
    ctrl.preempt("manual_stop")
    assert ctrl.is_preempted is True
    ctrl.reset()
    assert ctrl.is_preempted is False
    ctrl.close()
    assert len(released) == 2
