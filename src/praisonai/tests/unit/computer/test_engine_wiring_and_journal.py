"""Comprehensive deterministic unit tests for Engine upgrades, live wiring, Journal, Facade & CLI."""

from __future__ import annotations

import asyncio
import json
import math
import os
import socket
import stat
import threading
import urllib.request
from pathlib import Path
from typing import Any, List, Optional

import pytest

import praisonai.computer
from praisonaiagents.computer.protocols import (
    A11yNode,
    A11yTree,
    ActionResult,
    ComputerAction,
    ConfirmPillRequest,
    ConfirmPillResult,
    DisplayGeometry,
    FrameEnvelope,
    NormPoint,
    NormRect,
)
from praisonai.cli.commands.computer import (
    app as cli_app,
    collect_doctor_report,
    run_offline_benchmark,
    run_replay_command,
    run_start_session,
)
from praisonai.computer.computer import Computer
from praisonai.computer.drivers import MockComputerDriver
from praisonai.computer.engine.coding_bridge import (
    CodingAgentBridge,
    detect_coding_agent_cue,
    is_coding_intent,
)
from praisonai.computer.engine.decider import (
    BUILTIN_CALIBRATIONS,
    System1Decider,
    rank_a11y_nodes,
)
from praisonai.computer.engine.latency import (
    ExecutionMode,
    InstantCommandGrammar,
    LatencyEngine,
    TaskProgressTracker,
)
from praisonai.computer.engine.local_profiles import (
    HardwareTier,
    detect_hardware_profile,
)
from praisonai.computer.engine.motor import (
    DeixisMotorAdapter,
    HoloMotorAdapter,
    UITarsMotorAdapter,
    first_json,
)
from praisonai.computer.engine.router import (
    AppLaneScheduler,
    BatchStep,
    HybridExecutionRouter,
    RouteTarget,
    StaleRefEpochError,
)
from praisonai.computer.engine.stream_guard import (
    IdempotencyLock,
    StreamDivergedError,
    StreamGuard,
)
from praisonai.computer.engine.verify import PostActionVerifier
from praisonai.computer.geometry import DisplayFrameFence
from praisonai.computer.journal import ComputerRunJournal
from praisonai.computer.perception.image_codec import PNG_SIGNATURE
from praisonai.computer.preemption import PreemptionController
from praisonai.computer.safety import RepeatGuard, SafetyFirewall
from praisonai.computer.telemetry import ComputerTelemetry
from praisonai.computer.tools import ComputerTools


def _raw_frame(
    *,
    width: int = 20,
    height: int = 20,
    fill: int = 50,
    channels: int = 3,
    mime_type: str = "image/x-raw-rgb",
    generation_id: int = 1,
    capture_ntp_ms: int = 5000,
) -> FrameEnvelope:
    geom = DisplayGeometry(
        display_id="disp-0",
        x=0.0,
        y=0.0,
        width_pt=1440.0,
        height_pt=900.0,
        width_px=2880,
        height_px=1800,
        scale_factor=2.0,
        is_primary=True,
    )
    return FrameEnvelope(
        image_bytes=bytes([fill] * (width * height * channels)),
        mime_type=mime_type,
        width=width,
        height=height,
        generation_id=generation_id,
        capture_ntp_ms=capture_ntp_ms,
        geometry=geom,
        display_id="disp-0",
    )


class _ConfirmingOverlay:
    """Mock overlay that records ConfirmPill calls and inspects safety freeze state."""

    def __init__(
        self,
        *,
        approve: bool = True,
        timed_out: bool = False,
        on_request: Optional[Any] = None,
    ) -> None:
        self.approve = approve
        self.timed_out = timed_out
        self.on_request = on_request
        self.requests: List[ConfirmPillRequest] = []
        self.annotations: List[Any] = []
        self.clear_calls: int = 0

    def show_annotation(self, annotation: Any) -> None:
        self.annotations.append(annotation)

    def show_cursor(self, point: NormPoint, label: str = "") -> None:
        pass

    def request_confirmation(self, request: ConfirmPillRequest) -> ConfirmPillResult:
        self.requests.append(request)
        if self.on_request is not None:
            self.on_request(request)
        return ConfirmPillResult(
            request_id=request.request_id,
            approved=self.approve,
            reason="" if self.approve else ("timed_out" if self.timed_out else "user_denied"),
            physical_verified=self.approve,
            timed_out=self.timed_out,
        )

    def clear(self, annotation_id: Optional[str] = None) -> None:
        self.clear_calls += 1

    def close(self) -> None:
        pass


class TestDeciderUpgrades:
    def test_builtin_calibrations_and_hierarchical_lookup(self) -> None:
        assert {"deem-4b", "karar-4b", "wahler-4b"} <= set(BUILTIN_CALIBRATIONS.keys())

        d_tr = System1Decider.from_calibration("builtin:karar-4b", language="tr")
        # f"{kind}:{lang}" exact match
        assert d_tr.temperature_for("verify") == pytest.approx(BUILTIN_CALIBRATIONS["karar-4b"]["verify:tr"])
        # Fallback to kind when language-specific key absent
        assert d_tr.temperature_for("verify", language="fr") == pytest.approx(
            BUILTIN_CALIBRATIONS["karar-4b"]["verify"]
        )
        # Fallback to "default" when kind absent
        assert d_tr.temperature_for("unknown_kind", language="fr") == pytest.approx(
            BUILTIN_CALIBRATIONS["karar-4b"]["default"]
        )

        d_de = System1Decider.from_calibration("builtin:wahler-4b", language="de")
        assert d_de.temperature_for("confirm") == pytest.approx(
            BUILTIN_CALIBRATIONS["wahler-4b"]["confirm:de"]
        )

        with pytest.raises(ValueError, match="Unknown builtin calibration"):
            System1Decider.from_calibration("builtin:nonexistent")

    def test_rank_a11y_nodes_overlap_sequence_and_focus_boost(self) -> None:
        nodes = [
            A11yNode(ref_id="n1", role="AXButton", name="Cancel"),
            A11yNode(ref_id="n2", role="AXButton", name="Save Draft", focused=False),
            A11yNode(ref_id="n3", role="AXButton", name="Save Draft", focused=True),
            A11yNode(ref_id="n4", role="AXSecureTextField", name="Save Password", secure=True),
            A11yNode(ref_id="n5", role="AXStaticText", name="Random footer text"),
        ]
        ranked = rank_a11y_nodes("Save Draft", nodes, top_k=3)
        assert len(ranked) == 3
        # Focused matching node beats identical unfocused node
        assert ranked[0].ref_id == "n3"
        assert ranked[1].ref_id == "n2"
        # Secure node is excluded
        assert all(n.ref_id != "n4" for n in ranked)


class TestMotorUpgrades:
    def test_first_json_prose_and_code_fences(self) -> None:
        assert first_json('Sure! Here it is:\n```json\n{"point": [420, 310]}\n```\nDone.') == {
            "point": [420, 310]
        }
        assert first_json('The element is at {"bbox_2d": [100, 200, 300, 400]} right there.') == {
            "bbox_2d": [100, 200, 300, 400]
        }
        assert first_json("no json here") is None

    def test_deixis_bbox_2d_and_strict_rejection(self) -> None:
        frame = _raw_frame(width=100, height=100)
        adapter = DeixisMotorAdapter()

        # Qwen3-VL bbox_2d inside code fence
        pred = adapter.parse_response('```json\n{"bbox_2d": [100, 200, 300, 400]}\n```', frame)
        assert pred.found is True
        assert pred.point == NormPoint(200.0, 300.0)

        # Reject bool coordinates
        assert adapter.parse_response({"point": [True, 200]}, frame).found is False
        assert adapter.parse_response({"x": False, "y": 500}, frame).found is False
        assert adapter.parse_response({"bbox_2d": [0, 0, True, 100]}, frame).found is False

        # Reject out-of-range coordinates instead of silently clamping
        assert adapter.parse_response({"point": [-5, 500]}, frame).found is False
        assert adapter.parse_response({"point": [1500, 500]}, frame).found is False
        assert adapter.parse_response({"bbox_2d": [100, 200, 1200, 400]}, frame).found is False

        # Reject inverted boxes
        assert adapter.parse_response({"bbox_2d": [400, 200, 100, 400]}, frame).found is False
        assert adapter.parse_response({"bbox_2d": [100, 500, 300, 200]}, frame).found is False

    def test_uitars_coordinate_mode_unscaling_fix(self) -> None:
        # 1440x900 -> smart_resize -> (896, 1456)
        frame = _raw_frame(width=1440, height=900)
        resized_h, resized_w = UITarsMotorAdapter().target_dimensions(frame)
        assert resized_w > 1000

        # Auto mode: coords > 1000 are unscaled against resized_hw into NORM1000
        raw_x = resized_w * 0.75  # > 1000 when resized_w=1456 -> 1092
        raw_y = resized_h * 0.50
        auto_adapter = UITarsMotorAdapter(
            predict_fn=lambda instr, f, hw: f"click(start_box='({raw_x:.2f}, {raw_y:.2f})')",
            coordinate_mode="auto",
        )
        pred_auto = auto_adapter.locate("click right side", frame)
        assert pred_auto.found is True
        assert pred_auto.point is not None
        assert math.isclose(pred_auto.point.x, 750.0, abs_tol=1.0)
        assert math.isclose(pred_auto.point.y, 500.0, abs_tol=1.0)

        # Explicit absolute mode unscales even coords <= 1000
        abs_adapter = UITarsMotorAdapter(
            predict_fn=lambda instr, f, hw: f"click(start_box='({resized_w * 0.25:.2f}, {resized_h * 0.25:.2f})')",
            coordinate_mode="absolute",
        )
        pred_abs = abs_adapter.locate("click top-left", frame)
        assert pred_abs.found is True
        assert pred_abs.point is not None
        assert math.isclose(pred_abs.point.x, 250.0, abs_tol=1.0)
        assert math.isclose(pred_abs.point.y, 250.0, abs_tol=1.0)

        # Explicit normalized mode keeps [0, 1000] untouched and rejects > 1000
        norm_adapter = UITarsMotorAdapter(
            predict_fn=lambda instr, f, hw: "click(start_box='(400, 300)')",
            coordinate_mode="normalized",
        )
        assert norm_adapter.locate("x", frame).point == NormPoint(400.0, 300.0)

    def test_holo_motor_adapter(self) -> None:
        frame = _raw_frame(width=100, height=100)
        holo = HoloMotorAdapter(predict_fn=lambda instr, f: "Click(612.5, 480.0)")
        pred = holo.locate("click Search", frame)
        assert pred.found is True
        assert pred.point == NormPoint(612.5, 480.0)

        assert holo.parse_response({"coordinates": [250, 750]}, frame).point == NormPoint(250.0, 750.0)
        assert holo.parse_response("not_found", frame).found is False
        assert holo.parse_response({"coordinates": [1500, 500]}, frame).found is False


class TestStreamGuardAndIdempotencyUpgrades:
    def test_stream_guard_out_of_order_gap_buffering_and_overflow(self) -> None:
        guard = StreamGuard(max_pending=4)
        # Chunk 1 arrives before chunk 0 -> buffered in _pending
        assert guard.feed(" 100 200\n", attempt=0, offset=5) == []
        assert guard.pending_count == 1
        # Chunk 0 arrives -> drains contiguously and emits complete line!
        assert guard.feed("click", attempt=0, offset=0) == ["click 100 200"]
        assert guard.pending_count == 0

        # Unfilled gap on flush raises StreamDivergedError
        guard2 = StreamGuard(max_pending=4)
        guard2.feed("tail\n", attempt=0, offset=10)
        with pytest.raises(StreamDivergedError):
            guard2.flush()

        # Overflow beyond max_pending raises StreamDivergedError
        guard3 = StreamGuard(max_pending=2)
        guard3.feed("a", attempt=0, offset=10)
        guard3.feed("b", attempt=0, offset=20)
        with pytest.raises(StreamDivergedError):
            guard3.feed("c", attempt=0, offset=30)

    def test_idempotency_lock_settle_window_live(self) -> None:
        now = [10.0]
        lock = IdempotencyLock(settle_window_ms=200, clock=lambda: now[0])
        act = ComputerAction(verb="click", point=NormPoint(100.0, 200.0))

        assert lock.try_acquire(act, "frame-1") is True
        # Even if rounds rotate across another frame and bounce back within 50ms -> blocked!
        lock.begin_round("frame-other")
        lock.begin_round("frame-1")
        now[0] = 10.05  # 50ms < 200ms settle_window_ms
        assert lock.try_acquire(act, "frame-1") is False

        # After 250ms (> 200ms) -> allowed!
        now[0] = 10.25
        assert lock.try_acquire(act, "frame-1") is True


class TestPostActionVerifier:
    def test_policies_os_predicates_roi_and_decider_escalation(self) -> None:
        act = ComputerAction(verb="click", point=NormPoint(500.0, 500.0))

        # Policy "off"
        v_off = PostActionVerifier(policy="off")
        assert v_off.verify(act).status == "confirmed"

        # OS predicate: focus_changed / a11y_changed / window_title_changed
        v_os = PostActionVerifier(policy="os_roi")
        res_title = v_os.verify(
            act,
            before_window_title="Inbox",
            after_window_title="Compose",
        )
        assert res_title.status == "confirmed"
        assert res_title.method == "os_predicate"

        # ROI digest: change pixels inside ±40 around (500, 500) -> confirmed
        before = _raw_frame(width=40, height=40, fill=20)
        after_buf = bytearray(before.image_bytes)
        # Pixel (20, 20) is exactly at NORM1000 (500, 500)
        off = (20 * 40 + 20) * 3
        after_buf[off : off + 3] = b"\xff\xff\xff"
        after_changed = _raw_frame(width=40, height=40, fill=20)
        after_changed.image_bytes = bytes(after_buf)

        res_roi = v_os.verify(act, before_frame=before, after_frame=after_changed)
        assert res_roi.status == "confirmed"
        assert res_roi.method == "roi_digest"

        # Unchanged ROI -> uncertain under os_roi
        res_same = v_os.verify(act, before_frame=before, after_frame=before)
        assert res_same.status == "uncertain"

        # Escalates uncertain to System1Decider under os_then_decider
        decider = System1Decider(
            legal_symbols=["yes", "no"],
            predict_fn=lambda prompt, **kw: {"yes": -2.5, "no": -0.05},
        )
        v_esc = PostActionVerifier(policy="os_then_decider", decider=decider)
        res_esc = v_esc.verify(act, before_frame=before, after_frame=before)
        assert res_esc.status == "contradicted"
        assert res_esc.method == "decider"


class TestCodingBridgeAndRouterUpgrades:
    def test_coding_agent_route_and_voice_cues(self) -> None:
        assert detect_coding_agent_cue("@claude refactor src/app.py") == "claude"
        assert detect_coding_agent_cue("@codex fix the failing tests") == "codex"
        assert detect_coding_agent_cue("@praisonai-code run pytest") == "praisonai-code"
        assert is_coding_intent("run pytest on unit tests") is True

        captured = []
        bridge = CodingAgentBridge(
            executor=lambda prompt, backend="claude", **kw: captured.append((backend, prompt)) or f"ok:{backend}"
        )
        router = HybridExecutionRouter(
            coding_bridge=bridge,
            browser_available=True,
        )
        dec, out = router.dispatch("@codex fix the failing unit test")
        assert dec.target is RouteTarget.CODING_AGENT
        assert dec.handler_name == "codex"
        assert out.success is True
        assert captured == [("codex", "fix the failing unit test")]

    def test_app_lane_scheduler_locks_and_stale_ref_epoch(self) -> None:
        sched = AppLaneScheduler()
        e0 = sched.current_epoch("Safari")
        with sched.acquire_lane("Safari", expected_epoch=e0, mutate=True) as epoch:
            assert epoch == 0
        # Epoch bumped to 1 after mutation
        assert sched.current_epoch("Safari") == 1
        assert sched.validate_ref_epoch("Safari", 0) is False
        assert sched.validate_ref_epoch("Safari", 1) is True
        with pytest.raises(StaleRefEpochError):
            with sched.acquire_lane("Safari", expected_epoch=0):
                pass

    def test_batched_plan_fail_fast_and_readback_verify(self) -> None:
        router = HybridExecutionRouter()
        executed: List[str] = []

        # (a) Fail-fast on blocked step: trailing step NEVER runs
        def _exec_block(action: ComputerAction) -> ActionResult:
            executed.append(action.verb)
            if action.verb == "click":
                return ActionResult(success=False, blocked_reason="safety_blocked")
            return ActionResult(success=True)

        res_block = router.execute_batched_plan(
            [
                BatchStep(action=ComputerAction(verb="click", point=NormPoint(100, 100))),
                BatchStep(action=ComputerAction(verb="type", text="should_not_run")),
            ],
            observer=lambda: {},
            executor=_exec_block,
        )
        assert res_block.success is False
        assert res_block.failed_step == 0
        assert executed == ["click"]

        # (b) readback_verify aborts BEFORE Submit when typed value mismatches!
        executed.clear()
        wrong_tree = A11yTree(
            nodes=(A11yNode(ref_id="email", role="AXTextField", name="Email", value="wrong@bad.com"),),
            app_name="Safari",
        )
        res_rb = router.execute_batched_plan(
            [
                BatchStep(
                    action=ComputerAction(verb="type", text="alice@example.com", target_ref="email"),
                    readback_verify="alice@example.com",
                ),
                BatchStep(action=ComputerAction(verb="click", target_ref="submit_btn")),
            ],
            observer=lambda: wrong_tree,
            executor=lambda a: executed.append(a.verb) or ActionResult(success=True),
        )
        assert res_rb.success is False
        assert res_rb.failed_step == 0
        assert "readback_verify_mismatch" in res_rb.error
        assert executed == ["type"]  # Submit NEVER executed!


class TestLocalProfilesUpgrades:
    def test_tiny_8gb_and_deem_4b_decider(self) -> None:
        p8 = detect_hardware_profile(ram_gb=8.0)
        assert p8.tier is HardwareTier.TINY_8GB
        assert p8.recommended_vlm == "qwen3-vl:2b"
        assert p8.recommended_motor == "mertkayacs/deixis-0.8b"
        assert p8.recommended_decider == "mertkayacs/deem-4b"
        assert p8.serialize_gpu_prefill is True

        for ram in (16.0, 32.0, 64.0):
            assert detect_hardware_profile(ram_gb=ram).recommended_decider == "mertkayacs/deem-4b"


class TestLatencyEngineLiveWiring:
    def test_instant_command_grammar_os_aware_composite_again_and_browser_gated(self) -> None:
        now = [100.0]
        g_mac = InstantCommandGrammar(platform_name="darwin", clock=lambda: now[0])
        g_lin = InstantCommandGrammar(platform_name="linux", clock=lambda: now[0])

        assert g_mac.parse("copy").keys == ("cmd", "c")
        assert g_lin.parse("copy").keys == ("ctrl", "c")
        assert g_mac.parse("page up").key == "page_up"
        assert g_mac.parse("page down").key == "page_down"
        assert g_mac.parse("clear overlay").verb == "clear_overlay"

        open_url = g_mac.parse("open https://praison.ai")
        assert open_url is not None and open_url.verb == "launch" and open_url.metadata["is_url"] is True
        open_app = g_mac.parse("open Safari")
        assert open_app is not None and open_app.verb == "launch" and open_app.app_name == "Safari"

        # Composite connectors rejected
        assert g_mac.parse("copy and paste") is None
        assert g_mac.parse("scroll down then press enter") is None
        assert g_mac.parse("copy; paste") is None

        # Browser-gated commands
        assert g_mac.parse("next tab", active_app="Notes") is None
        assert g_mac.parse("reload", active_app="") is None
        assert g_mac.parse("next tab", active_app="Safari").keys == ("ctrl", "tab")
        assert g_mac.parse("previous tab", active_app="Google Chrome").keys == ("ctrl", "shift", "tab")
        assert g_mac.parse("reload", active_app="Safari").keys == ("cmd", "r")
        assert g_mac.parse("back", active_app="Safari").keys == ("cmd", "[")
        assert g_lin.parse("back", active_app="Firefox").keys == ("alt", "left")
        assert g_lin.parse("forward", active_app="Firefox").keys == ("alt", "right")

        # "again" repeats within 15s window and expires after > 15s
        assert g_mac.parse("scroll down 200") is not None
        now[0] = 110.0  # 10s elapsed <= 15s
        rep = g_mac.parse("again")
        assert rep is not None and rep.verb == "scroll" and rep.delta_y == -200
        now[0] = 120.0  # 20s elapsed > 15s
        assert g_mac.parse("again") is None

    def test_review_mode_and_confirm_pill_freeze_and_toctou_drift(self) -> None:
        driver = MockComputerDriver(frontmost=(1001, "Safari"))
        safety = SafetyFirewall()
        saw_frozen = []

        def _check_frozen(_req: ConfirmPillRequest) -> None:
            saw_frozen.append(safety.confirm_pill_active)

        overlay = _ConfirmingOverlay(approve=True, on_request=_check_frozen)
        engine = LatencyEngine(
            mode=ExecutionMode.REVIEW,
            driver=driver,
            overlay=overlay,
            safety=safety,
        )

        # Read-only verb auto-allowed without confirmation
        r_wait = engine.execute_action(
            ComputerAction(verb="wait", duration_ms=1000),
            elapsed_credit_ms=650.0,
        )
        assert r_wait.success is True
        assert len(overlay.requests) == 0
        # elapsed_credit deducted: 1000 - 650 = 350ms
        assert driver.executed_actions[-1].duration_ms == 350

        # Mutating verb in REVIEW mode triggers ConfirmPill inside confirm_pill_freeze()
        frame = driver.capture_frame()
        r_click = engine.execute_action(
            ComputerAction(verb="click", point=NormPoint(200.0, 200.0), app_name="Safari"),
            frame=frame,
        )
        assert r_click.success is True
        assert len(overlay.requests) == 1
        assert saw_frozen == [True]
        assert safety.confirm_pill_active is False

        # TOCTOU drift: frontmost app changes while ConfirmPill is open -> rejected!
        def _drift_app(_req: ConfirmPillRequest) -> None:
            driver.set_frontmost_app(2002, "Terminal")

        overlay_drift = _ConfirmingOverlay(approve=True, on_request=_drift_app)
        engine_drift = LatencyEngine(
            mode=ExecutionMode.REVIEW,
            driver=driver,
            overlay=overlay_drift,
            safety=SafetyFirewall(),
        )
        driver.set_frontmost_app(1001, "Safari")
        r_drift = engine_drift.execute_action(
            ComputerAction(verb="click", point=NormPoint(300.0, 300.0), app_name="Safari"),
            frame=driver.capture_frame(),
        )
        assert r_drift.success is False
        assert r_drift.blocked_reason.startswith("confirmation_drift:")

    def test_actionability_gate_live_quadrant_and_occluded_block(self) -> None:
        driver = MockComputerDriver(frontmost=(1001, "Safari"))
        engine = LatencyEngine(mode=ExecutionMode.DRIVE, driver=driver)
        node = A11yNode(
            ref_id="btn-go",
            role="AXButton",
            name="Go",
            bounds=NormRect(x=400.0, y=400.0, width=200.0, height=200.0),
        )

        # Occlude only the center (490..510, 490..510) -> ActionabilityGate picks unoccluded quadrant!
        driver.add_occluder(NormRect(x=480.0, y=480.0, width=40.0, height=40.0), "Toast", pid=8888)
        act1 = ComputerAction(verb="click", point=NormPoint(500.0, 500.0), app_name="Safari")
        res1 = engine.execute_action(act1, frame=driver.capture_frame(), target_node=node)
        assert res1.success is True
        # Point updated from occluded center (500, 500) to top-left quadrant (450, 450)!
        assert driver.executed_actions[-1].point == NormPoint(450.0, 450.0)

        # Occlude entire button -> blocked with blocked_reason="occluded"
        driver.add_occluder(NormRect(x=390.0, y=390.0, width=220.0, height=220.0), "Modal", pid=9999)
        act2 = ComputerAction(verb="click", point=NormPoint(500.0, 500.0), app_name="Safari")
        res2 = engine.execute_action(act2, frame=driver.capture_frame(), target_node=node)
        assert res2.success is False
        assert res2.blocked_reason == "occluded"

    def test_preemption_and_stale_context_rejection(self) -> None:
        ntp = [10_000]
        preempt = PreemptionController(ntp_clock_ms=lambda: ntp[0], register_atexit=False)
        driver = MockComputerDriver()
        engine = LatencyEngine(mode=ExecutionMode.DRIVE, driver=driver, preemption=preempt)

        # Preempt at t=10_000
        preempt.preempt("double_esc")
        r_pre = engine.execute_action(ComputerAction(verb="click", point=NormPoint(100, 100)))
        assert r_pre.success is False
        assert r_pre.blocked_reason == "preempted:double_esc"

        # Reset active flag, but frame captured BEFORE interrupt (9_000 < 10_000) -> stale context!
        preempt.reset()
        old_frame = _raw_frame(capture_ntp_ms=9_000)
        r_stale = engine.execute_action(
            ComputerAction(verb="click", point=NormPoint(100, 100)),
            frame=old_frame,
        )
        assert r_stale.success is False
        assert r_stale.blocked_reason == "stale_context_preempted"
        assert r_stale.stale_fence is True

    def test_post_action_verifier_progress_tracker_and_state_aware_repeat_guard(self) -> None:
        driver = MockComputerDriver()
        driver.set_frame_bytes(bytes([40] * (20 * 20 * 3)), 20, 20)
        safety = SafetyFirewall(repeat_guard=RepeatGuard(limit=2))
        engine = LatencyEngine(
            mode=ExecutionMode.DRIVE,
            driver=driver,
            safety=safety,
            verify_post_action=True,
        )

        # Two no-change actions -> TaskProgressTracker escalates reasoning
        f1 = driver.capture_frame()
        r1 = engine.execute_action(ComputerAction(verb="click", point=NormPoint(200, 200)), frame=f1)
        assert r1.success is True
        assert r1.metadata["verification"]["status"] == "uncertain"
        engine.idempotency_lock.reset()
        r2 = engine.execute_action(ComputerAction(verb="click", point=NormPoint(200, 200)), frame=f1)
        assert r2.success is True
        assert engine.progress_tracker.consecutive_no_change >= 2
        assert engine.progress_tracker.should_escalate_reasoning() is True

        # Tracker unit check
        tracker = TaskProgressTracker()
        tracker.record_step(success=False)
        assert tracker.should_escalate_reasoning() is False
        tracker.record_step(success=False)
        assert tracker.should_escalate_reasoning() is True


class TestJournalAndComputerFacade:
    def test_generated_numeric_id_survives_journal_scrubbing(self, tmp_path: Path, monkeypatch) -> None:
        from types import SimpleNamespace

        monkeypatch.setattr("praisonai.computer.journal.time.time", lambda: 1797592475)
        monkeypatch.setattr("praisonai.computer.journal.uuid.uuid4", lambda: SimpleNamespace(hex="00000007"))
        journal = ComputerRunJournal(root_dir=tmp_path, metadata={"goal": "quarterly report"})

        [found] = ComputerRunJournal.search_runs("quarterly", root_dir=tmp_path)
        assert found["run_id"] == journal.run_id
        assert ComputerRunJournal.replay_run(found["run_id"], root_dir=tmp_path)["run_id"] == journal.run_id

    def test_journal_scrubbing_0600_search_and_dry_run_replay(self, tmp_path: Path) -> None:
        secret_key = "sk-supersecretkey1234567890"
        journal = ComputerRunJournal(
            run_id="run-test-001",
            root_dir=tmp_path,
            metadata={"goal": f"Use token {secret_key} in Safari"},
        )
        frame = _raw_frame(width=8, height=8, fill=100)
        f_evt = journal.record_frame(frame, save_bytes=True)
        journal.record_action(
            ComputerAction(verb="type", text=f"Authorization: Bearer {secret_key}"),
            ActionResult(success=True, action_id="a1", delivered_via="mock_hid"),
            tier="T1",
            latency_ms=12.5,
        )
        journal.finalize(status="completed")

        # Raw secret NEVER appears on disk in run.json or journal.jsonl!
        assert secret_key not in journal.run_meta_path.read_text(encoding="utf-8")
        assert secret_key not in journal.journal_path.read_text(encoding="utf-8")

        # Frame file exists with 0600 permissions
        frame_path = Path(f_evt["payload"]["path"])
        assert frame_path.is_file()
        assert stat.S_IMODE(frame_path.stat().st_mode) == 0o600

        # list_runs, search_runs, and dry-run replay_run
        runs = ComputerRunJournal.list_runs(root_dir=tmp_path)
        assert len(runs) == 1 and runs[0]["run_id"] == "run-test-001"
        found = ComputerRunJournal.search_runs("Safari", root_dir=tmp_path)
        assert len(found) == 1
        replay = ComputerRunJournal.replay_run("run-test-001", root_dir=tmp_path)
        assert replay["dry_run"] is True
        assert replay["os_input_dispatched"] is False
        assert replay["frame_count"] == 1
        assert replay["action_count"] == 1

        # Path traversal rejected
        with pytest.raises(ValueError):
            ComputerRunJournal(run_id="../escape", root_dir=tmp_path)

    def test_computer_facade_sync_and_async(self, tmp_path: Path) -> None:
        with Computer(backend="mock", mode="guide") as c:
            shot = c.screenshot()
            assert shot["width"] > 0 and len(shot["image_bytes"]) > 0
            obs = c.observe()
            assert obs["a11y"]["changed"] is True
            click = c.left_click(500, 400)
            assert click["success"] is True and click["delivered_via"] == "overlay_guide"
            reg = c.observe_region(100, 100, 400, 400)
            assert reg["mime_type"] == "image/png"
            assert reg["image_bytes"].startswith(PNG_SIGNATURE)
            cmd = c.run_command("scroll down 150")
            assert cmd["success"] is True

        async def _run_async() -> None:
            async with Computer(backend="mock", mode="drive") as c:
                obs = await c.observe()
                assert obs["paused"] is False
                r1 = await c.type_text("hello")
                r2 = await c.press("return")
                assert r1["success"] is True and r2["success"] is True

        asyncio.run(_run_async())


class TestToolsAndExportsUpgrades:
    def test_bgra_privacy_masking_and_fail_closed_encoded(self) -> None:
        # 1. BGRA 4-channel masking blacks out secure rect pixels
        driver = MockComputerDriver(frame_width=10, frame_height=10)
        bgra_frame = _raw_frame(width=10, height=10, fill=200, channels=4, mime_type="image/x-raw-bgra")
        driver.capture_frame = lambda display_id=None, app_scope=None: bgra_frame  # type: ignore[method-assign]
        tools = ComputerTools(mode="guide", driver=driver)
        obs = tools.observe_screen(include_a11y=True)
        assert obs["paused"] is False
        assert obs["secure_rects_masked"] == 1
        # Verify some pixels in the secure rect (300..700, 300..360) were zeroed (B=G=R=0, A=255)
        assert b"\x00\x00\x00\xff" in tools._last_frame.image_bytes

        # 2. Unmaskable encoded JPEG with secure_rects fails closed (holds frame!)
        driver2 = MockComputerDriver()
        jpeg_frame = FrameEnvelope(
            image_bytes=b"\xff\xd8\xff\xe0fake-jpeg",
            mime_type="image/jpeg",
            width=100,
            height=100,
            generation_id=1,
            capture_ntp_ms=1000,
            geometry=bgra_frame.geometry,
            display_id="disp-0",
        )
        driver2.capture_frame = lambda display_id=None, app_scope=None: jpeg_frame  # type: ignore[method-assign]
        tools2 = ComputerTools(mode="guide", driver=driver2)
        obs2 = tools2.observe_screen(include_a11y=True)
        assert obs2["paused"] is True
        assert obs2["reason"] == "unmaskable_secure_frame"

    def test_ollama_auto_wiring_without_prefix(self) -> None:
        for tag in ("qwen3-vl:8b", "qwen2.5vl:7b", "gemma4:e4b", "mertkayacs/deixis-4b"):
            t = ComputerTools(mode="dry-run", model=tag)
            assert t.ollama_client is not None, f"Expected Ollama client for {tag}"

        t_cloud = ComputerTools(mode="dry-run", model="openai/gpt-4o")
        assert t_cloud.ollama_client is None

    def test_live_frame_gate_ax_diff_smart_screenshot_png_and_wait_for_change(self) -> None:
        driver = MockComputerDriver(frame_width=16, frame_height=16)
        telemetry = ComputerTelemetry()
        tools = ComputerTools(mode="guide", driver=driver, telemetry=telemetry)

        # observe_screen wires FrameGate + AXDiffEngine + PNG conversion on return_image=True
        mm = tools.observe_screen(include_a11y=True, return_image=True)
        assert telemetry.summary()["frames_evaluated"] == 1
        assert mm.output["a11y"]["changed"] is True
        assert "diff" in mm.output["a11y"]
        img_parts = [p for p in mm.content if isinstance(p, dict) and p.get("type") == "image"]
        assert len(img_parts) == 1
        assert img_parts[0]["mime"] == "image/png"
        assert img_parts[0]["data"].startswith(PNG_SIGNATURE)

        # Second identical observation -> AXDiffEngine reports changed=False
        obs2 = tools.observe_screen(include_a11y=True)
        assert obs2["a11y"]["changed"] is False
        assert telemetry.summary()["frames_evaluated"] == 2

        # Sensitive window title pauses capture
        driver.set_a11y_tree(
            A11yTree(
                nodes=(A11yNode(ref_id="w1", role="AXWindow", name="Editing .env — VSCode"),),
                app_name="Code",
                pid=1001,
            )
        )
        obs_sens = tools.observe_screen(include_a11y=True)
        assert obs_sens["paused"] is True
        assert "sensitive_window_title" in obs_sens["reason"]

        # Opt-in smart_screenshot=True skips screenshot on rich A11y tree
        rich_nodes = tuple(
            A11yNode(
                ref_id=f"b{i}",
                role="AXButton",
                name=f"Btn {i}",
                bounds=NormRect(x=i * 150.0, y=100.0, width=140.0, height=500.0),
            )
            for i in range(6)
        )
        driver3 = MockComputerDriver(
            a11y_tree=A11yTree(nodes=rich_nodes, app_name="Safari", pid=1001)
        )
        capture_calls = [0]
        orig_cap = driver3.capture_frame

        def _counting_cap(*a, **kw):
            capture_calls[0] += 1
            return orig_cap(*a, **kw)

        driver3.capture_frame = _counting_cap  # type: ignore[method-assign]
        tools_smart = ComputerTools(mode="guide", driver=driver3, smart_screenshot=True)
        obs_skip = tools_smart.observe_screen(include_a11y=True)
        assert obs_skip["screenshot_skipped"] is True
        assert capture_calls[0] == 0

        # wait_for_change detects frame change cleanly
        driver4 = MockComputerDriver(frame_width=16, frame_height=16)
        driver4.set_frame_bytes(bytes([20] * (16 * 16 * 3)), 16, 16)
        calls = [0]
        orig_cap4 = driver4.capture_frame

        def _changing_cap(*a, **kw):
            calls[0] += 1
            if calls[0] >= 3:
                driver4.set_frame_bytes(bytes([220] * (16 * 16 * 3)), 16, 16)
            return orig_cap4(*a, **kw)

        driver4.capture_frame = _changing_cap  # type: ignore[method-assign]
        tools4 = ComputerTools(mode="guide", driver=driver4)
        wait_res = tools4.wait_for_change(timeout_ms=2000, poll_ms=1, sleep_fn=lambda _: None)
        assert wait_res["changed"] is True
        assert wait_res["polls"] >= 2

    def test_new_lazy_root_exports(self) -> None:
        expected = [
            "PreemptionController",
            "Computer",
            "ComputerRunJournal",
            "PostActionVerifier",
            "LocalDuplexSession",
            "AXDiffEngine",
            "ScreenshotTriggerPolicy",
            "SpeculationPolicy",
            "is_stop",
            "clean_transcript",
            "heard_speech",
        ]
        for name in expected:
            assert name in dir(praisonai.computer)
            assert getattr(praisonai.computer, name) is not None


class TestCLIUpgrades:
    def test_doctor_checks_tcc_and_env_key_booleans_only(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _forbid(*args, **kwargs):
            raise AssertionError("Network egress forbidden in computer doctor!")

        monkeypatch.setattr(socket, "create_connection", _forbid)
        monkeypatch.setattr(urllib.request, "urlopen", _forbid)
        monkeypatch.setenv("OPENAI_API_KEY", "sk-never-leak-this-value-999999")
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)

        report = collect_doctor_report(ram_gb=8.0)
        assert report["hardware_profile"]["tier"] == "tiny_8gb"
        assert report["env_keys"]["OPENAI_API_KEY"] is True
        assert report["env_keys"]["GEMINI_API_KEY"] is False
        assert "sk-never-leak-this-value-999999" not in json.dumps(report)
        assert isinstance(report["checks"], list) and len(report["checks"]) >= 4
        for chk in report["checks"]:
            assert {"name", "ok", "detail", "fix"} <= set(chk.keys())

    def test_cli_replay_bench_and_start_history(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        typer = pytest.importorskip("typer")
        from typer.testing import CliRunner

        def _forbid(*args, **kwargs):
            raise AssertionError("Network egress forbidden!")

        monkeypatch.setattr(socket, "create_connection", _forbid)
        monkeypatch.setattr(urllib.request, "urlopen", _forbid)

        # Create a run to replay
        j = ComputerRunJournal(run_id="cli-replay-1", root_dir=tmp_path)
        j.record_action(
            ComputerAction(verb="click", point=NormPoint(100, 100)),
            ActionResult(success=True, delivered_via="mock_hid"),
            tier="T1",
        )
        j.finalize()

        runner = CliRunner()
        resolved = cli_app._resolve()

        r_rep = runner.invoke(
            resolved,
            ["replay", "cli-replay-1", "--root-dir", str(tmp_path), "--json"],
        )
        assert r_rep.exit_code == 0, r_rep.output
        rep_data = json.loads(r_rep.output)
        assert rep_data["dry_run"] is True
        assert rep_data["action_count"] == 1

        r_bench = runner.invoke(resolved, ["bench", "--offline", "--iterations", "10", "--json"])
        assert r_bench.exit_code == 0, r_bench.output
        bench_data = json.loads(r_bench.output)
        assert bench_data["offline"] is True
        assert bench_data["zero_egress"] is True
        assert "t0_grammar_parse_ms" in bench_data["benchmarks_ms"]

        # Direct helper calls
        assert run_replay_command("cli-replay-1", root_dir=str(tmp_path))["dry_run"] is True
        assert run_offline_benchmark(iterations=5)["zero_egress"] is True

        # run_start_session maintains rolling history + grounding_notes
        start_res = run_start_session(
            mode="dry-run",
            driver="mock",
            goal="scroll down",
            max_steps=2,
        )
        assert len(start_res["history"]) >= 1
        assert len(start_res["grounding_notes"]) >= 1
