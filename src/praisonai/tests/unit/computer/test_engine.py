"""Deterministic unit tests for praisonai.computer.engine."""

from __future__ import annotations

import asyncio
import math
import sys
import threading
import time
from dataclasses import dataclass
from unittest.mock import patch
import pytest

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
from praisonai.computer.drivers import MockComputerDriver
from praisonai.computer.engine import (
    BatchStep,
    DeixisMotorAdapter,
    DexterWSAdapter,
    ExecutionMode,
    GPUInferenceSemaphore,
    HardwareTier,
    HybridExecutionRouter,
    IdempotencyLock,
    InstantCommandGrammar,
    LatencyEngine,
    MalformedDecision,
    RouteTarget,
    StreamDivergedError,
    StreamGuard,
    System1Decider,
    UITarsMotorAdapter,
    apply_local_quirk_guards,
    detect_hardware_profile,
    parse_uitars_action,
    rasterize_synthetic_cursor,
    smart_resize,
)
from praisonai.computer.engine.local_profiles import (
    _detect_windows_ram_gb,
    detect_ram_gb,
    reset_frozen_num_ctx_cache,
)
from praisonai.computer.geometry import DisplayFrameFence
from praisonai.computer.safety import SafetyFirewall
from praisonai.computer.telemetry import ComputerTelemetry


def _sample_frame(generation_id: int = 1, img: bytes = b"frame-a") -> FrameEnvelope:
    geom = DisplayGeometry(
        display_id="disp-1",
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
        image_bytes=img,
        mime_type="image/jpeg",
        width=1440,
        height=900,
        generation_id=generation_id,
        capture_ntp_ms=1000,
        geometry=geom,
        display_id="disp-1",
    )


class _RecordingOverlay:
    def __init__(self) -> None:
        self.annotations = []
        self.cleared = False

    def show_annotation(self, annotation) -> None:
        self.annotations.append(annotation)

    def show_cursor(self, point, label: str = "") -> None:
        pass

    def request_confirmation(self, request):
        raise NotImplementedError

    def clear(self, annotation_id=None) -> None:
        self.cleared = True

    def close(self) -> None:
        pass


class TestLocalProfilesAndQuirks:
    def test_hardware_tiers(self) -> None:
        p16 = detect_hardware_profile(ram_gb=16.0)
        p32 = detect_hardware_profile(ram_gb=32.0)
        p64 = detect_hardware_profile(ram_gb=64.0)
        assert p16.tier is HardwareTier.LEAN_16GB
        assert p16.serialize_gpu_prefill is True
        assert p32.tier is HardwareTier.BALANCED_32GB
        assert p32.serialize_gpu_prefill is True
        assert p64.tier is HardwareTier.FULL_48GB
        assert p64.serialize_gpu_prefill is False

    @pytest.mark.parametrize(
        ("gib", "expected_tier", "expected_vlm"),
        [
            (8, HardwareTier.TINY_8GB, "qwen3-vl:2b"),
            (16, HardwareTier.LEAN_16GB, "qwen3-vl:4b"),
            (32, HardwareTier.BALANCED_32GB, "qwen3-vl:8b"),
            (64, HardwareTier.FULL_48GB, "qwen3-vl:30b"),
        ],
    )
    def test_windows_ram_detection_tiers_deterministic(
        self,
        monkeypatch: pytest.MonkeyPatch,
        gib: int,
        expected_tier: HardwareTier,
        expected_vlm: str,
    ) -> None:
        import sys
        import praisonai.computer.engine.local_profiles as lp

        seen_dw_length = []

        class _FakeKernel32:
            def GlobalMemoryStatusEx(self, ptr) -> int:
                stat = ptr._obj
                seen_dw_length.append(stat.dwLength)
                stat.ullTotalPhys = gib * (1024 ** 3)
                return 1

        detected = _detect_windows_ram_gb(kernel32=_FakeKernel32())
        assert detected == float(gib)
        assert seen_dw_length == [64]

        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setattr(lp, "_detect_windows_ram_gb", lambda: detected)
        assert detect_ram_gb() == float(gib)
        profile = detect_hardware_profile()
        assert profile.ram_gb == float(gib)
        assert profile.tier is expected_tier
        assert profile.recommended_vlm == expected_vlm

    def test_windows_ram_detection_graceful_fallback(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import os
        import platform
        import sys
        import praisonai.computer.engine.local_profiles as lp

        class _FailingKernel32:
            def GlobalMemoryStatusEx(self, _ptr) -> int:
                raise OSError("GlobalMemoryStatusEx failed")

        class _ZeroKernel32:
            def GlobalMemoryStatusEx(self, _ptr) -> int:
                return 0

        assert _detect_windows_ram_gb(kernel32=_FailingKernel32()) is None
        assert _detect_windows_ram_gb(kernel32=_ZeroKernel32()) is None

        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setattr(lp, "_detect_windows_ram_gb", lambda: None)
        monkeypatch.delattr(os, "sysconf", raising=False)
        monkeypatch.setattr(platform, "system", lambda: "Windows")
        monkeypatch.setattr(os.path, "exists", lambda _p: False)
        assert detect_ram_gb() == 16.0

    def test_gpu_inference_semaphore_serializes_on_32gb(self) -> None:
        profile = detect_hardware_profile(ram_gb=32.0)
        sem = GPUInferenceSemaphore(profile)
        assert sem.max_concurrency == 1

        def worker() -> None:
            with sem:
                time.sleep(0.01)

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert sem.peak_active == 1
        assert sem.total_acquisitions == 4

    def test_gpu_inference_semaphore_async(self) -> None:
        sem = GPUInferenceSemaphore(detect_hardware_profile(ram_gb=16.0))

        async def run() -> None:
            async def job() -> None:
                async with sem:
                    await asyncio.sleep(0.005)

            await asyncio.gather(job(), job(), job())

        asyncio.run(run())
        assert sem.peak_active == 1
        assert sem.total_acquisitions == 3

    def test_quirk_guards_enforce_ollama_and_num_ctx_invariants(self) -> None:
        reset_frozen_num_ctx_cache()
        out = apply_local_quirk_guards(
            {"think": True, "num_ctx": 8192, "keep_alive": 0},
            engine="ollama",
            model="qwen2.5-vl:7b",
        )
        assert "think" not in out
        assert out["reasoning_effort"] == "none"
        assert "keep_alive" not in out
        assert out["num_ctx"] == 8192

        # Subsequent call with different num_ctx is pinned to frozen 8192
        out2 = apply_local_quirk_guards(
            {"num_ctx": 32768},
            engine="ollama",
            model="qwen2.5-vl:7b",
        )
        assert out2["num_ctx"] == 8192

        # Combining response_format + tools on Ollama raises ValueError
        with pytest.raises(ValueError, match="Cannot combine response_format/format with tools"):
            apply_local_quirk_guards(
                {"tools": [{"type": "function"}], "response_format": {"type": "json_object"}},
                engine="ollama",
                model="qwen2.5-vl:7b",
            )

        # mlx_lm drops unsupported json_schema
        mlx_out = apply_local_quirk_guards(
            {"response_format": {"type": "json_schema", "json_schema": {}}},
            engine="mlx_lm",
            model="qwen",
        )
        assert "response_format" not in mlx_out


class TestSystem1Decider:
    def test_calibrated_softmax_and_absent_symbol_fill(self) -> None:
        decider = System1Decider(
            legal_symbols=["yes", "no", "confirm"],
            temperatures={"risk": 2.0},
        )
        # Only 'yes' and 'no' appear in top_logprobs; 'confirm' absent -> min - 1.0 = -3.0
        raw = {"yes": -0.2, "no": -2.0, "garbage": -0.01}
        res = decider.decide_from_logprobs(raw, field_name="risk")
        assert res.symbol == "yes"
        assert res.fail_closed is False
        assert set(res.probs.keys()) == {"yes", "no", "confirm"}
        assert math.isclose(sum(res.probs.values()), 1.0, rel_tol=1e-6)
        # Verify exact temperature scaling with absent fill = -2.0 - 1.0 = -3.0
        logits = {"yes": -0.2 / 2.0, "no": -2.0 / 2.0, "confirm": -3.0 / 2.0}
        exps = {k: math.exp(v) for k, v in logits.items()}
        expected_yes = exps["yes"] / sum(exps.values())
        assert math.isclose(res.probs["yes"], expected_yes, rel_tol=1e-6)

    def test_fail_closed_on_missing_logprobs_or_illegal_symbol(self) -> None:
        strict = System1Decider(["allow", "deny"], raise_on_malformed=True)
        with pytest.raises(MalformedDecision):
            strict.decide_from_logprobs({"choices": [{"message": {"content": "allow"}}]})
        with pytest.raises(MalformedDecision):
            strict.decide_from_logprobs({"token": "hack", "top_logprobs": {"allow": -0.1, "hack": -0.01}})
        with pytest.raises(MalformedDecision):
            strict.decide_from_logprobs({"other": -0.1})

        flagging = System1Decider(["allow", "deny"], raise_on_malformed=False)
        res = flagging.decide_from_logprobs({})
        assert res.fail_closed is True


class TestMotorAdapters:
    def test_deixis_native_not_found_and_grounding(self) -> None:
        frame = _sample_frame()
        adapter = DeixisMotorAdapter()
        assert adapter.parse_response("not_found", frame).found is False
        assert adapter.parse_response({"found": False}, frame).found is False
        assert adapter.parse_response({"status": "not_found"}, frame).found is False

        pred = adapter.parse_response({"bbox": [100, 200, 300, 400], "confidence": 0.92}, frame)
        assert pred.found is True
        assert pred.point == NormPoint(x=200.0, y=300.0)
        assert pred.confidence == pytest.approx(0.92)

    def test_dexter_v106_packet_and_synthetic_cursor(self) -> None:
        frame = _sample_frame(generation_id=7)
        adapter = DexterWSAdapter()
        adapter.mark_warm("sess-42")
        env = adapter.build_frame_envelope(frame, "click Save", cursor=NormPoint(500.0, 500.0))
        assert env["v"] == 106
        assert env["warm"] is True
        assert env["seq"] == 1
        assert env["cursor"]["x_px"] == 720
        assert env["cursor"]["y_px"] == 450

        pkt = adapter.encode_frame_packet(frame, "click Save")
        assert isinstance(pkt, bytes) and len(pkt) > 20

        rgba = bytes([0] * (32 * 32 * 4))
        stamped = rasterize_synthetic_cursor(32, 32, NormPoint(500.0, 500.0), radius_px=3, rgba_buffer=rgba)
        assert stamped["pixels_drawn"] > 0
        assert stamped["rgba_bytes"] != rgba

    def test_uitars_smart_resize_and_safe_ast_parse(self) -> None:
        h, w = smart_resize(900, 1440)
        assert h % 28 == 0 and w % 28 == 0

        act = parse_uitars_action("click(start_box='(420, 310)')")
        assert act.verb == "click"
        assert act.point == NormPoint(420.0, 310.0)

        drag = parse_uitars_action("drag(start_box='(10, 20)', end_box='(300, 400)')")
        assert drag.verb == "drag"
        assert drag.end_point == NormPoint(300.0, 400.0)

        # Must strictly reject code injection payloads (never eval!)
        for malicious in (
            "__import__('os').system('echo pwn')",
            "eval('1+1')",
            "click(start_box=__import__('os').getcwd())",
            "open('/etc/passwd')",
        ):
            with pytest.raises(ValueError):
                parse_uitars_action(malicious)


class TestStreamGuardAndIdempotency:
    def test_stream_guard_incremental_retry_and_divergence_abort(self) -> None:
        guard = StreamGuard(max_pending=16)
        assert guard.feed("click 100 200\n", attempt=0) == ["click 100 200"]
        assert guard.feed("type hel", attempt=0) == []

        # Attempt 1 replays exact committed prefix -> does NOT re-emit click 100 200!
        assert guard.feed("click 100 200\n", attempt=1) == []
        assert guard.feed("type hello\n", attempt=1) == ["type hello"]

        # Attempt 2 diverges from committed prefix -> raises StreamDivergedError immediately!
        with pytest.raises(StreamDivergedError):
            guard.feed("click 999 999\n", attempt=2)

    def test_idempotency_lock_blocks_duplicate_on_same_frame(self) -> None:
        lock = IdempotencyLock(settle_window_ms=200)
        act = ComputerAction(verb="click", point=NormPoint(100.0, 200.0))

        lock.begin_round("frame-1")
        assert lock.try_acquire(act, "frame-1") is True
        # Duplicate in current round -> blocked
        assert lock.try_acquire(act, "frame-1") is False

        # Rotate round with identical frame hash -> still blocked
        lock.end_round()
        assert lock.try_acquire(act, "frame-1") is False

        # New frame hash -> allowed!
        assert lock.try_acquire(act, "frame-2") is True


class TestLatencyEngineAndRouter:
    def test_instant_command_grammar_t0(self) -> None:
        g = InstantCommandGrammar()
        expected_mod = "cmd" if sys.platform == "darwin" else "ctrl"
        assert g.parse("scroll down").verb == "scroll"
        assert g.parse("scroll down").delta_y < 0
        assert g.parse("scroll up").delta_y > 0
        assert g.parse("press enter").key == "return"
        assert g.parse("copy").keys == (expected_mod, "c")
        assert g.parse("paste").keys == (expected_mod, "v")
        assert InstantCommandGrammar(platform_name="darwin").parse("copy").keys == ("cmd", "c")
        assert InstantCommandGrammar(platform_name="linux").parse("copy").keys == ("ctrl", "c")
        assert g.parse("stop").verb == "stop"
        assert g.parse("pause").verb == "wait"
        assert g.parse("open quarterly report and summarize") is None

    def test_instant_command_grammar_launch_normalization_and_compound_guard(self) -> None:
        g = InstantCommandGrammar(platform_name="darwin")

        expected_launches = [
            ("Open my terminal.", "Terminal"),
            ("please open the terminal", "Terminal"),
            ("can you open my terminal?", "Terminal"),
            ("could you open terminal", "Terminal"),
            ("open up my terminal!", "Terminal"),
            ("open safari", "Safari"),
            ("open chrome", "Google Chrome"),
            ("please open my google chrome.", "Google Chrome"),
            ("open finder", "Finder"),
            ("open notes", "Notes"),
            ("open slack", "Slack"),
            ("open vs code", "Visual Studio Code"),
            ("open vscode", "Visual Studio Code"),
            ("open visual studio code", "Visual Studio Code"),
            ("open code", "Visual Studio Code"),
            ("open settings", "System Settings"),
            ("open system settings", "System Settings"),
            ("open calculator", "Calculator"),
            ("open calendar", "Calendar"),
            ("open messages", "Messages"),
            ("open mail", "Mail"),
            ("open spotify", "Spotify"),
            ("open iterm", "iTerm"),
            ("open iterm2", "iTerm"),
            ("open firefox", "Firefox"),
            ("open brave", "Brave Browser"),
            ("open arc", "Arc"),
            ("open xcode", "Xcode"),
            ("open zoom", "zoom.us"),
            ("open notion", "Notion"),
            ("open discord", "Discord"),
            ("open my Figma.", "Figma"),
        ]
        for utterance, expected_app in expected_launches:
            action = g.parse(utterance)
            assert action is not None, f"expected T0 launch for {utterance!r}"
            assert action.verb == "launch", utterance
            assert action.app_name == expected_app, f"{utterance!r} -> {action.app_name!r}"
            assert action.text == expected_app, f"{utterance!r} -> {action.text!r}"
            assert action.metadata.get("tier") == "T0"
            assert action.metadata.get("is_url") is False

        # Platform-aware aliases: "settings" -> "Settings" on Windows/Linux (not "System Settings")
        for non_mac_plat in ("linux", "win32", "Windows"):
            g_other = InstantCommandGrammar(platform_name=non_mac_plat)
            act_set = g_other.parse("open settings")
            assert act_set is not None and act_set.app_name == "Settings"
            act_zoom = g_other.parse("open zoom")
            assert act_zoom is not None and act_zoom.app_name == "Zoom"

        # URLs still parse cleanly as URL launch targets (even with '-to-' in path)
        url_action = g.parse("open https://example.com/how-to-start")
        assert url_action is not None
        assert url_action.verb == "launch"
        assert url_action.app_name == ""
        assert url_action.text == "https://example.com/how-to-start"
        assert url_action.metadata.get("is_url") is True

        # Non-app / folder / unknown nouns must NEVER hijack Tier-0 launch
        for non_app in (
            "open Downloads",
            "open Downloads Folder",
            "open my email",
            "open inbox",
            "open desktop",
            "open documents",
            "open folder",
            "open file",
            "open my budget spreadsheet",
            "open UnknownAppThatIsNotInstalledXYZ",
        ):
            assert g.parse(non_app) is None, f"must not hijack non-app utterance: {non_app!r}"

        # Verified locally installed macOS .app bundle resolves on Darwin (including case-insensitive stem)
        class _FakeEntry:
            def __init__(self, name: str, is_dir_val: bool = True) -> None:
                self.name = name
                self._is_dir = is_dir_val

            def is_dir(self) -> bool:
                return self._is_dir

        class _FakeScandir:
            def __init__(self, entries) -> None:
                self._entries = entries

            def __enter__(self):
                return iter(self._entries)

            def __exit__(self, *args) -> None:
                return None

        with (
            patch("os.path.isdir", side_effect=lambda p: p == "/Applications/Warp.app"),
            patch(
                "os.scandir",
                side_effect=lambda d: _FakeScandir([_FakeEntry("Obsidian.app")])
                if d == "/Applications"
                else _FakeScandir([]),
            ),
        ):
            act_direct = g.parse("open Warp")
            assert act_direct is not None and act_direct.app_name == "Warp"
            act_ci = g.parse("open obsidian")
            assert act_ci is not None and act_ci.app_name == "Obsidian"
            # Non-mac platforms do not probe macOS /Applications
            assert InstantCommandGrammar(platform_name="linux").parse("open Warp") is None

        # Compound instructions must NEVER be hijacked by T0 launch
        for compound in (
            "open chrome and search for cats",
            "open terminal and run pytest",
            "open chrome and go to github.com",
            "please open safari and navigate to news",
            "open terminal then run ls",
            "open safari to github.com",
            "open terminal to check logs",
            "open settings click privacy",
            "open notes type hello",
            "open the",
            "open up",
        ):
            assert g.parse(compound) is None, f"must not hijack compound utterance: {compound!r}"

    def test_dry_run_and_guide_never_dispatch_os_input(self) -> None:
        driver = MockComputerDriver()
        overlay = _RecordingOverlay()
        frame = _sample_frame(generation_id=1)

        dry = LatencyEngine(mode=ExecutionMode.DRY_RUN, driver=driver, overlay=overlay)
        r_dry = dry.run_instruction("scroll down", frame=frame)
        assert r_dry.success is True
        assert r_dry.delivered_via == "dry_run"
        assert driver.executed_actions == []

        guide = LatencyEngine(mode=ExecutionMode.GUIDE, driver=driver, overlay=overlay)
        r_guide = guide.run_instruction("scroll down", frame=frame)
        assert r_guide.success is True
        assert r_guide.delivered_via == "overlay_guide"
        assert driver.executed_actions == []
        assert len(overlay.annotations) == 1

    def test_drive_and_background_modes_with_fence_safety_and_telemetry(self) -> None:
        fence = DisplayFrameFence(initial=5)
        driver = MockComputerDriver(fence=fence)
        safety = SafetyFirewall()
        telemetry = ComputerTelemetry()
        frame_fresh = _sample_frame(generation_id=5, img=b"f5")
        frame_stale = _sample_frame(generation_id=3, img=b"f3")

        engine = LatencyEngine(
            mode=ExecutionMode.DRIVE,
            driver=driver,
            safety=safety,
            frame_fence=fence,
            telemetry=telemetry,
        )

        # Stale generation rejected before dispatch
        res_stale = engine.execute_action(
            ComputerAction(verb="click", point=NormPoint(100.0, 100.0), generation_id=3),
            frame=frame_stale,
        )
        assert res_stale.success is False
        assert res_stale.stale_fence is True
        assert driver.executed_actions == []

        # Fresh T1 A11y resolution dispatches in DRIVE mode
        tree = A11yTree(
            nodes=(
                A11yNode(
                    ref_id="@save",
                    role="AXButton",
                    name="Save",
                    bounds=NormRect(100.0, 200.0, 80.0, 40.0),
                ),
            ),
            app_name="Notes",
        )
        res_ok = engine.run_instruction("click Save", frame=frame_fresh, a11y_tree=tree)
        assert res_ok.success is True
        assert len(driver.executed_actions) == 1
        assert telemetry.summary()["ttfa_ms"]["count"] >= 2

        # BACKGROUND mode tags action metadata with background=True
        bg = LatencyEngine(mode=ExecutionMode.BACKGROUND, driver=driver)
        res_bg = bg.run_instruction("press enter", frame=frame_fresh)
        assert res_bg.success is True
        assert driver.executed_actions[-1].metadata.get("background") is True

    def test_hybrid_router_priority_and_batched_wait_predicates(self) -> None:
        engine = LatencyEngine(mode=ExecutionMode.DRY_RUN)
        router = HybridExecutionRouter(
            latency_engine=engine,
            native_tools={"read_file": lambda path="": f"contents:{path}"},
            mcp_tools={"slack_post": lambda msg="": f"posted:{msg}"},
            browser_handler=lambda task, **kw: f"cdp:{task}",
            browser_available=True,
        )

        # Priority: NATIVE_TOOL > MCP > BROWSER_CDP > DESKTOP_GUI
        assert router.route("read_file", tool_name="read_file").target is RouteTarget.NATIVE_TOOL
        assert router.route("slack_post", tool_name="slack_post").target is RouteTarget.MCP
        assert router.route("navigate to https://example.com").target is RouteTarget.BROWSER_CDP
        assert router.route("scroll down").target is RouteTarget.DESKTOP_GUI

        # Batched plan with local wait predicates (0 cloud calls per click)
        ticks = [0]

        def observer():
            ticks[0] += 1
            return {"ready_step": ticks[0]}

        steps = [
            BatchStep(
                action=ComputerAction(verb="click", point=NormPoint(100.0, 100.0)),
                wait_predicate=lambda obs: obs["ready_step"] >= 2,
                timeout_s=1.0,
                poll_interval_s=0.0,
            ),
            BatchStep(
                action=ComputerAction(verb="type", text="hello"),
                wait_predicate=lambda obs: obs["ready_step"] >= 3,
                timeout_s=1.0,
                poll_interval_s=0.0,
            ),
        ]
        batch = router.execute_batched_plan(steps, observer, sleep_fn=lambda _: None)
        assert batch.success is True
        assert batch.completed_steps == 2

        # Predicate timeout fails cleanly at the timed-out step
        fake_now = [0.0]

        def fake_clock() -> float:
            fake_now[0] += 0.5
            return fake_now[0]

        timeout_batch = router.execute_batched_plan(
            [
                BatchStep(
                    action=ComputerAction(verb="wait", duration_ms=10),
                    wait_predicate=lambda _: False,
                    timeout_s=1.0,
                    poll_interval_s=0.0,
                )
            ],
            lambda: {},
            sleep_fn=lambda _: None,
            clock=fake_clock,
        )
        assert timeout_batch.success is False
        assert timeout_batch.failed_step == 0
        assert "timed out" in timeout_batch.error

    def test_latency_engine_rechecks_preemption_after_confirm_and_before_dispatch(self) -> None:
        from praisonai.computer.preemption import PreemptionController

        driver = MockComputerDriver(frontmost=(1001, "Safari"))
        preempt = PreemptionController(
            release_modifiers=driver.release_all_modifiers,
            register_atexit=False,
        )

        class _PreemptDuringConfirmOverlay(_RecordingOverlay):
            def request_confirmation(self, request: ConfirmPillRequest) -> ConfirmPillResult:
                # Simulate session stop / human preemption firing right before approval returns.
                preempt.preempt("session_stopped")
                return ConfirmPillResult(
                    request_id=request.request_id,
                    approved=True,
                    physical_verified=True,
                )

        engine = LatencyEngine(
            mode=ExecutionMode.REVIEW,
            driver=driver,
            overlay=_PreemptDuringConfirmOverlay(),
            preemption=preempt,
        )
        res = engine.execute_action(
            ComputerAction(verb="click", point=NormPoint(200.0, 200.0), app_name="Safari"),
            frame=driver.capture_frame(),
        )
        assert res.success is False
        assert res.blocked_reason == "preempted:session_stopped"
        assert driver.executed_actions == []

        # Pre-dispatch recheck catches preemption triggered after safety/actionability checks.
        preempt2 = PreemptionController(register_atexit=False)

        class _PreemptingIdempotency(IdempotencyLock):
            def try_acquire(self, action, frame_hash):
                preempt2.preempt("late_preempt")
                return super().try_acquire(action, frame_hash)

        engine2 = LatencyEngine(
            mode=ExecutionMode.DRIVE,
            driver=driver,
            preemption=preempt2,
            idempotency_lock=_PreemptingIdempotency(),
        )
        res2 = engine2.execute_action(
            ComputerAction(verb="click", point=NormPoint(250.0, 250.0), app_name="Safari"),
            frame=driver.capture_frame(),
        )
        assert res2.success is False
        assert res2.blocked_reason == "preempted:late_preempt"
        assert driver.executed_actions == []


class TestCodingAgentBridgeRegistryAndAsync:
    def test_alias_mapping_and_async_execute_sync_and_inside_running_loop(self) -> None:
        from praisonai.computer.engine.coding_bridge import CodingAgentBridge

        assert CodingAgentBridge.resolve_registry_backend_id("claude") == "claude-code"
        assert CodingAgentBridge.resolve_registry_backend_id("praisonai-code") == "claude-code"
        assert CodingAgentBridge.resolve_registry_backend_id("codex") == "codex-cli"
        assert CodingAgentBridge.resolve_registry_backend_id("gemini") == "gemini-cli"
        assert CodingAgentBridge.resolve_registry_backend_id("grok") == "grok-cli"

        @dataclass
        class _FakeCliResult:
            content: str
            error: str | None = None
            metadata: dict = None  # type: ignore[assignment]

            def __post_init__(self) -> None:
                if self.metadata is None:
                    self.metadata = {}

        resolved_ids: list[str] = []

        class _FakeAsyncBackend:
            async def execute(self, prompt: str, **kwargs):
                await asyncio.sleep(0)
                if "fail" in prompt:
                    return _FakeCliResult(content="", error="cli exited 1", metadata={"return_code": 1})
                return _FakeCliResult(content=f"REAL_OUTPUT:{prompt}", metadata={"return_code": 0})

        def _fake_resolve(backend_id: str):
            resolved_ids.append(backend_id)
            return _FakeAsyncBackend()

        bridge = CodingAgentBridge(default_backend="claude")
        with patch("praisonai_code.cli_backends.resolve_cli_backend", side_effect=_fake_resolve):
            # 1. Outside event loop: maps "claude" -> "claude-code" and awaits coroutine
            res = bridge.execute("@claude refactor parser")
            assert res.success is True
            assert res.output == "REAL_OUTPUT:refactor parser"
            assert "<coroutine" not in res.output
            assert res.metadata["backend_id"] == "claude-code"
            assert resolved_ids[-1] == "claude-code"

            # 2. Maps "codex" -> "codex-cli" and "gemini" -> "gemini-cli"
            res_codex = bridge.execute("@codex fix tests")
            assert res_codex.success is True
            assert res_codex.metadata["backend_id"] == "codex-cli"
            res_gem = bridge.execute("@gemini explain diff")
            assert res_gem.success is True
            assert res_gem.metadata["backend_id"] == "gemini-cli"

            # 3. Error / non-zero return_code propagates cleanly
            res_err = bridge.execute("@claude fail now")
            assert res_err.success is False
            assert "cli exited 1" in res_err.error

            # 4. Inside an already running asyncio event loop: helper thread awaits cleanly
            async def _call_inside_loop():
                return bridge.execute("@praisonai-code run pytest")

            res_in_loop = asyncio.run(_call_inside_loop())
            assert res_in_loop.success is True
            assert res_in_loop.output == "REAL_OUTPUT:run pytest"
            assert res_in_loop.metadata["backend_id"] == "claude-code"
