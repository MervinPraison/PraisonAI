"""Deterministic unit tests for praisonai.computer.tools and lazy package exports."""

from __future__ import annotations

import praisonai.computer
from praisonai.computer.drivers import MockComputerDriver
from praisonai.computer.engine.latency import ExecutionMode
from praisonai.computer.tools import ComputerTools, computer_tools_from_config


class _FakeOverlay:
    def __init__(self) -> None:
        self.annotations = []
        self.clear_calls = 0

    def show_annotation(self, annotation) -> None:
        self.annotations.append(annotation)

    def show_cursor(self, point, label: str = "") -> None:
        pass

    def request_confirmation(self, request):
        raise NotImplementedError

    def clear(self, annotation_id=None) -> None:
        self.clear_calls += 1

    def close(self) -> None:
        pass


class TestComputerTools:
    def test_iterable_toolpack_and_guide_mode_never_dispatches_os_input(self) -> None:
        driver = MockComputerDriver()
        overlay = _FakeOverlay()
        tools = ComputerTools(
            mode="guide",
            driver=driver,
            overlay=overlay,
            app_scope=["Safari"],
        )

        # Iterable for Agent(tools=ComputerTools(mode="guide"))
        callables = list(tools)
        assert len(callables) == 5
        assert all(callable(fn) for fn in callables)

        obs = tools.observe_screen(include_a11y=True)
        assert obs["mode"] == "guide"
        assert obs["width"] > 0
        assert "a11y" in obs

        hl = tools.guide_highlight(420.0, 310.0, label="Click Submit")
        assert hl["rendered"] is True
        assert len(overlay.annotations) == 1

        # perform_action in guide mode draws overlay but NEVER calls driver.execute_action
        act_res = tools.perform_action("click 500 400")
        assert act_res["success"] is True
        assert act_res["delivered_via"] == "overlay_guide"
        assert driver.executed_actions == []

        # run_batched_plan runs locally with zero OS input in guide mode
        batch = tools.run_batched_plan(["scroll down 200", "wait 50"])
        assert batch["success"] is True
        assert batch["completed_steps"] == 2
        assert driver.executed_actions == []

        # stop_computer_session releases modifiers and clears overlay
        stop = tools.stop_computer_session()
        assert stop["stopped"] is True
        assert driver.modifier_release_count >= 1
        assert overlay.clear_calls == 1

        # Actions after stop are refused
        after = tools.perform_action("scroll down")
        assert after["success"] is False
        assert after["blocked_reason"] == "session_stopped"

    def test_computer_tools_from_yaml_config(self) -> None:
        yaml_cfg = {
            "computer": {
                "mode": "guide",
                "app_scope": ["Safari", "Notes"],
                "safety": "strict",
                "driver": "mock",
            }
        }
        tools = computer_tools_from_config(yaml_cfg)
        assert tools.mode is ExecutionMode.GUIDE
        assert tools.app_scope == ("Safari", "Notes")
        assert tools.safety.repeat_guard.limit == 2

    def test_lazy_root_exports(self) -> None:
        assert praisonai.computer.ComputerTools is ComputerTools
        assert praisonai.computer.__version__
        assert "LatencyEngine" in dir(praisonai.computer)

    def test_observe_include_a11y_false_and_wait_for_change_enforce_privacy(self) -> None:
        from praisonaiagents.computer.protocols import (
            A11yNode,
            A11yTree,
            DisplayGeometry,
            FrameEnvelope,
            NormRect,
        )
        from praisonai.computer.computer import Computer

        # 1. observe_screen(include_a11y=False) STILL masks secure password rects!
        driver = MockComputerDriver(frame_width=20, frame_height=20)
        driver.set_frame_bytes(bytes([255] * (20 * 20 * 3)), 20, 20)
        driver.set_a11y_tree(
            A11yTree(
                nodes=(
                    A11yNode(
                        ref_id="pwd",
                        role="AXSecureTextField",
                        name="Password",
                        bounds=NormRect(0.0, 0.0, 500.0, 500.0),
                        secure=True,
                    ),
                ),
                app_name="Safari",
                bundle_id="com.apple.Safari",
                pid=1001,
            )
        )
        tools = ComputerTools(mode="guide", driver=driver)
        obs = tools.observe_screen(include_a11y=False)
        assert obs["paused"] is False
        assert obs["a11y"] == {}
        assert obs["secure_rects_masked"] == 1
        assert tools._last_frame is not None
        # Pixel (2, 2) inside secure rect is masked black; (18, 18) outside remains white.
        p_in = (2 * 20 + 2) * 3
        p_out = (18 * 20 + 18) * 3
        assert tools._last_frame.image_bytes[p_in : p_in + 3] == b"\x00\x00\x00"
        assert tools._last_frame.image_bytes[p_out : p_out + 3] == b"\xff\xff\xff"

        # Computer.screenshot() (which calls include_a11y=False) also returns masked bytes!
        with Computer(driver=driver, mode="guide") as comp:
            shot = comp.screenshot()
            assert shot["paused"] is False
            assert shot["image_bytes"][p_in : p_in + 3] == b"\x00\x00\x00"
            assert shot["image_bytes"][p_out : p_out + 3] == b"\xff\xff\xff"

        # 2. observe_screen(include_a11y=False) STILL pauses on sensitive window title (.env)!
        driver.set_a11y_tree(
            A11yTree(
                nodes=(A11yNode(ref_id="w1", role="AXWindow", name="Editing .env — Code"),),
                app_name="Code",
                pid=1001,
            )
        )
        obs_paused = tools.observe_screen(include_a11y=False)
        assert obs_paused["paused"] is True
        assert "sensitive_window_title" in obs_paused["reason"]

        # 3. wait_for_change() pauses on sensitive window title & never caches _last_frame!
        tools._last_frame = None
        wait_paused = tools.wait_for_change(timeout_ms=500, poll_ms=1, sleep_fn=lambda _: None)
        assert wait_paused["changed"] is False
        assert wait_paused["paused"] is True
        assert "sensitive_window_title" in wait_paused["reason"]
        assert tools._last_frame is None

        # 4. wait_for_change() masks secure password rects before caching _last_frame!
        driver2 = MockComputerDriver(frame_width=20, frame_height=20)
        driver2.set_frame_bytes(bytes([40] * (20 * 20 * 3)), 20, 20)
        driver2.set_a11y_tree(
            A11yTree(
                nodes=(
                    A11yNode(
                        ref_id="pwd",
                        role="AXSecureTextField",
                        name="Password",
                        bounds=NormRect(0.0, 0.0, 500.0, 500.0),
                        secure=True,
                    ),
                ),
                app_name="Safari",
                bundle_id="com.apple.Safari",
                pid=1001,
            )
        )
        calls = [0]
        orig_cap = driver2.capture_frame

        def _change_on_second(*a, **kw):
            calls[0] += 1
            if calls[0] >= 2:
                driver2.set_frame_bytes(bytes([230] * (20 * 20 * 3)), 20, 20)
            return orig_cap(*a, **kw)

        driver2.capture_frame = _change_on_second  # type: ignore[method-assign]
        tools2 = ComputerTools(mode="guide", driver=driver2)
        wait_ok = tools2.wait_for_change(timeout_ms=1000, poll_ms=1, sleep_fn=lambda _: None)
        assert wait_ok["changed"] is True
        assert wait_ok["paused"] is False
        assert wait_ok["secure_rects_masked"] == 1
        assert tools2._last_frame is not None
        assert tools2._last_frame.image_bytes[p_in : p_in + 3] == b"\x00\x00\x00"
        assert tools2._last_frame.image_bytes[p_out : p_out + 3] == bytes([230, 230, 230])

        # 5. wait_for_change() fails closed on unmaskable encoded frame with secure rect
        geom = DisplayGeometry("disp-0", 0.0, 0.0, 100.0, 100.0, 100, 100, 1.0, True)
        jpeg = FrameEnvelope(
            image_bytes=b"\xff\xd8\xff\xe0fake-jpeg",
            mime_type="image/jpeg",
            width=100,
            height=100,
            generation_id=1,
            capture_ntp_ms=1000,
            geometry=geom,
            display_id="disp-0",
        )
        driver3 = MockComputerDriver()
        driver3.capture_frame = lambda display_id=None, app_scope=None: jpeg  # type: ignore[method-assign]
        tools3 = ComputerTools(mode="guide", driver=driver3)
        wait_unmaskable = tools3.wait_for_change(timeout_ms=500, poll_ms=1, sleep_fn=lambda _: None)
        assert wait_unmaskable["paused"] is True
        assert wait_unmaskable["reason"] == "unmaskable_secure_frame"
        assert tools3._last_frame is None

    def test_stop_computer_session_cancels_active_engine_after_confirm_pill(self) -> None:
        from praisonaiagents.computer.protocols import (
            ComputerAction,
            ConfirmPillRequest,
            ConfirmPillResult,
            NormPoint,
        )

        driver = MockComputerDriver(frontmost=(1001, "Safari"))
        tools_ref: list[ComputerTools] = []

        class _StopDuringConfirmOverlay(_FakeOverlay):
            def request_confirmation(self, request: ConfirmPillRequest) -> ConfirmPillResult:
                # Session is stopped while the ConfirmPill is waiting for user approval.
                tools_ref[0].stop_computer_session()
                return ConfirmPillResult(
                    request_id=request.request_id,
                    approved=True,
                    physical_verified=True,
                )

        tools = ComputerTools(
            mode="review",
            driver=driver,
            overlay=_StopDuringConfirmOverlay(),
        )
        tools_ref.append(tools)
        res = tools.engine.execute_action(
            ComputerAction(verb="click", point=NormPoint(200.0, 200.0), app_name="Safari"),
            frame=driver.capture_frame(),
        )
        assert tools.preemption.is_preempted is True
        assert res.success is False
        assert res.blocked_reason == "preempted:session_stopped"
        assert driver.executed_actions == []

    def test_act_propagates_display_id_and_preemption_monitor_lifecycle(self) -> None:
        import time
        from praisonaiagents.computer.protocols import ComputerAction, DisplayGeometry

        displays = [
            DisplayGeometry("disp-0", 0.0, 0.0, 1440.0, 900.0, 2880, 1800, 2.0, True),
            DisplayGeometry("disp-1", 1440.0, 0.0, 1920.0, 1080.0, 1920, 1080, 1.0, False),
        ]
        driver = MockComputerDriver(displays=displays)
        tools = ComputerTools(mode="drive", driver=driver)
        # MockComputerDriver MUST remain completely inert (no preemption monitor thread)
        assert tools._preempt_monitor_thread is None

        tools.observe_screen(display_id="disp-1", include_a11y=False)
        res = tools.act("click", x=300, y=400)
        assert res["success"] is True
        dispatched = driver.executed_actions[-1]
        if "display_id" in getattr(ComputerAction, "__dataclass_fields__", ()):
            assert dispatched.display_id == "disp-1"
        else:
            assert dispatched.metadata.get("display_id") == "disp-1"

        # Explicit display_id kwarg overrides _last_frame.display_id
        res2 = tools.act("click", x=350, y=450, display_id="disp-0")
        assert res2["success"] is True
        dispatched2 = driver.executed_actions[-1]
        if "display_id" in getattr(ComputerAction, "__dataclass_fields__", ()):
            assert dispatched2.display_id == "disp-0"
        else:
            assert dispatched2.metadata.get("display_id") == "disp-0"

        # Non-mock live drive driver with pointer_position() starts & stops monitor cleanly
        from praisonai.computer.drivers.base import BaseComputerDriver

        class _LivePointerDriver(BaseComputerDriver):
            def __init__(self) -> None:
                super().__init__()
                self._positions = [(10.0, 10.0), (10.0, 10.0), (200.0, 200.0)]
                self._idx = 0

            def pointer_position(self):
                pos = self._positions[min(self._idx, len(self._positions) - 1)]
                self._idx += 1
                return pos

            def list_displays(self):
                return displays

            def release_all_modifiers(self) -> None:
                pass

            def frontmost_app(self):
                return (1, "Safari")

        live_driver = _LivePointerDriver()
        live_tools = ComputerTools(mode="drive", driver=live_driver)
        assert live_tools._preempt_monitor_thread is not None
        deadline = time.monotonic() + 2.0
        while not live_tools.preemption.is_preempted and time.monotonic() < deadline:
            time.sleep(0.01)
        assert live_tools.preemption.is_preempted is True
        live_tools.close()
        assert live_tools._preempt_monitor_thread is None

    def test_stop_computer_session_unregisters_bridge_notification_handlers_across_restarts(
        self,
    ) -> None:
        class _TrackingBridgeDriver(MockComputerDriver):
            def __init__(self) -> None:
                super().__init__()
                self.handlers: dict[str, list] = {}

            def register_notification_handler(self, method: str, callback) -> None:
                self.handlers.setdefault(method, []).append(callback)

            def unregister_notification_handler(self, method: str, callback) -> None:
                callbacks = self.handlers.get(method)
                if callbacks and callback in callbacks:
                    callbacks.remove(callback)

        driver = _TrackingBridgeDriver()

        for _ in range(3):
            tools = ComputerTools(mode="guide", driver=driver)
            assert len(driver.handlers["stop"]) == 1
            assert len(driver.handlers["preempt"]) == 1
            assert len(driver.handlers["computer.emergency_stop"]) == 1

            res = tools.stop_computer_session()
            assert res["stopped"] is True
            assert driver.handlers["stop"] == []
            assert driver.handlers["preempt"] == []
            assert driver.handlers["computer.emergency_stop"] == []

            # Second stop is idempotent and does not raise
            res2 = tools.stop_computer_session()
            assert res2["stopped"] is True
            assert driver.handlers["stop"] == []
