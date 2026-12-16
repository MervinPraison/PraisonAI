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
