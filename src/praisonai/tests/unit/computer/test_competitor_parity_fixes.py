"""Unit tests for voice-to-mouse competitor parity fixes across latency, overlay, VLM, A11y, and macOS driver."""

from __future__ import annotations

import json
import subprocess
import sys
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import MagicMock, patch

import pytest

from praisonaiagents.computer.protocols import (
    A11yNode,
    A11yTree,
    ComputerAction,
    ConfirmPillRequest,
    ConfirmPillResult,
    DisplayGeometry,
    FrameEnvelope,
    NormPoint,
    NormRect,
)
from praisonai.computer.audio.providers import (
    DEFAULT_VLM_SYSTEM_PROMPT,
    _build_vlm_user_prompt,
    _parse_vlm_response_to_action,
    build_vlm_action_planner,
)
from praisonai.computer.drivers.base import MockComputerDriver
from praisonai.computer.drivers.bridge_overlay import build_confirm_pill_payload
from praisonai.computer.drivers.macos import MacOSComputerDriver
from praisonai.computer.engine.latency import ExecutionMode, LatencyEngine
from praisonai.computer.engine.verify import PostActionVerifier
from praisonai.computer.realtime.ollama_vision import (
    DEFAULT_OLLAMA_VISION_SYSTEM_PROMPT,
    OllamaVisionClient,
    OllamaVisionConfig,
    _format_a11y_summary,
)
from praisonai.computer.safety import SafetyFirewall


def _sample_frame(display_id: str = "disp-2") -> FrameEnvelope:
    geom = DisplayGeometry(
        display_id=display_id,
        x=1440.0,
        y=0.0,
        width_pt=1920.0,
        height_pt=1080.0,
        width_px=3840,
        height_px=2160,
        scale_factor=2.0,
        is_primary=False,
    )
    return FrameEnvelope(
        image_bytes=b"\xff\xd8\xff\xe0fake",
        mime_type="image/jpeg",
        width=100,
        height=100,
        generation_id=1,
        capture_ntp_ms=1000,
        geometry=geom,
        display_id=display_id,
    )


# ---------------------------------------------------------------------------
# Fix 2: Multi-monitor display_id + ConfirmPill app_name & human-readable summary
# ---------------------------------------------------------------------------


def test_latency_confirm_pill_forwards_launch_app_name_and_display_id() -> None:
    captured_reqs: List[ConfirmPillRequest] = []

    class _CaptureOverlay:
        def show_annotation(self, ann: Any, *, display_id: Optional[str] = None) -> None:
            pass

        def show_cursor(self, pt: Any, label: str = "") -> None:
            pass

        def request_confirmation(self, req: ConfirmPillRequest) -> ConfirmPillResult:
            captured_reqs.append(req)
            return ConfirmPillResult(
                request_id=req.request_id,
                approved=False,
                reason="denied_by_user",
            )

        def clear(self, annotation_id: Any = None) -> None:
            pass

        def close(self) -> None:
            pass

    driver = MockComputerDriver()
    driver.set_frontmost_app(100, "Finder")
    engine = LatencyEngine(
        mode=ExecutionMode.REVIEW,
        driver=driver,
        overlay=_CaptureOverlay(),
        safety=SafetyFirewall(),
    )
    frame = _sample_frame("display-secondary")
    res = engine.execute_action(
        ComputerAction(verb="launch", app_name="Terminal"),
        frame=frame,
    )
    assert res.success is False
    assert len(captured_reqs) == 1
    assert captured_reqs[0].app_name == "Terminal"
    assert captured_reqs[0].display_id == "display-secondary"


def test_bridge_overlay_humanizes_internal_reason_codes_in_summary() -> None:
    # 1. Internal launch reason -> "Open System Settings" while preserving machine reason
    req_launch = ConfirmPillRequest(
        request_id="req-l1",
        action=ComputerAction(verb="launch", app_name="System Settings"),
        reason="sensitive_launch_app:system settings",
        app_name="System Settings",
        display_id="disp-2",
    )
    p_launch = build_confirm_pill_payload(req_launch)
    assert p_launch["summary"] == "Open System Settings"
    assert p_launch["reason"] == "sensitive_launch_app:system settings"
    assert p_launch["app_name"] == "System Settings"
    assert p_launch["display_id"] == "disp-2"

    # 2. Action metadata label takes precedence over raw internal reason
    req_label = ConfirmPillRequest(
        request_id="req-lbl",
        action=ComputerAction(
            verb="click",
            point=NormPoint(200.0, 300.0),
            metadata={"label": "Click Delete Forever"},
        ),
        reason="sensitive_action:delete",
        app_name="Mail",
    )
    p_label = build_confirm_pill_payload(req_label)
    assert p_label["summary"] == "Click Delete Forever"
    assert p_label["reason"] == "sensitive_action:delete"

    # 3. Terminal typing internal reason -> friendly Type summary
    req_type = ConfirmPillRequest(
        request_id="req-t",
        action=ComputerAction(verb="type", text="ls -la"),
        reason="terminal_or_devtools:terminal",
        app_name="Terminal",
    )
    p_type = build_confirm_pill_payload(req_type)
    assert p_type["summary"] == 'Type "ls -la"'
    assert p_type["reason"] == "terminal_or_devtools:terminal"


def test_latency_forwards_display_id_to_guide_overlay_and_post_verification() -> None:
    seen_overlay_displays: List[Optional[str]] = []
    seen_capture_displays: List[Optional[str]] = []
    seen_a11y_displays: List[Optional[str]] = []

    class _DisplayOverlay:
        def show_annotation(self, ann: Any, *, display_id: Optional[str] = None) -> None:
            seen_overlay_displays.append(display_id)

        def show_cursor(self, pt: Any, label: str = "") -> None:
            pass

        def clear(self, annotation_id: Any = None) -> None:
            pass

        def close(self) -> None:
            pass

    class _MultiDisplayDriver(MockComputerDriver):
        def capture_frame(
            self,
            display_id: Optional[str] = None,
            app_scope: Any = None,
        ) -> FrameEnvelope:
            seen_capture_displays.append(display_id)
            return super().capture_frame(display_id=display_id, app_scope=app_scope)

        def snapshot_a11y(
            self,
            *,
            pid: Optional[int] = None,
            redact_secrets: bool = True,
            display_id: Optional[str] = None,
        ) -> A11yTree:
            seen_a11y_displays.append(display_id)
            return super().snapshot_a11y(pid=pid, redact_secrets=redact_secrets)

    frame = _sample_frame("disp-ext")

    # GUIDE mode forwards display_id to overlay.show_annotation
    guide_engine = LatencyEngine(
        mode=ExecutionMode.GUIDE,
        driver=_MultiDisplayDriver(),
        overlay=_DisplayOverlay(),
    )
    guide_res = guide_engine.execute_action(
        ComputerAction(verb="click", point=NormPoint(100.0, 100.0)),
        frame=frame,
    )
    assert guide_res.success is True
    assert seen_overlay_displays == ["disp-ext"]

    # DRIVE mode post-action verification forwards display_id to capture_frame and snapshot_a11y
    drive_driver = _MultiDisplayDriver()
    drive_engine = LatencyEngine(
        mode=ExecutionMode.DRIVE,
        driver=drive_driver,
        verifier=PostActionVerifier(),
        verify_post_action=True,
    )
    drive_res = drive_engine.execute_action(
        ComputerAction(verb="click", point=NormPoint(200.0, 200.0), generation_id=1),
        frame=frame,
    )
    assert drive_res.success is True
    assert seen_capture_displays == ["disp-ext"]
    assert seen_a11y_displays == ["disp-ext"]


# ---------------------------------------------------------------------------
# Fix 3: VLM prompts, resilient parser, OpenAI high detail, interactive A11y summary
# ---------------------------------------------------------------------------


def test_vlm_and_ollama_system_prompts_and_user_prompt_metadata() -> None:
    for token in (
        '"key"',
        '"duration_ms"',
        '"delta_x"',
        '"delta_y"',
        '"target_ref"',
        '"app_name"',
        "@(x,y)",
        "macOS",
        "cmd",
        "ctrl",
        "launch",
    ):
        assert token in DEFAULT_VLM_SYSTEM_PROMPT, f"missing {token!r} in DEFAULT_VLM_SYSTEM_PROMPT"

    assert "launch" in DEFAULT_OLLAMA_VISION_SYSTEM_PROMPT
    assert "@(x,y)" in DEFAULT_OLLAMA_VISION_SYSTEM_PROMPT

    frame = _sample_frame("disp-ret")
    user_prompt = _build_vlm_user_prompt(
        "Click Submit",
        mode="drive",
        frame=frame,
    )
    assert "OS:" in user_prompt
    assert "id=disp-ret" in user_prompt
    assert "1920x1080pt" in user_prompt
    assert "scale=2x" in user_prompt


def test_parse_vlm_response_resilient_formats_aliases_scaling_and_fallbacks() -> None:
    frame = _sample_frame("disp-9")

    # 1. Tool-call envelope {"name": "open_app", "arguments": {...}}
    a_launch = _parse_vlm_response_to_action(
        json.dumps({"name": "open_app", "arguments": {"app_name": "Chrome"}}),
        frame=frame,
    )
    assert a_launch is not None
    assert a_launch.verb == "launch"
    assert a_launch.app_name == "Chrome"
    assert a_launch.display_id == "disp-9"

    # 2. Completion aliases -> stop
    for alias in ("finish", "finished", "done", "complete", "completed", "terminate"):
        a_done = _parse_vlm_response_to_action(
            json.dumps({"action": alias, "final_answer": "All set"})
        )
        assert a_done is not None and a_done.verb == "stop"
        assert a_done.text == "All set"

    # 3. [0, 1] unit-interval float scaling vs integer (0, 0) / (1, 1) preservation
    a_unit = _parse_vlm_response_to_action(
        json.dumps({"action": "left_click", "point": [0.5, 0.35]})
    )
    assert a_unit is not None and a_unit.verb == "click"
    assert a_unit.point == NormPoint(500.0, 350.0)

    a_int_zero = _parse_vlm_response_to_action(
        json.dumps({"verb": "click", "x": 0, "y": 0})
    )
    assert a_int_zero is not None and a_int_zero.point == NormPoint(0.0, 0.0)

    a_int_one = _parse_vlm_response_to_action(
        json.dumps({"verb": "click", "x": 1, "y": 1})
    )
    assert a_int_one is not None and a_int_one.point == NormPoint(1.0, 1.0)

    # 4. bbox_2d / coordinate dict / drag endpoints
    a_bbox = _parse_vlm_response_to_action(
        json.dumps({"type": "click", "bbox_2d": [100, 200, 300, 400]})
    )
    assert a_bbox is not None and a_bbox.point == NormPoint(200.0, 300.0)

    a_drag = _parse_vlm_response_to_action(
        json.dumps({"verb": "drag", "start": {"x": 100, "y": 150}, "to": [400, 450]})
    )
    assert a_drag is not None
    assert a_drag.point == NormPoint(100.0, 150.0)
    assert a_drag.end_point == NormPoint(400.0, 450.0)

    # 5. Malformed numeric strings never raise ValueError/TypeError
    a_malformed = _parse_vlm_response_to_action(
        json.dumps({"verb": "scroll", "x": "null", "y": "bad", "delta_y": "down", "direction": "down"})
    )
    assert a_malformed is not None
    assert a_malformed.point is None
    assert a_malformed.delta_y == -300

    # 6. press key fallback from keys[0] or text
    a_press_txt = _parse_vlm_response_to_action(
        json.dumps({"verb": "press", "text": "Return"})
    )
    assert a_press_txt is not None and a_press_txt.key == "Return"

    # 7. Explicit JSON display_id overrides frame display_id
    a_disp = _parse_vlm_response_to_action(
        json.dumps({"verb": "click", "coordinate": [250, 250], "display_id": "disp-override"}),
        frame=frame,
    )
    assert a_disp is not None and a_disp.display_id == "disp-override"


def test_openai_vlm_planner_sets_high_detail_image_url() -> None:
    sent: List[Dict[str, Any]] = []

    class _FakeCompletions:
        def create(self, **kwargs: Any) -> Any:
            sent.append(kwargs)
            msg = SimpleNamespace(content=json.dumps({"verb": "stop", "done": True}))
            return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

    class _FakeOpenAI:
        def __init__(self, **kw: Any) -> None:
            self.chat = SimpleNamespace(completions=_FakeCompletions())

    with patch.dict(sys.modules, {"openai": SimpleNamespace(OpenAI=_FakeOpenAI)}):
        planner = build_vlm_action_planner("gpt-4o", api_key="sk-test", local_only=False)
        planner("Done?", _sample_frame("disp-1"))

    user_content = sent[0]["messages"][1]["content"]
    img_parts = [p for p in user_content if isinstance(p, dict) and p.get("type") == "image_url"]
    assert len(img_parts) == 1
    assert img_parts[0]["image_url"]["detail"] == "high"


def test_ollama_plan_action_attaches_display_id_and_a11y_summary_is_interactive_first() -> None:
    frame = _sample_frame("disp-ollama-2")
    client = OllamaVisionClient(OllamaVisionConfig(model="qwen3-vl:8b"))
    with patch(
        "praisonai.computer.realtime.ollama_vision._http_post_json",
        return_value={"message": {"content": 'launch "Safari"'}},
    ):
        act = client.plan_action("Open Safari", frame=frame)
    assert act is not None
    assert act.verb == "launch"
    assert act.display_id == "disp-ollama-2"

    # Build a tree with 20 unnamed container wrappers BEFORE the real visible interactive controls
    wrappers = tuple(
        A11yNode(ref_id=f"wrap-{i}", role="AXGroup", name="")
        for i in range(20)
    )
    deep_button = A11yNode(
        ref_id="btn-go",
        role="AXButton",
        name="Search",
        bounds=NormRect(400.0, 200.0, 100.0, 40.0),
    )
    focused_input = A11yNode(
        ref_id="inp-q",
        role="AXTextField",
        name="Query",
        value="hello world " + "x" * 60,
        bounds=NormRect(100.0, 200.0, 280.0, 40.0),
        focused=True,
    )
    pwd_field = A11yNode(
        ref_id="pwd-1",
        role="AXSecureTextField",
        name="Password",
        value="TopSecret123",
        bounds=NormRect(100.0, 300.0, 280.0, 40.0),
        secure=True,
    )
    tree = A11yTree(
        app_name="Safari",
        nodes=(
            *wrappers,
            A11yNode(
                ref_id="scroll-0",
                role="AXScrollArea",
                name="",
                children=(focused_input, deep_button, pwd_field),
            ),
        ),
    )
    summary = _format_a11y_summary(tree, max_nodes=5)
    assert "[wrap-0]" not in summary
    assert "[scroll-0]" not in summary
    assert "[btn-go]" in summary
    assert "@(450,220)" in summary
    assert "[inp-q]" in summary
    assert "[focused]" in summary
    assert 'val="hello world ' in summary
    assert "..." in summary
    assert "TopSecret123" not in summary


# ---------------------------------------------------------------------------
# Fix 4: MacOSComputerDriver click dwell & launch open -a + activation check
# ---------------------------------------------------------------------------


def test_macos_driver_click_dwell_and_launch_open_a_activation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")
    events: List[Tuple[str, Any]] = []

    fake_quartz = MagicMock()
    fake_quartz.kCGEventSourceStatePrivate = 1
    fake_quartz.kCGHIDEventTap = 0
    fake_quartz.kCGEventMouseMoved = 5
    fake_quartz.kCGEventLeftMouseDown = 1
    fake_quartz.kCGEventLeftMouseUp = 2
    fake_quartz.kCGMouseButtonLeft = 0
    fake_quartz.kCGMouseEventClickState = 1
    fake_quartz.CGEventCreateMouseEvent.side_effect = lambda src, ev_t, pos, btn: (ev_t, pos, btn)
    fake_quartz.CGEventPost.side_effect = lambda tap, ev: events.append(("post", ev[0]))

    geom = DisplayGeometry("1", 0.0, 0.0, 1000.0, 1000.0, 1000, 1000, 1.0, True)
    driver = MacOSComputerDriver()

    with (
        patch("praisonai.computer.drivers.macos._try_quartz", return_value=fake_quartz),
        patch.object(driver, "list_displays", return_value=[geom]),
        patch("praisonai.computer.drivers.macos.time.sleep", side_effect=lambda s: events.append(("sleep", round(s, 4)))),
    ):
        res_dbl = driver.execute_action(
            ComputerAction(verb="double_click", point=NormPoint(500.0, 500.0))
        )
        assert res_dbl.success is True

    # Sequence: pre-move -> settle -> down1 -> hold -> up1 -> gap -> down2 -> hold -> up2
    assert events == [
        ("post", 5),
        ("sleep", 0.018),
        ("post", 1),
        ("sleep", 0.014),
        ("post", 2),
        ("sleep", 0.03),
        ("post", 1),
        ("sleep", 0.014),
        ("post", 2),
    ]

    # launch prefers `open -a` and verifies activation via frontmost_app
    frontmost_seq = iter([(100, "Finder"), (200, "Terminal")])
    seen_cmds: List[List[str]] = []

    def _fake_run(cmd: List[str], **kw: Any) -> subprocess.CompletedProcess[bytes]:
        seen_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    with (
        patch("praisonai.computer.drivers.macos.subprocess.run", side_effect=_fake_run),
        patch.object(driver, "frontmost_app", side_effect=lambda **_kw: next(frontmost_seq)),
        patch("praisonai.computer.drivers.macos.time.sleep"),
    ):
        res_launch = driver.execute_action(ComputerAction(verb="launch", app_name="Terminal"))

    assert res_launch.success is True
    assert seen_cmds == [["open", "-a", "Terminal"]]
    assert res_launch.metadata.get("activated") is True
    assert res_launch.metadata.get("frontmost_app") == "Terminal"

    # launch must NOT hand unvalidated URLs to `/usr/bin/open`
    url_cmds: List[List[str]] = []
    with patch(
        "praisonai.computer.drivers.macos.subprocess.run",
        side_effect=lambda cmd, **kw: url_cmds.append(list(cmd)),
    ):
        for bad_act in (
            ComputerAction(verb="launch", app_name="https://example.com"),
            ComputerAction(verb="launch", text="file:///etc/passwd"),
            ComputerAction(verb="launch", text="example.com", metadata={"is_url": True}),
        ):
            res_url = driver.execute_action(bad_act)
            assert res_url.success is False
            assert res_url.blocked_reason == "url_launch_unsupported"
    assert url_cmds == []


# ---------------------------------------------------------------------------
# Review polish fixes: press chord preservation, string NORM1000, VERB_ALIASES
# ---------------------------------------------------------------------------


def test_press_multi_key_chord_preserved_through_parser_macos_and_bridge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from praisonai.computer.drivers.bridge import DesktopBridgeDriver
    from praisonai.computer.realtime.streaming_vlm import VERB_ALIASES, _VERB_ALIASES

    # Public VERB_ALIASES export with backward-compatible _VERB_ALIASES alias
    assert VERB_ALIASES is _VERB_ALIASES
    assert VERB_ALIASES["left_click"] == "click"

    # 1. Multi-key press keeps key="" and full keys tuple intact
    act_chord = _parse_vlm_response_to_action(
        json.dumps({"verb": "press", "keys": ["cmd", "l"]})
    )
    assert act_chord is not None
    assert act_chord.verb == "press"
    assert act_chord.key == ""
    assert act_chord.keys == ("cmd", "l")

    act_3key = _parse_vlm_response_to_action(
        json.dumps({"verb": "press", "keys": ["ctrl", "shift", "p"]})
    )
    assert act_3key is not None
    assert act_3key.key == ""
    assert act_3key.keys == ("ctrl", "shift", "p")

    # 2. Single-key list folds into key with empty keys tuple; text fallback still works
    act_single = _parse_vlm_response_to_action(
        json.dumps({"verb": "press", "keys": ["Return"]})
    )
    assert act_single is not None
    assert act_single.key == "Return"
    assert act_single.keys == ()

    act_text = _parse_vlm_response_to_action(
        json.dumps({"verb": "press", "text": "enter"})
    )
    assert act_text is not None
    assert act_text.key == "enter"
    assert act_text.keys == ()

    # 3. MacOSComputerDriver receives the full ("cmd", "l") chord
    monkeypatch.setattr(sys, "platform", "darwin")
    fake_quartz = MagicMock()
    fake_quartz.kCGEventSourceStatePrivate = 1
    fake_quartz.kCGHIDEventTap = 0
    seen_chords: List[Tuple[str, ...]] = []
    driver = MacOSComputerDriver()
    with (
        patch("praisonai.computer.drivers.macos._try_quartz", return_value=fake_quartz),
        patch.object(
            driver,
            "_post_key_chord",
            side_effect=lambda _q, _s, ks: (seen_chords.append(tuple(ks)) or True, "+".join(ks)),
        ),
    ):
        mac_res = driver.execute_action(act_chord)
    assert mac_res.success is True
    assert seen_chords == [("cmd", "l")]
    assert mac_res.message == "hid:press:cmd+l"

    # 4. DesktopBridgeDriver serializes the full ["cmd", "l"] chord in RPC params
    rpc_calls: List[Tuple[str, Dict[str, Any]]] = []
    bridge = DesktopBridgeDriver(endpoint="/tmp/fake-bridge.sock", token="test-token")
    with patch.object(
        bridge,
        "call_rpc",
        side_effect=lambda method, params=None: (
            rpc_calls.append((method, dict(params or {}))) or {"success": True}
        ),
    ):
        br_res = bridge.execute_action(act_chord)
    assert br_res.success is True
    assert len(rpc_calls) == 1
    method, payload = rpc_calls[0]
    assert method == "execute_action"
    assert payload["verb"] == "press"
    assert payload["key"] == ""
    assert payload["keys"] == ["cmd", "l"]


def test_parse_vlm_response_string_norm1000_vs_unit_interval_coords() -> None:
    # String-typed NORM1000 coordinates and integer strings "0"/"1" must NOT be scaled
    a_norm_str = _parse_vlm_response_to_action(
        json.dumps({"verb": "click", "x": "500", "y": "250"})
    )
    assert a_norm_str is not None and a_norm_str.point == NormPoint(500.0, 250.0)

    a_one_zero_str = _parse_vlm_response_to_action(
        json.dumps({"verb": "click", "x": "1", "y": "0"})
    )
    assert a_one_zero_str is not None and a_one_zero_str.point == NormPoint(1.0, 0.0)

    a_zero_str = _parse_vlm_response_to_action(
        json.dumps({"verb": "click", "x": "0", "y": "0"})
    )
    assert a_zero_str is not None and a_zero_str.point == NormPoint(0.0, 0.0)

    # Strictly fractional unit-interval values (float or string) DO scale to NORM1000
    a_frac_float = _parse_vlm_response_to_action(
        json.dumps({"verb": "click", "x": 0.5, "y": 0.25})
    )
    assert a_frac_float is not None and a_frac_float.point == NormPoint(500.0, 250.0)

    a_frac_str = _parse_vlm_response_to_action(
        json.dumps({"verb": "click", "x": "0.5", "y": "0.25"})
    )
    assert a_frac_str is not None and a_frac_str.point == NormPoint(500.0, 250.0)

    a_frac_mixed = _parse_vlm_response_to_action(
        json.dumps({"verb": "click", "x": "0.5", "y": "1"})
    )
    assert a_frac_mixed is not None and a_frac_mixed.point == NormPoint(500.0, 1000.0)


def test_tier0_grammar_handles_window_suffix_and_duplex_correction_wrapper() -> None:
    from praisonai.computer.engine.latency import InstantCommandGrammar

    g = InstantCommandGrammar(platform_name="darwin")

    a_win = g.parse("Open terminal window.")
    assert a_win is not None
    assert a_win.verb == "launch"
    assert a_win.app_name == "Terminal"

    a_app = g.parse("Open Safari app.")
    assert a_app is not None
    assert a_app.verb == "launch"
    assert a_app.app_name == "Safari"

    a_corr = g.parse("Previous request: Halo, check, check.; correction: Open terminal window.")
    assert a_corr is not None
    assert a_corr.verb == "launch"
    assert a_corr.app_name == "Terminal"

    # Unknown window/app phrases still return None (no mangling or false launch)
    assert g.parse("Open unknown window.") is None

    # Regular semicolon compound commands still escalate to VLM planner
    assert g.parse("Open terminal; run ls") is None
