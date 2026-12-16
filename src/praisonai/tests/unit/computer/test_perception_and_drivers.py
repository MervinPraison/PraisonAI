"""Unit tests for perception, UUIDPasteGuard, upgraded OS/sandbox drivers, and FrameGuard."""

from __future__ import annotations

import base64
import os
import struct
import subprocess
import sys
import time
import zlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from praisonaiagents.computer.protocols import (
    A11yNode,
    A11yTree,
    ComputerAction,
    ComputerDriverProtocol,
    DisplayGeometry,
    FrameEnvelope,
    NormPoint,
    NormRect,
)
from praisonai.computer.drivers import (
    LinuxComputerDriver,
    MacOSComputerDriver,
    SandboxComputerDriver,
    WindowsComputerDriver,
    create_driver,
)
from praisonai.computer.drivers.macos import (
    AXDiffEngine as MacOSAXDiffEngine,
    ManualAccessibilityLedger,
)
from praisonai.computer.drivers.paste import (
    SENTINEL_MIME_TYPE,
    InMemoryClipboardBackend,
    UUIDPasteGuard,
)
from praisonai.computer.perception import (
    AXDiffEngine,
    ActiveApplicationHistory,
    PNG_SIGNATURE,
    ScreenshotTriggerPolicy,
    TileBudgetScaler,
    crop_norm_rect,
    encode_raw_to_png,
    ensure_png_or_jpeg,
)
from praisonai.computer.privacy import (
    PRIVACY_UNTRUSTED_HEADER,
    REDACTED_PLACEHOLDER,
    FrameGuard,
    redact_error_text,
)


def _sample_geom(w: int = 1000, h: int = 1000) -> DisplayGeometry:
    return DisplayGeometry(
        display_id="1",
        x=0.0,
        y=0.0,
        width_pt=float(w),
        height_pt=float(h),
        width_px=w,
        height_px=h,
        scale_factor=1.0,
        is_primary=True,
    )


def _decode_png_chunks(png: bytes) -> dict[bytes, bytes]:
    assert png.startswith(PNG_SIGNATURE)
    pos = len(PNG_SIGNATURE)
    chunks: dict[bytes, bytes] = {}
    while pos < len(png):
        length = struct.unpack(">I", png[pos : pos + 4])[0]
        ctype = png[pos + 4 : pos + 8]
        data = png[pos + 8 : pos + 8 + length]
        crc_actual = struct.unpack(">I", png[pos + 8 + length : pos + 12 + length])[0]
        crc_expected = zlib.crc32(data, zlib.crc32(ctype)) & 0xFFFFFFFF
        assert crc_actual == crc_expected
        chunks[ctype] = chunks.get(ctype, b"") + data
        pos += 12 + length
    return chunks


# ---------------------------------------------------------------------------
# 1. Perception: image_codec
# ---------------------------------------------------------------------------


def test_encode_raw_to_png_formats_and_bgra_channel_swap():
    # 2x2 BGRA buffer: pixel (0,0) has B=10, G=20, R=30, A=255 -> PNG RGBA must be (30,20,10,255)
    bgra = bytes([10, 20, 30, 255, 40, 50, 60, 128, 70, 80, 90, 255, 1, 2, 3, 255])
    png = encode_raw_to_png(bgra, 2, 2, pixel_format="bgra")
    chunks = _decode_png_chunks(png)
    w, h, bit_depth, color_type, comp, flt, interlace = struct.unpack(">IIBBBBB", chunks[b"IHDR"])
    assert (w, h, bit_depth, color_type) == (2, 2, 8, 6)
    raw_scanlines = zlib.decompress(chunks[b"IDAT"])
    # Row 0: filter=0 + [30,20,10,255, 60,50,40,128]
    assert raw_scanlines[:9] == bytes([0, 30, 20, 10, 255, 60, 50, 40, 128])

    # RGB & grayscale encoding
    rgb_png = encode_raw_to_png(bytes([255, 0, 128] * 4), 2, 2, pixel_format="rgb")
    assert struct.unpack(">IIBBBBB", _decode_png_chunks(rgb_png)[b"IHDR"])[:4] == (2, 2, 8, 2)

    gray_png = encode_raw_to_png(bytes([10, 20, 30, 40]), 2, 2, pixel_format="gray")
    assert struct.unpack(">IIBBBBB", _decode_png_chunks(gray_png)[b"IHDR"])[:4] == (2, 2, 8, 0)


def test_ensure_png_or_jpeg_passthrough_and_raw_conversion():
    geom = _sample_geom(4, 4)
    valid_png = encode_raw_to_png(bytes([10, 20, 30] * 16), 4, 4, pixel_format="rgb")
    env_png = FrameEnvelope(
        image_bytes=valid_png,
        mime_type="image/png",
        width=4,
        height=4,
        generation_id=1,
        capture_ntp_ms=0,
        geometry=geom,
    )
    out_bytes, out_mime = ensure_png_or_jpeg(env_png)
    assert out_bytes is valid_png
    assert out_mime == "image/png"

    fake_jpeg = b"\xff\xd8\xff\xe0hello\xff\xd9"
    env_jpg = FrameEnvelope(
        image_bytes=fake_jpeg,
        mime_type="application/octet-stream",
        width=4,
        height=4,
        generation_id=1,
        capture_ntp_ms=0,
        geometry=geom,
    )
    j_bytes, j_mime = ensure_png_or_jpeg(env_jpg)
    assert j_bytes is fake_jpeg
    assert j_mime == "image/jpeg"

    raw_bgra = bytes([1, 2, 3, 255] * 16)
    env_raw = FrameEnvelope(
        image_bytes=raw_bgra,
        mime_type="image/x-raw-bgra",
        width=4,
        height=4,
        generation_id=1,
        capture_ntp_ms=0,
        geometry=geom,
    )
    conv_bytes, conv_mime = ensure_png_or_jpeg(env_raw)
    assert conv_mime == "image/png"
    assert conv_bytes.startswith(PNG_SIGNATURE)


def test_tile_budget_scaler_and_crop_norm_rect():
    scaler = TileBudgetScaler(
        patch_size=32,
        cruise_max_tokens=768,
        inspect_max_tokens=2048,
        hard_cap_tokens=4096,
    )
    # 2880x1800 Retina screen -> 90*57 = 5130 tiles
    cw, ch = scaler.target_size(2880, 1800, inspect=False)
    assert scaler.estimate_tokens(cw, ch) <= 768
    iw, ih = scaler.target_size(2880, 1800, inspect=True)
    assert scaler.estimate_tokens(iw, ih) <= 2048
    assert iw * ih > cw * ch
    # Hard cap enforced even with huge max_tokens
    hw, hh = scaler.target_size(5120, 2880, max_tokens=99999)
    assert scaler.estimate_tokens(hw, hh) <= 4096
    # Never upscales small image
    assert scaler.target_size(320, 200, inspect=False) == (320, 200)

    # 10x10 RGB buffer where bottom-right quadrant [5..10)x[5..10) is pure green
    buf = bytearray(10 * 10 * 3)
    for y in range(5, 10):
        for x in range(5, 10):
            off = (y * 10 + x) * 3
            buf[off : off + 3] = bytes([0, 255, 0])
    cropped, crop_w, crop_h = crop_norm_rect(
        buf, 10, 10, NormRect(500.0, 500.0, 500.0, 500.0), pixel_format="rgb"
    )
    assert (crop_w, crop_h) == (5, 5)
    assert cropped == bytes([0, 255, 0] * 25)


# ---------------------------------------------------------------------------
# 2. Perception: AXDiffEngine, ScreenshotTriggerPolicy, ActiveApplicationHistory
# ---------------------------------------------------------------------------


def test_ax_diff_2pass_stable_ids_scroll_suppression_and_app_switch():
    assert MacOSAXDiffEngine is AXDiffEngine
    diff = AXDiffEngine()

    # Initial snapshot with ephemeral driver ref_ids ("ax-...") -> monotonic e1, e2, e3
    t1 = A11yTree(
        app_name="Notes",
        pid=42,
        nodes=(
            A11yNode(
                ref_id="ax-42-n0",
                role="AXTextField",
                name="Title",
                value="Draft 1",
                bounds=NormRect(100.0, 100.0, 400.0, 50.0),
            ),
            A11yNode(
                ref_id="ax-42-n1",
                role="AXButton",
                name="Save",
                bounds=NormRect(100.0, 200.0, 120.0, 40.0),
            ),
            A11yNode(
                ref_id="ax-42-n2",
                role="AXButton",
                name="Share",
                bounds=NormRect(250.0, 200.0, 120.0, 40.0),
            ),
        ),
    )
    r1 = diff.diff(t1)
    assert r1.is_full_snapshot is True
    assert r1.changed is True
    assert r1.added == ("e1", "e2", "e3")
    assert r1.formatted_text.startswith(PRIVACY_UNTRUSTED_HEADER)

    # Value update + completely different ephemeral ref_id, overlapping bounds -> Pass 2 keeps e1!
    t2 = A11yTree(
        app_name="Notes",
        pid=42,
        nodes=(
            A11yNode(
                ref_id="ax-42-n99",
                role="AXTextField",
                name="Title",
                value="Draft 2 updated",
                bounds=NormRect(102.0, 101.0, 400.0, 50.0),
            ),
            A11yNode(
                ref_id="ax-42-n100",
                role="AXButton",
                name="Save",
                bounds=NormRect(100.0, 200.0, 120.0, 40.0),
            ),
            A11yNode(
                ref_id="ax-42-n101",
                role="AXButton",
                name="Share",
                bounds=NormRect(250.0, 200.0, 120.0, 40.0),
            ),
        ),
    )
    r2 = diff.diff(t2)
    assert r2.is_full_snapshot is False
    assert r2.changed is True
    assert r2.modified == ("e1",)
    assert r2.added == ()
    assert r2.removed == ()

    # Uniform vertical scroll shift (all 3 nodes shift by dy=+60, dx=0) -> suppressed!
    t3 = A11yTree(
        app_name="Notes",
        pid=42,
        nodes=(
            A11yNode(
                ref_id="ax-42-n99",
                role="AXTextField",
                name="Title",
                value="Draft 2 updated",
                bounds=NormRect(102.0, 161.0, 400.0, 50.0),
            ),
            A11yNode(
                ref_id="ax-42-n100",
                role="AXButton",
                name="Save",
                bounds=NormRect(100.0, 260.0, 120.0, 40.0),
            ),
            A11yNode(
                ref_id="ax-42-n101",
                role="AXButton",
                name="Share",
                bounds=NormRect(250.0, 260.0, 120.0, 40.0),
            ),
        ),
    )
    r3 = diff.diff(t3)
    assert r3.changed is False
    assert r3.modified == ()

    # App switch -> auto-reset to full snapshot
    t4 = A11yTree(
        app_name="Safari",
        pid=99,
        nodes=(A11yNode(ref_id="ax-99-n0", role="AXButton", name="Back"),),
    )
    r4 = diff.diff(t4)
    assert r4.is_full_snapshot is True
    assert r4.changed is True
    assert len(r4.stable_nodes) == 1
    assert PRIVACY_UNTRUSTED_HEADER in r4.format_diff(app_name="Safari", pid=99)


def test_screenshot_trigger_policy_and_app_history():
    policy = ScreenshotTriggerPolicy()
    sparse_tree = A11yTree(
        nodes=(A11yNode(ref_id="e1", role="AXButton", name="OK", bounds=NormRect(0, 0, 50, 50)),)
    )
    assert policy.reason(sparse_tree, secure_input_active=True) is None
    assert policy.reason(sparse_tree, model_requested=True) == "model_request"
    assert policy.reason(sparse_tree, consecutive_no_change=2) == "no_change_fallback"
    assert policy.reason(sparse_tree) == "sparse_ax_tree"

    # 6 small buttons (< 22% area) -> visual_context
    small_nodes = tuple(
        A11yNode(
            ref_id=f"b{i}",
            role="AXButton",
            name=f"Btn {i}",
            bounds=NormRect(i * 60.0, 10.0, 50.0, 40.0),
        )
        for i in range(6)
    )
    assert policy.reason(A11yTree(nodes=small_nodes)) == "visual_context"

    # 6 large interactive controls covering >= 22% -> None (skip screenshot!)
    rich_nodes = tuple(
        A11yNode(
            ref_id=f"c{i}",
            role="AXTextField",
            name=f"Field {i}",
            bounds=NormRect(50.0, i * 120.0, 500.0, 100.0),
        )
        for i in range(6)
    )
    assert policy.reason(A11yTree(nodes=rich_nodes)) is None

    # ActiveApplicationHistory skips self PID and PraisonAI bundle/names
    hist = ActiveApplicationHistory(max_entries=3, self_pid=os.getpid())
    assert hist.record(os.getpid(), "Terminal") is False
    assert hist.record(500, "PraisonAI Desktop", bundle_id="com.praisonai.desktop") is False
    assert hist.record(101, "Safari") is True
    assert hist.record(102, "Notes") is True
    assert hist.record(103, "Slack") is True
    assert hist.record(104, "Mail") is True
    assert hist.most_recent() == (104, "Mail")
    assert hist.entries() == ((104, "Mail"), (103, "Slack"), (102, "Notes"))
    # Re-recording Notes moves it to MRU front
    hist.record(102, "Notes")
    assert hist.most_recent() == (102, "Notes")


# ---------------------------------------------------------------------------
# 3. Cross-OS UUIDPasteGuard
# ---------------------------------------------------------------------------


def test_uuid_paste_guard_normal_concurrent_copy_and_fail_closed():
    # Happy path: snapshots, verifies sentinel twice, pastes, restores prior text
    backend = InMemoryClipboardBackend("original-user-clipboard")
    guard = UUIDPasteGuard(backend=backend, timeout_s=1.0, restore_delay_s=0.0)
    pasted_payloads: list[str] = []

    def _send_paste():
        assert backend.read_sentinel() is not None
        pasted_payloads.append(backend.items["text/plain"].decode("utf-8"))

    res = guard.paste("hello world", _send_paste)
    assert res.success is True
    assert res.pasted is True
    assert res.restored is True
    assert pasted_payloads == ["hello world"]
    assert backend.items["text/plain"] == b"original-user-clipboard"
    assert SENTINEL_MIME_TYPE not in backend.items

    # Concurrent user copy during paste -> NEVER clobber user's new clipboard!
    def _send_paste_with_concurrent_copy():
        pasted_payloads.append(backend.items["text/plain"].decode("utf-8"))
        backend.simulate_user_copy("fresh-user-copy")

    res2 = guard.paste("agent text", _send_paste_with_concurrent_copy)
    assert res2.success is True
    assert res2.pasted is True
    assert res2.restored is False
    assert res2.reason == "concurrent_user_copy"
    assert backend.items["text/plain"] == b"fresh-user-copy"

    # Sentinel lost BEFORE paste -> abort without pasting or overwriting!
    class PreRaceBackend(InMemoryClipboardBackend):
        def write_text_with_sentinel(self, text: str, sentinel: str) -> None:
            super().write_text_with_sentinel(text, sentinel)
            self.simulate_user_copy("raced-before-paste")

    race_backend = PreRaceBackend("prior")
    race_guard = UUIDPasteGuard(backend=race_backend, timeout_s=1.0, restore_delay_s=0.0)
    called = []
    res3 = race_guard.paste("blocked", lambda: called.append(True))
    assert res3.success is False
    assert res3.pasted is False
    assert res3.restored is False
    assert called == []
    assert race_backend.items["text/plain"] == b"raced-before-paste"

    # Snapshot timeout -> fail closed without writing to clipboard!
    import threading

    unblock = threading.Event()

    class HangingBackend(InMemoryClipboardBackend):
        def __init__(self) -> None:
            super().__init__("untouched")
            self.write_called = False

        def snapshot(self):
            unblock.wait(timeout=2.0)
            return {}

        def write_text_with_sentinel(self, text: str, sentinel: str) -> None:
            self.write_called = True

    hang_backend = HangingBackend()
    hang_guard = UUIDPasteGuard(backend=hang_backend, timeout_s=0.03, restore_delay_s=0.0)
    try:
        res4 = hang_guard.paste("should-not-write", lambda: None)
    finally:
        unblock.set()
    assert res4.success is False
    assert res4.reason == "snapshot_timeout"
    assert hang_backend.write_called is False
    assert hang_backend.items["text/plain"] == b"untouched"


# ---------------------------------------------------------------------------
# 4. macOS Driver upgrades (split PyObjC, ledger, recursive AX, HID verbs)
# ---------------------------------------------------------------------------


def test_macos_split_pyobjc_imports_and_stdlib_fallbacks(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    driver = MacOSComputerDriver()

    # Case A: Quartz + AppKit work even when ApplicationServices (_try_ax) is None!
    fake_quartz = MagicMock()
    fake_quartz.CGGetActiveDisplayList.return_value = (0, [1], 1)
    fake_quartz.CGMainDisplayID.return_value = 1
    fake_quartz.CGDisplayBounds.return_value = SimpleNamespace(
        origin=SimpleNamespace(x=0.0, y=0.0),
        size=SimpleNamespace(width=1440.0, height=900.0),
    )
    fake_quartz.CGDisplayCopyDisplayMode.return_value = object()
    fake_quartz.CGDisplayModeGetPixelWidth.return_value = 2880
    fake_quartz.CGDisplayModeGetPixelHeight.return_value = 1800
    fake_quartz.CGDisplayCreateImage.return_value = object()
    fake_quartz.CGImageGetWidth.return_value = 4
    fake_quartz.CGImageGetHeight.return_value = 4
    fake_quartz.CGDataProviderCopyData.return_value = bytes([1, 2, 3, 255] * 16)
    fake_quartz.kCGWindowListOptionOnScreenOnly = 1
    fake_quartz.kCGWindowListExcludeDesktopElements = 16
    fake_quartz.kCGNullWindowID = 0
    fake_quartz.CGWindowListCopyWindowInfo.return_value = [
        {
            "kCGWindowBounds": {"X": 0, "Y": 0, "Width": 1440, "Height": 900},
            "kCGWindowOwnerPID": 777,
            "kCGWindowOwnerName": "Safari",
        }
    ]

    fake_app = MagicMock()
    fake_app.processIdentifier.return_value = 777
    fake_app.localizedName.return_value = "Safari"
    fake_app.bundleIdentifier.return_value = "com.apple.Safari"
    fake_appkit = MagicMock()
    fake_appkit.NSWorkspace.sharedWorkspace.return_value.frontmostApplication.return_value = fake_app

    with (
        patch("praisonai.computer.drivers.macos._try_quartz", return_value=fake_quartz),
        patch("praisonai.computer.drivers.macos._try_appkit", return_value=fake_appkit),
        patch("praisonai.computer.drivers.macos._try_ax", return_value=None),
    ):
        displays = driver.list_displays()
        assert len(displays) == 1 and displays[0].width_px == 2880
        frame = driver.capture_frame()
        assert frame.width == 4 and frame.mime_type == "image/x-raw-bgra"
        assert driver.frontmost_app() == (777, "Safari")
        assert driver.window_at(NormPoint(500.0, 500.0)) == (777, "Safari")

        # Self app excluded when exclude_self=True -> returns MRU Safari
        fake_app.processIdentifier.return_value = os.getpid()
        fake_app.localizedName.return_value = "PraisonAI"
        fake_app.bundleIdentifier.return_value = "com.praisonai.desktop"
        assert driver.frontmost_app(exclude_self=True) == (777, "Safari")

    # Case B: Stdlib screencapture fallback when Quartz is absent
    sample_png = encode_raw_to_png(bytes([255, 0, 0] * 4), 2, 2, pixel_format="rgb")

    def _fake_subprocess_run(cmd, **kwargs):
        if cmd[0] == "screencapture":
            with open(cmd[-1], "wb") as fh:
                fh.write(sample_png)
            return subprocess.CompletedProcess(cmd, 0, b"", b"")
        if cmd[0] == "osascript":
            return subprocess.CompletedProcess(cmd, 0, "888, Notes, com.apple.Notes\n", "")
        return subprocess.CompletedProcess(cmd, 1, "", "")

    with (
        patch("praisonai.computer.drivers.macos._try_quartz", return_value=None),
        patch("praisonai.computer.drivers.macos._try_appkit", return_value=None),
        patch("praisonai.computer.drivers.macos.subprocess.run", side_effect=_fake_subprocess_run),
    ):
        fb_frame = driver.capture_frame()
        assert fb_frame.mime_type == "image/png"
        assert fb_frame.width == 2 and fb_frame.height == 2
        assert driver.frontmost_app() == (888, "Notes")


def test_macos_manual_ax_ledger_never_sets_enhanced_ui_and_restores():
    set_calls: list[tuple[int, str, object]] = []
    prior_values = {100: False, 200: True}

    class FakeAX:
        def AXUIElementCreateApplication(self, pid):
            return pid

        def AXUIElementCopyAttributeValue(self, app_ref, attr, _):
            assert attr == "AXManualAccessibility"
            return (0, prior_values.get(app_ref, False))

        def AXUIElementSetAttributeValue(self, app_ref, attr, val):
            set_calls.append((app_ref, attr, val))
            return 0

    ledger = ManualAccessibilityLedger(ax_module=FakeAX(), register_atexit=False)
    assert ledger.enable(100) is True
    assert ledger.enable(200) is True
    # PID 200 was already True, so only PID 100 was flipped!
    assert ledger.flipped_pids == frozenset({100})
    assert all(attr == "AXManualAccessibility" for _, attr, _ in set_calls)
    assert not any(attr == "AXEnhancedUserInterface" for _, attr, _ in set_calls)

    restored = ledger.restore()
    assert restored == 1
    assert (100, "AXManualAccessibility", False) in set_calls
    assert ledger.flipped_pids == frozenset()


def test_macos_recursive_ax_traversal_and_hid_verbs(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")

    # Build mock AX hierarchy with dialog + secure text field + deep nesting
    leaf_pwd = {
        "AXRole": "AXSecureTextField",
        "AXTitle": "Master Password",
        "AXValue": "top-secret-password",
        "AXPosition": (100.0, 200.0),
        "AXSize": (300.0, 40.0),
        "AXEnabled": True,
        "AXFocused": True,
        "AXChildren": (),
    }
    sheet = {
        "AXRole": "AXSheet",
        "AXTitle": "Confirm Transfer",
        "AXPosition": (50.0, 50.0),
        "AXSize": (500.0, 300.0),
        "AXChildren": (leaf_pwd,),
    }
    window = {
        "AXRole": "AXWindow",
        "AXTitle": "BankApp",
        "AXPosition": (0.0, 0.0),
        "AXSize": (1000.0, 1000.0),
        "AXChildren": (sheet,),
    }
    app_node = {"AXWindows": (window,), "AXManualAccessibility": False}

    class FakeAX:
        def AXUIElementCreateApplication(self, pid):
            return app_node

        def AXUIElementCopyAttributeValue(self, elem, attr, _):
            if isinstance(elem, dict) and attr in elem:
                return (0, elem[attr])
            return (-25212, None)

        def AXUIElementSetAttributeValue(self, elem, attr, val):
            elem[attr] = val
            return 0

    fake_quartz = MagicMock()
    fake_quartz.kCGEventSourceStatePrivate = 1
    fake_quartz.kCGHIDEventTap = 0
    fake_quartz.kCGEventFlagMaskCommand = 0x100000
    fake_quartz.kCGEventFlagMaskShift = 0x020000
    fake_quartz.kCGScrollEventUnitLine = 1
    fake_quartz.kCGEventLeftMouseDown = 1
    fake_quartz.kCGEventLeftMouseUp = 2
    fake_quartz.kCGEventMouseMoved = 5
    fake_quartz.kCGEventLeftMouseDragged = 6
    fake_quartz.kCGMouseButtonLeft = 0

    paste_backend = InMemoryClipboardBackend("user-clip")
    ledger = ManualAccessibilityLedger(ax_module=FakeAX(), register_atexit=False)
    driver = MacOSComputerDriver(
        paste_guard=UUIDPasteGuard(backend=paste_backend, restore_delay_s=0.0),
        manual_ax_ledger=ledger,
    )

    with (
        patch("praisonai.computer.drivers.macos._try_ax", return_value=FakeAX()),
        patch("praisonai.computer.drivers.macos._try_quartz", return_value=fake_quartz),
        patch.object(driver, "list_displays", return_value=[_sample_geom(1000, 1000)]),
    ):
        tree = driver.snapshot_a11y(pid=555, redact_secrets=True)
        assert len(tree.nodes) == 1
        win_n = tree.nodes[0]
        assert win_n.role == "AXWindow"
        assert len(win_n.children) == 1
        sheet_n = win_n.children[0]
        assert sheet_n.role == "AXSheet"
        assert "Confirm Transfer" in driver.last_dialog_text
        pwd_n = sheet_n.children[0]
        assert pwd_n.role == "AXSecureTextField"
        assert pwd_n.value == ""  # Blanked!
        assert pwd_n.bounds is not None and pwd_n.bounds.x == pytest.approx(100.0)
        assert pwd_n.ref_id in driver._ax_ref_cache

        # Test HID verbs: press, hotkey, scroll, drag, paste, spotlight, wait, launch
        assert driver.execute_action(ComputerAction(verb="press", key="return")).success is True
        assert driver.execute_action(ComputerAction(verb="hotkey", keys=("cmd", "c"))).success is True
        assert driver._model_held_modifiers == set()  # Released cleanly after chord

        assert driver.execute_action(
            ComputerAction(verb="scroll", point=NormPoint(500, 500), delta_y=-5, delta_x=2)
        ).success is True
        fake_quartz.CGEventCreateScrollWheelEvent.assert_called()

        assert driver.execute_action(
            ComputerAction(verb="drag", point=NormPoint(100, 100), end_point=NormPoint(400, 400))
        ).success is True
        assert driver.execute_action(ComputerAction(verb="paste", text="hello")).success is True
        assert paste_backend.items["text/plain"] == b"user-clip"

        assert driver.execute_action(ComputerAction(verb="spotlight")).success is True
        assert driver.execute_action(ComputerAction(verb="wait", duration_ms=1)).success is True

        # Model-held modifier tracking & selective release
        assert driver.execute_action(ComputerAction(verb="key_down", key="shift")).success is True
        assert 56 in driver._model_held_modifiers
        driver.release_model_held_modifiers()
        assert driver._model_held_modifiers == set()

        with patch("praisonai.computer.drivers.macos._try_appkit", return_value=None), patch(
            "praisonai.computer.drivers.macos.subprocess.run",
            return_value=subprocess.CompletedProcess(["open"], 0, b"", b""),
        ):
            assert driver.execute_action(ComputerAction(verb="launch", app_name="Notes")).success is True

        driver.close()
        assert ledger.flipped_pids == frozenset()


# ---------------------------------------------------------------------------
# 5. Windows Driver upgrades (real SendInput, UIPI, WindowFromPoint, GDI)
# ---------------------------------------------------------------------------


def test_windows_send_input_real_structs_uipi_and_window_at(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")

    sent_batches: list[list] = []
    last_error_box = [0]
    send_return_override: list[int | None] = [None]

    class FakeUser32:
        def SetThreadDpiAwarenessContext(self, ctx):
            return -2

        def GetSystemMetrics(self, idx):
            return {0: 1920, 1: 1080, 76: 0, 77: 0, 78: 1920, 79: 1080}.get(idx, 0)

        def SendInput(self, count, arr, cb_size):
            sent_batches.append([arr[i] for i in range(count)])
            if send_return_override[0] is not None:
                return send_return_override[0]
            return count

        def WindowFromPoint(self, pt):
            return 101

        def GetAncestor(self, hwnd, flags):
            assert flags == 2
            return 202

        def GetWindowThreadProcessId(self, hwnd, pid_ptr):
            pid_ptr._obj.value = 4321
            return 1

        def GetWindowTextW(self, hwnd, buf, max_len):
            buf.value = "Notepad"
            return len("Notepad")

        def GetDC(self, hwnd):
            return 11

        def ReleaseDC(self, hwnd, hdc):
            return 1

    class FakeKernel32:
        def GetLastError(self):
            return last_error_box[0]

    class FakeGdi32:
        def CreateCompatibleDC(self, hdc):
            return 22

        def CreateCompatibleBitmap(self, hdc, w, h):
            return 33

        def SelectObject(self, hdc, obj):
            return 44

        def BitBlt(self, *args):
            return 1

        def GetDIBits(self, hdc, hbmp, start, lines, buf, bmi_ptr, usage):
            buf.raw = bytes([10, 20, 30, 255] * 4)
            return lines

        def DeleteObject(self, obj):
            return 1

        def DeleteDC(self, hdc):
            return 1

    fake_ct = SimpleNamespace(
        windll=SimpleNamespace(
            user32=FakeUser32(),
            kernel32=FakeKernel32(),
            gdi32=FakeGdi32(),
        )
    )

    driver = WindowsComputerDriver()
    with (
        patch("praisonai.computer.drivers.windows._require_windows", return_value=fake_ct),
        patch.object(driver, "list_displays", return_value=[_sample_geom(1920, 1080)]),
    ):
        # Click invokes real SendInput with 3 INPUT structs (move + down + up)
        r_click = driver.execute_action(ComputerAction(verb="click", point=NormPoint(500, 500)))
        assert r_click.success is True
        assert len(sent_batches[-1]) == 3

        # Type uses UTF-16 KEYEVENTF_UNICODE (2 events per code unit)
        r_type = driver.execute_action(ComputerAction(verb="type", text="Hi"))
        assert r_type.success is True
        assert len(sent_batches[-1]) == 4
        assert sent_batches[-1][0].ki.wScan == ord("H")

        # Hotkey press/release
        r_hk = driver.execute_action(ComputerAction(verb="hotkey", keys=("ctrl", "c")))
        assert r_hk.success is True
        assert len(sent_batches[-1]) == 4

        # Scroll + drag
        assert driver.execute_action(ComputerAction(verb="scroll", delta_y=3)).success is True
        assert driver.execute_action(
            ComputerAction(verb="drag", point=NormPoint(100, 100), end_point=NormPoint(200, 200))
        ).success is True

        # UIPI block: SendInput returns 0 + GetLastError() == 5 -> MUST fail with uipi_access_denied
        send_return_override[0] = 0
        last_error_box[0] = 5
        r_uipi = driver.execute_action(ComputerAction(verb="click", point=NormPoint(500, 500)))
        assert r_uipi.success is False
        assert r_uipi.blocked_reason == "uipi_access_denied"
        assert r_uipi.metadata["uipi_blocked"] is True
        send_return_override[0] = None

        # window_at resolves WindowFromPoint + GetAncestor(GA_ROOT)
        assert driver.window_at(NormPoint(500, 500)) == (4321, "Notepad")

    # GDI capture_frame
    with (
        patch("praisonai.computer.drivers.windows._require_windows", return_value=fake_ct),
        patch.object(driver, "list_displays", return_value=[_sample_geom(2, 2)]),
    ):
        frame = driver.capture_frame()
        assert frame.mime_type == "image/x-raw-bgra"
        assert frame.width == 2 and frame.height == 2
        assert len(frame.image_bytes) == 16


# ---------------------------------------------------------------------------
# 6. Linux Driver upgrades (_NET_ACTIVE_WINDOW, XTest verbs, capture fallback)
# ---------------------------------------------------------------------------


def test_linux_x11_frontmost_xtest_verbs_and_capture(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    xtest_calls: list[tuple] = []

    class FakeWindow:
        def get_full_property(self, atom, _prop_type):
            if atom == "_NET_WM_PID":
                return SimpleNamespace(value=[9001])
            if atom == "_NET_WM_NAME":
                return SimpleNamespace(value=b"Firefox")
            return None

        def get_wm_class(self):
            return ("firefox", "Firefox")

        def get_wm_name(self):
            return "Firefox"

    class FakeRoot:
        def get_full_property(self, atom, _prop_type):
            if atom == "_NET_ACTIVE_WINDOW":
                return SimpleNamespace(value=[0x1234])
            return None

        def get_image(self, x, y, w, h, fmt, mask):
            return SimpleNamespace(data=bytes([1, 2, 3, 255] * (w * h)))

    class FakeDisplay:
        def screen(self):
            return SimpleNamespace(width_in_pixels=1280, height_in_pixels=800, root=FakeRoot())

        def intern_atom(self, name):
            return name

        def create_resource_object(self, kind, wid):
            return FakeWindow()

        def keysym_to_keycode(self, ks):
            return (ks & 0xFF) or 10

        def sync(self):
            pass

        def close(self):
            pass

    fake_xdisplay = SimpleNamespace(Display=FakeDisplay)
    fake_xtest = SimpleNamespace(fake_input=lambda *a, **kw: xtest_calls.append((a, kw)))

    driver = LinuxComputerDriver(env={"XDG_SESSION_TYPE": "x11", "DISPLAY": ":0"})
    with patch.object(driver, "_require_xlib", return_value=(fake_xdisplay, fake_xtest)):
        assert driver.frontmost_app() == (9001, "Firefox")

        assert driver.execute_action(ComputerAction(verb="move", point=NormPoint(500, 500))).success is True
        assert driver.execute_action(ComputerAction(verb="double_click", point=NormPoint(500, 500))).success is True
        assert driver.execute_action(ComputerAction(verb="right_click", point=NormPoint(500, 500))).success is True
        assert driver.execute_action(ComputerAction(verb="scroll", delta_y=2, delta_x=-1)).success is True
        assert driver.execute_action(
            ComputerAction(verb="drag", point=NormPoint(100, 100), end_point=NormPoint(300, 300))
        ).success is True
        assert driver.execute_action(ComputerAction(verb="type", text="Ab")).success is True
        assert driver.execute_action(ComputerAction(verb="press", key="enter")).success is True
        assert driver.execute_action(ComputerAction(verb="hotkey", keys=("ctrl", "l"))).success is True
        assert len(xtest_calls) >= 20

        # XGetImage capture
        frame = driver.capture_frame()
        assert frame.mime_type == "image/x-raw-bgra"
        assert frame.width == 1280 and frame.height == 800

    # Wayland grim capture fallback
    w_driver = LinuxComputerDriver(env={"XDG_SESSION_TYPE": "wayland", "WAYLAND_DISPLAY": "wayland-0"})
    sample_png = encode_raw_to_png(bytes([0, 128, 255] * 4), 2, 2, pixel_format="rgb")
    with (
        patch("praisonai.computer.drivers.linux.shutil.which", side_effect=lambda b: "/usr/bin/grim" if b == "grim" else None),
        patch(
            "praisonai.computer.drivers.linux.subprocess.run",
            return_value=subprocess.CompletedProcess(["grim", "-"], 0, sample_png, b""),
        ),
    ):
        wf = w_driver.capture_frame()
        assert wf.mime_type == "image/png"
        assert wf.width == 2 and wf.height == 2


# ---------------------------------------------------------------------------
# 7. SandboxComputerDriver + create_driver("docker" / "lume")
# ---------------------------------------------------------------------------


def test_sandbox_computer_driver_factory_and_execution():
    d_docker = create_driver("docker", auto_start=False)
    d_lume = create_driver("lume", auto_start=False)
    assert isinstance(d_docker, SandboxComputerDriver) and d_docker.backend == "docker"
    assert isinstance(d_lume, SandboxComputerDriver) and d_lume.backend == "lume"
    assert isinstance(d_docker, ComputerDriverProtocol)

    sample_png = encode_raw_to_png(bytes([50, 100, 150] * 4), 2, 2, pixel_format="rgb")
    sample_b64 = base64.b64encode(sample_png).decode("ascii")

    commands_seen: list[str] = []
    fake_sb = MagicMock()
    fake_sb.config = SimpleNamespace(width=1280, height=800)
    fake_sb.get_status.return_value = {"running": True}
    fake_sb.start = AsyncMock(return_value="cid-1")
    fake_sb.stop = AsyncMock(return_value=None)

    async def _fake_run(cmd, timeout=15.0):
        commands_seen.append(cmd)
        if "base64" in cmd:
            return SimpleNamespace(exit_code=0, stdout=sample_b64, stderr="")
        if "getactivewindow" in cmd:
            return SimpleNamespace(exit_code=0, stdout="555|Chromium\n", stderr="")
        return SimpleNamespace(exit_code=0, stdout="ok", stderr="")

    fake_sb.run_command = _fake_run

    driver = SandboxComputerDriver(backend="docker", sandbox=fake_sb)
    displays = driver.list_displays()
    assert displays[0].width_px == 1280 and displays[0].height_px == 800

    frame = driver.capture_frame()
    assert frame.mime_type == "image/png"
    assert frame.width == 2 and frame.height == 2

    r1 = driver.execute_action(ComputerAction(verb="click", point=NormPoint(500, 500)))
    assert r1.success is True
    assert "xdotool mousemove" in commands_seen[-1]

    # Shell metacharacters are safely shlex-quoted!
    r2 = driver.execute_action(ComputerAction(verb="type", text="hello; rm -rf /"))
    assert r2.success is True
    assert "'hello; rm -rf /'" in commands_seen[-1]

    assert driver.frontmost_app() == (555, "Chromium")
    driver.close()
    fake_sb.stop.assert_awaited_once()


# ---------------------------------------------------------------------------
# 8. Privacy: FrameGuard and redact_error_text
# ---------------------------------------------------------------------------


def test_frame_guard_fail_closed_and_hold_timer():
    now = [0.0]
    guard = FrameGuard(max_outside_lit_ratio=0.005, max_held_s=2.0, clock=lambda: now[0])
    scope_rect = NormRect(0.0, 0.0, 500.0, 1000.0)  # Left half allowed

    # Build 20x10 frame: left half white, right half black -> allowed
    clean = bytearray(20 * 10 * 3)
    for y in range(10):
        for x in range(10):
            off = (y * 20 + x) * 3
            clean[off : off + 3] = b"\xff\xff\xff"

    # Unscoped always allowed
    assert guard.verify_app_scoped_frame(clean, 20, 10, (), app_scope=None).allowed is True

    # Scoped with no allowed_rects -> fail closed!
    v_empty = guard.verify_app_scoped_frame(clean, 20, 10, (), app_scope=("Safari",))
    assert v_empty.allowed is False
    assert v_empty.reason == "no_allowed_rects"

    # Scoped with clean dark outside -> allowed & resets hold timer
    v_ok = guard.verify_app_scoped_frame(clean, 20, 10, (scope_rect,), app_scope=("Safari",))
    assert v_ok.allowed is True
    assert v_ok.outside_lit_ratio == 0.0

    # Paint 5 lit pixels in right half (5/100 = 5% > 0.5%) -> fail closed!
    leaked = bytearray(clean)
    for x in range(12, 17):
        off = (5 * 20 + x) * 3
        leaked[off : off + 3] = b"\xff\xff\xff"

    now[0] = 10.0
    v_leak1 = guard.verify_app_scoped_frame(leaked, 20, 10, (scope_rect,), app_scope=("Safari",))
    assert v_leak1.allowed is False
    assert v_leak1.reason == "lit_outside_app_scope"
    assert v_leak1.outside_lit_ratio == pytest.approx(0.05)

    # Hold exceeds max_held_s (2.0s) -> transitions to app_scope_hold_exceeded
    now[0] = 12.5
    v_leak2 = guard.verify_app_scoped_frame(leaked, 20, 10, (scope_rect,), app_scope=("Safari",))
    assert v_leak2.allowed is False
    assert v_leak2.reason == "app_scope_hold_exceeded"
    assert v_leak2.held_s == pytest.approx(2.5)


def test_redact_error_text_strips_urls_and_env_secrets_preserving_support_ids():
    fake_env = {
        "MY_CUSTOM_API_SECRET": "ultra_secret_value_998877",
        "SHORT_KEY": "abc",  # len < 8 -> not scrubbed
        "HOME": "/Users/developer",  # non-secret key -> not scrubbed
    }
    raw_err = (
        "HTTP 502 from https://api.vendor.com:8443/v1/private/org/42?api_key=leak123#frag "
        "using ultra_secret_value_998877 (req_9f8e7d6c5b4a cf-ray: 8a1b2c3d4e5f-SJC)"
    )
    redacted = redact_error_text(raw_err, env=fake_env)

    # URL path/query stripped, host kept
    assert "https://api.vendor.com:8443" in redacted
    assert "/v1/private/org/42" not in redacted
    assert "leak123" not in redacted
    # Env secret value scrubbed
    assert "ultra_secret_value_998877" not in redacted
    assert REDACTED_PLACEHOLDER in redacted
    # Support IDs preserved!
    assert "req_9f8e7d6c5b4a" in redacted
    assert "cf-ray: 8a1b2c3d4e5f-SJC" in redacted


# ---------------------------------------------------------------------------
# 9. Driver Bug-Fix Regression Tests (macOS, Windows, Linux, Sandbox, Paste)
# ---------------------------------------------------------------------------


def test_macos_layout_fence_display_id_stale_ax_ref_post_to_pid_drag_and_app_scope(
    monkeypatch,
):
    monkeypatch.setattr(sys, "platform", "darwin")
    import re

    posted_hid: list[tuple] = []
    posted_pid: list[tuple] = []

    fake_quartz = MagicMock()
    fake_quartz.kCGEventSourceStatePrivate = 1
    fake_quartz.kCGHIDEventTap = 0
    fake_quartz.kCGEventLeftMouseDown = 1
    fake_quartz.kCGEventLeftMouseUp = 2
    fake_quartz.kCGEventRightMouseDown = 3
    fake_quartz.kCGEventRightMouseUp = 4
    fake_quartz.kCGEventMouseMoved = 5
    fake_quartz.kCGEventLeftMouseDragged = 6
    fake_quartz.kCGMouseButtonLeft = 0
    fake_quartz.kCGMouseButtonRight = 1
    fake_quartz.kCGMouseEventClickState = 1
    fake_quartz.CGDisplayCreateImage.return_value = object()
    fake_quartz.CGImageGetWidth.return_value = 4
    fake_quartz.CGImageGetHeight.return_value = 4
    fake_quartz.CGDataProviderCopyData.return_value = bytes([1, 2, 3, 255] * 16)

    def _create_mouse(src, ev_type, pos, btn):
        return {"type": ev_type, "pos": pos, "btn": btn}

    fake_quartz.CGEventCreateMouseEvent.side_effect = _create_mouse
    fake_quartz.CGEventPost.side_effect = lambda tap, ev: posted_hid.append((tap, ev))
    fake_quartz.CGEventPostToPid.side_effect = lambda pid, ev: posted_pid.append((pid, ev))

    btn_elem = {
        "AXRole": "AXButton",
        "AXTitle": "Submit",
        "AXPosition": (100.0, 100.0),
        "AXSize": (200.0, 50.0),
        "AXEnabled": True,
        "AXChildren": (),
    }
    win_elem = {
        "AXRole": "AXWindow",
        "AXTitle": "Main",
        "AXPosition": (0.0, 0.0),
        "AXSize": (1000.0, 1000.0),
        "AXChildren": (btn_elem,),
    }
    app_elem = {"AXWindows": (win_elem,), "AXManualAccessibility": False}

    class FakeAX:
        def __init__(self) -> None:
            self.pressed: list[object] = []

        def AXUIElementCreateApplication(self, pid):
            return app_elem

        def AXUIElementCopyAttributeValue(self, elem, attr, _):
            if isinstance(elem, dict) and attr in elem:
                return (0, elem[attr])
            return (-25212, None)

        def AXUIElementSetAttributeValue(self, elem, attr, val):
            elem[attr] = val
            return 0

        def AXUIElementPerformAction(self, elem, action_name):
            self.pressed.append((elem, action_name))
            return 0

    fake_ax = FakeAX()
    ledger = ManualAccessibilityLedger(ax_module=fake_ax, register_atexit=False)
    driver = MacOSComputerDriver(manual_ax_ledger=ledger)

    disp_a = DisplayGeometry(
        display_id="1", x=0.0, y=0.0, width_pt=1000.0, height_pt=1000.0,
        width_px=1000, height_px=1000, scale_factor=1.0, is_primary=True,
    )
    disp_b = DisplayGeometry(
        display_id="2", x=1000.0, y=0.0, width_pt=1000.0, height_pt=1000.0,
        width_px=1000, height_px=1000, scale_factor=1.0, is_primary=False,
    )
    active_displays = [[disp_a, disp_b]]

    with (
        patch("praisonai.computer.drivers.macos._try_quartz", return_value=fake_quartz),
        patch("praisonai.computer.drivers.macos._try_ax", return_value=fake_ax),
        patch.object(driver, "list_displays", side_effect=lambda: list(active_displays[0])),
    ):
        # 1. app_scope non-empty fails closed with PermissionError
        with pytest.raises(PermissionError, match="app_scope"):
            driver.capture_frame(app_scope=("Safari",))

        # 2. Layout-bound generation_id + display_id targeting secondary display
        frame = driver.capture_frame(display_id="2")
        gen1 = frame.generation_id
        posted_hid.clear()
        r_disp2 = driver.execute_action(
            ComputerAction(
                verb="click",
                point=NormPoint(500.0, 500.0),
                generation_id=gen1,
                metadata={"display_id": "2"},
            )
        )
        assert r_disp2.success is True
        # Secondary display starts at x=1000.0 -> center is ~1500.0, NOT 500.0!
        assert posted_hid[0][1]["pos"][0] > 1400.0

        # Changing display geometry invalidates gen1 with stale_fence=True!
        active_displays[0] = [
            DisplayGeometry(
                display_id="1", x=0.0, y=0.0, width_pt=1920.0, height_pt=1080.0,
                width_px=1920, height_px=1080, scale_factor=1.0, is_primary=True,
            )
        ]
        stale_res = driver.execute_action(
            ComputerAction(verb="click", point=NormPoint(500.0, 500.0), generation_id=gen1)
        )
        assert stale_res.success is False
        assert stale_res.stale_fence is True
        assert driver.fence.current_generation > gen1

        # 3. Snapshot-scoped AX refs (ax-<pid>-s<snap>-n<idx>) + stale/mismatched ref blocks fallthrough
        t1 = driver.snapshot_a11y(pid=42)
        btn_ref_1 = t1.nodes[0].children[0].ref_id
        assert re.match(r"^ax-42-s1-n\d+$", btn_ref_1)

        # Second snapshot increments snap counter & invalidates snap 1 ref
        t2 = driver.snapshot_a11y(pid=42)
        btn_ref_2 = t2.nodes[0].children[0].ref_id
        assert re.match(r"^ax-42-s2-n\d+$", btn_ref_2)
        assert btn_ref_2 != btn_ref_1

        posted_hid.clear()
        stale_ax = driver.execute_action(
            ComputerAction(verb="click", target_ref=btn_ref_1, point=NormPoint(200.0, 125.0))
        )
        assert stale_ax.success is False
        assert stale_ax.blocked_reason == "stale_ax_ref"
        assert stale_ax.metadata.get("attempted") is True
        assert posted_hid == []  # NEVER falls through to blind pointer click!

        # Mutating element title makes current ref stale too
        btn_elem["AXTitle"] = "Delete Everything"
        mismatch_ax = driver.execute_action(
            ComputerAction(verb="click", target_ref=btn_ref_2, point=NormPoint(200.0, 125.0))
        )
        assert mismatch_ax.success is False
        assert mismatch_ax.blocked_reason == "stale_ax_ref"
        assert posted_hid == []

        # 4. _rung_post_to_pid rejects move/drag/scroll with target_pid and NEVER falls back to HID!
        for bad_verb in ("move", "drag", "scroll"):
            posted_hid.clear()
            posted_pid.clear()
            res_bad = driver.execute_action(
                ComputerAction(
                    verb=bad_verb,
                    point=NormPoint(100.0, 100.0),
                    end_point=NormPoint(300.0, 300.0),
                    delta_y=3,
                    target_pid=42,
                )
            )
            assert res_bad.success is False
            assert res_bad.blocked_reason == "unsupported_background_verb"
            assert posted_pid == []
            assert posted_hid == []

        # 5. Drag validates steps BEFORE MouseDown AND guarantees MouseUp in finally!
        posted_hid.clear()
        bad_drag = driver.execute_action(
            ComputerAction(
                verb="drag",
                point=NormPoint(100.0, 100.0),
                end_point=NormPoint(400.0, 400.0),
                metadata={"steps": "not-an-int"},
            )
        )
        assert bad_drag.success is False
        assert bad_drag.blocked_reason == "invalid_drag_steps"
        assert posted_hid == []  # Zero MouseDown posted!

        # Simulate crash during kCGEventLeftMouseDragged -> MouseUp MUST still be posted!
        posted_hid.clear()
        drag_count = [0]

        def _flaky_post(tap, ev):
            posted_hid.append((tap, ev))
            if ev["type"] == fake_quartz.kCGEventLeftMouseDragged:
                drag_count[0] += 1
                if drag_count[0] == 2:
                    raise RuntimeError("drag_mid_flight_error")

        fake_quartz.CGEventPost.side_effect = _flaky_post
        with pytest.raises(RuntimeError, match="drag_mid_flight_error"):
            driver.execute_action(
                ComputerAction(
                    verb="drag",
                    point=NormPoint(100.0, 100.0),
                    end_point=NormPoint(400.0, 400.0),
                    metadata={"steps": 4},
                )
            )
        posted_types = [ev["type"] for _, ev in posted_hid]
        assert posted_types[0] == fake_quartz.kCGEventLeftMouseDown
        assert posted_types[-1] == fake_quartz.kCGEventLeftMouseUp


def test_windows_physical_coords_gdi_deselect_post_message_and_fence(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")

    call_log: list[tuple] = []
    sent_batches: list[list] = []
    post_msgs: list[tuple] = []
    window_from_pt_args: list[tuple[int, int]] = []
    owner_pid_box = [4321]
    screen_to_client_ok = [1]
    screen_to_client_offset = [(100, 200)]
    dibits_return_override: list[int | None] = [None]

    class FakeUser32:
        def SetThreadDpiAwarenessContext(self, ctx):
            return -2

        def GetSystemMetrics(self, idx):
            # 2x DPI monitor: physical 1920x1080 (logical 960x540)
            return {0: 1920, 1: 1080, 76: 0, 77: 0, 78: 1920, 79: 1080}.get(idx, 0)

        def SendInput(self, count, arr, cb_size):
            sent_batches.append([arr[i] for i in range(count)])
            return count

        def WindowFromPoint(self, pt):
            window_from_pt_args.append((pt.x, pt.y))
            return 101

        def GetAncestor(self, hwnd, flags):
            return 202

        def GetWindowThreadProcessId(self, hwnd, pid_ptr):
            pid_ptr._obj.value = owner_pid_box[0]
            return 77

        def GetWindowTextW(self, hwnd, buf, max_len):
            buf.value = "Editor"
            return len("Editor")

        def ScreenToClient(self, hwnd, pt_ptr):
            if not screen_to_client_ok[0]:
                return 0
            ox, oy = screen_to_client_offset[0]
            pt_ptr._obj.x -= ox
            pt_ptr._obj.y -= oy
            return 1

        def PostMessageW(self, hwnd, msg, wparam, lparam):
            post_msgs.append((hwnd, msg, wparam, lparam))
            return 1

        def GetDC(self, hwnd):
            return 11

        def ReleaseDC(self, hwnd, hdc):
            return 1

    class FakeKernel32:
        def GetLastError(self):
            return 0

    class FakeGdi32:
        def CreateCompatibleDC(self, hdc):
            return 22

        def CreateCompatibleBitmap(self, hdc, w, h):
            return 33

        def SelectObject(self, hdc, obj):
            call_log.append(("SelectObject", hdc, obj))
            return 44 if obj == 33 else 33

        def BitBlt(self, *args):
            call_log.append(("BitBlt",))
            return 1

        def GetDIBits(self, hdc, hbmp, start, lines, buf, bmi_ptr, usage):
            call_log.append(("GetDIBits", lines))
            buf.raw = bytes([1, 2, 3, 255] * 4)
            return dibits_return_override[0] if dibits_return_override[0] is not None else lines

        def DeleteObject(self, obj):
            return 1

        def DeleteDC(self, hdc):
            return 1

    fake_ct = SimpleNamespace(
        windll=SimpleNamespace(
            user32=FakeUser32(),
            kernel32=FakeKernel32(),
            gdi32=FakeGdi32(),
        )
    )

    # 2x DPI display: logical 960x540, physical 1920x1080
    hidpi_disp = DisplayGeometry(
        display_id="win-0", x=0.0, y=0.0,
        width_pt=960.0, height_pt=540.0,
        width_px=1920, height_px=1080,
        scale_factor=2.0, is_primary=True,
    )
    active_displays = [[hidpi_disp]]
    driver = WindowsComputerDriver()

    with (
        patch("praisonai.computer.drivers.windows._require_windows", return_value=fake_ct),
        patch.object(driver, "list_displays", side_effect=lambda: list(active_displays[0])),
    ):
        # 1. app_scope non-empty fails closed with PermissionError
        with pytest.raises(PermissionError, match="app_scope"):
            driver.capture_frame(app_scope=("Notepad",))

        # 2. Physical pixel consistency under 2x DPI in _point_to_vdesk and window_at
        sent_batches.clear()
        res_click = driver.execute_action(
            ComputerAction(verb="click", point=NormPoint(500.0, 500.0))
        )
        assert res_click.success is True
        move_ev = sent_batches[-1][0].mi
        # Center of 1920x1080 virtual desktop -> ~32768, NOT ~16384!
        assert 32700 <= move_ev.dx <= 32850
        assert 32700 <= move_ev.dy <= 32850

        window_from_pt_args.clear()
        assert driver.window_at(NormPoint(500.0, 500.0)) == (4321, "Editor")
        # Physical center of 1920x1080 is (960, 540), NOT logical (480, 270)!
        assert 958 <= window_from_pt_args[-1][0] <= 962
        assert 538 <= window_from_pt_args[-1][1] <= 542

        # 3. _rung_post_message: unsupported verb blocked without SendInput fallback
        sent_batches.clear()
        post_msgs.clear()
        r_bad_verb = driver.execute_action(
            ComputerAction(
                verb="move", point=NormPoint(500.0, 500.0),
                target_pid=4321, metadata={"hwnd": 202},
            )
        )
        assert r_bad_verb.success is False
        assert r_bad_verb.blocked_reason == "unsupported_background_verb"
        assert sent_batches == [] and post_msgs == []

        # 4. _rung_post_message: owner PID mismatch rejected without SendInput fallback
        owner_pid_box[0] = 9999
        r_pid_mismatch = driver.execute_action(
            ComputerAction(
                verb="click", point=NormPoint(500.0, 500.0),
                target_pid=4321, metadata={"hwnd": 202},
            )
        )
        assert r_pid_mismatch.success is False
        assert r_pid_mismatch.blocked_reason == "hwnd_pid_mismatch"
        assert sent_batches == [] and post_msgs == []

        # 5. _rung_post_message: ScreenToClient conversion (including negative client coords) & error check
        owner_pid_box[0] = 4321
        screen_to_client_offset[0] = (1000, 600)  # -> negative client coords (-40, -60)
        r_pm = driver.execute_action(
            ComputerAction(
                verb="click", point=NormPoint(500.0, 500.0),
                target_pid=4321, metadata={"hwnd": 202},
            )
        )
        assert r_pm.success is True
        assert r_pm.delivered_via == "win32_post_message"
        expected_cx = r_pm.metadata["client_x"]
        expected_cy = r_pm.metadata["client_y"]
        assert expected_cx < 0 and expected_cy < 0
        expected_lparam = ((expected_cy & 0xFFFF) << 16) | (expected_cx & 0xFFFF)
        assert post_msgs[-1][3] == expected_lparam

        screen_to_client_ok[0] = 0
        r_stc_fail = driver.execute_action(
            ComputerAction(
                verb="click", point=NormPoint(500.0, 500.0),
                target_pid=4321, metadata={"hwnd": 202},
            )
        )
        assert r_stc_fail.success is False
        assert r_stc_fail.blocked_reason == "screen_to_client_failed"
        screen_to_client_ok[0] = 1

        # 6. GetDIBits: SelectObject(hdc_mem, old_obj) called AFTER BitBlt and BEFORE GetDIBits,
        #    and partial scanline return raises RuntimeError!
        active_displays[0] = [_sample_geom(2, 2)]
        call_log.clear()
        f_gdi = driver.capture_frame()
        assert f_gdi.width == 2 and f_gdi.height == 2
        ops = [entry[0] for entry in call_log]
        assert ops == ["SelectObject", "BitBlt", "SelectObject", "GetDIBits"]
        assert call_log[2] == ("SelectObject", 22, 44)  # restored old_obj BEFORE GetDIBits!

        # Layout-bound generation_id invalidates when displays change
        gen_gdi = f_gdi.generation_id
        active_displays[0] = [_sample_geom(1280, 720)]
        r_stale = driver.execute_action(
            ComputerAction(verb="click", point=NormPoint(500.0, 500.0), generation_id=gen_gdi)
        )
        assert r_stale.success is False
        assert r_stale.stale_fence is True

        # Partial scanline count (1 != 2) raises RuntimeError (and no mss installed)
        active_displays[0] = [_sample_geom(2, 2)]
        dibits_return_override[0] = 1
        with patch.dict(sys.modules, {"mss": None}):
            with pytest.raises(RuntimeError, match="expected 2 scanlines, got 1"):
                driver.capture_frame()


def test_linux_save_token_dir_perms_atomic_and_app_scope_for_linux_and_sandbox(
    tmp_path, monkeypatch
):
    import stat
    from praisonai.computer.drivers.linux import WaylandPortalStore

    # 1. Pre-existing caller-owned parent dir keeps its permissions (0o755)
    existing_parent = tmp_path / "caller_owned"
    existing_parent.mkdir(mode=0o755)
    os.chmod(existing_parent, 0o755)
    store_existing = WaylandPortalStore(path=existing_parent / "token")
    store_existing.save_token("tok-1")
    assert stat.S_IMODE(os.stat(existing_parent).st_mode) == 0o755
    assert stat.S_IMODE(os.stat(existing_parent / "token").st_mode) == 0o600
    assert store_existing.load_token() == "tok-1"

    # 2. Newly created subdirectory gets 0o700 while existing parent stays 0o755
    new_subdir = existing_parent / "created_by_store"
    store_new = WaylandPortalStore(path=new_subdir / "token")
    store_new.save_token("tok-2")
    assert stat.S_IMODE(os.stat(existing_parent).st_mode) == 0o755
    assert stat.S_IMODE(os.stat(new_subdir).st_mode) == 0o700
    assert stat.S_IMODE(os.stat(new_subdir / "token").st_mode) == 0o600
    assert store_new.load_token() == "tok-2"

    # 3. LinuxComputerDriver and SandboxComputerDriver fail closed on non-empty app_scope
    monkeypatch.setattr(sys, "platform", "linux")
    linux_drv = LinuxComputerDriver(env={"XDG_SESSION_TYPE": "x11", "DISPLAY": ":0"})
    with pytest.raises(PermissionError, match="app_scope"):
        linux_drv.capture_frame(app_scope=("Firefox",))

    sb_drv = SandboxComputerDriver(backend="docker", auto_start=False)
    with pytest.raises(PermissionError, match="app_scope"):
        sb_drv.capture_frame(app_scope=("Chromium",))


def test_paste_windows_64bit_prototypes_hwnd_formats_linux_mime_and_atomic_guard():
    import ctypes
    from praisonai.computer.drivers.paste import (
        ClipboardPasteError,
        LinuxClipboardBackend,
        WindowsClipboardBackend,
    )

    assert SENTINEL_MIME_TYPE == "application/x-praisonai-paste-sentinel"

    # --- A. WindowsClipboardBackend: 64-bit argtypes/restype, HWND_MESSAGE, EnumClipboardFormats ---
    class _FnStub:
        def __init__(self, impl):
            self._impl = impl
            self.argtypes = None
            self.restype = None

        def __call__(self, *args):
            return self._impl(*args)

    clipboard_store: dict[int, bytes] = {
        13: ("prior-text\x00").encode("utf-16-le"),  # CF_UNICODETEXT
        49300: b"<b>prior-html</b>",                  # custom HTML format
    }
    alloc_mem: dict[int, bytearray] = {}
    next_handle = [0x1_0000_0000]  # >32-bit pointer address!
    opened_hwnds: list[object] = []
    empty_return = [1]
    is_open = [False]
    sfmt_id = 49999

    def _create_window(*args):
        return 0x2_0000_0001  # 64-bit HWND_MESSAGE handle

    def _open_cb(hwnd):
        opened_hwnds.append(hwnd)
        is_open[0] = True
        return 1

    def _close_cb():
        is_open[0] = False
        return 1

    def _empty_cb():
        if not empty_return[0]:
            return 0
        clipboard_store.clear()
        return 1

    def _enum_fmts(cur):
        fmts = sorted(clipboard_store.keys())
        if cur == 0:
            return fmts[0] if fmts else 0
        for f in fmts:
            if f > cur:
                return f
        return 0

    def _get_cb_data(fmt):
        raw = clipboard_store.get(fmt)
        if raw is None:
            return 0
        h = next_handle[0]
        next_handle[0] += 0x100
        alloc_mem[h] = bytearray(raw)
        return h

    def _global_alloc(flags, size):
        h = next_handle[0]
        next_handle[0] += 0x100
        alloc_mem[h] = bytearray(size)
        return h

    def _set_cb_data(fmt, hmem):
        clipboard_store[fmt] = bytes(alloc_mem[hmem])
        return hmem

    fake_user32 = SimpleNamespace(
        RegisterClipboardFormatW=_FnStub(lambda name: sfmt_id),
        OpenClipboard=_FnStub(_open_cb),
        CloseClipboard=_FnStub(_close_cb),
        EmptyClipboard=_FnStub(_empty_cb),
        IsClipboardFormatAvailable=_FnStub(lambda fmt: 1 if fmt in clipboard_store else 0),
        GetClipboardData=_FnStub(_get_cb_data),
        SetClipboardData=_FnStub(_set_cb_data),
        EnumClipboardFormats=_FnStub(_enum_fmts),
        CreateWindowExW=_FnStub(_create_window),
        DestroyWindow=_FnStub(lambda hwnd: 1),
    )
    fake_kernel32 = SimpleNamespace(
        GlobalAlloc=_FnStub(_global_alloc),
        GlobalLock=_FnStub(lambda h: h if h in alloc_mem else 0),
        GlobalUnlock=_FnStub(lambda h: 1),
        GlobalFree=_FnStub(lambda h: 0),
        GlobalSize=_FnStub(lambda h: len(alloc_mem.get(h, b""))),
    )
    fake_ct = SimpleNamespace(
        c_void_p=ctypes.c_void_p,
        c_wchar_p=ctypes.c_wchar_p,
        c_uint=ctypes.c_uint,
        c_int=ctypes.c_int,
        c_size_t=ctypes.c_size_t,
        windll=SimpleNamespace(user32=fake_user32, kernel32=fake_kernel32),
        wstring_at=lambda ptr: bytes(alloc_mem[ptr]).decode("utf-16-le").rstrip("\x00"),
        string_at=lambda ptr, sz: bytes(alloc_mem[ptr][:sz]),
        memmove=lambda dst, src, n: alloc_mem[dst].__setitem__(slice(0, n), src[:n]),
    )

    win_backend = WindowsClipboardBackend(ctypes_mod=fake_ct)
    snap = win_backend.snapshot()
    # Verify all 64-bit pointer-safe restypes were configured!
    assert fake_user32.GetClipboardData.restype is ctypes.c_void_p
    assert fake_user32.SetClipboardData.restype is ctypes.c_void_p
    assert fake_kernel32.GlobalAlloc.restype is ctypes.c_void_p
    assert fake_kernel32.GlobalLock.restype is ctypes.c_void_p
    assert fake_kernel32.GlobalFree.restype is ctypes.c_void_p
    assert fake_kernel32.GlobalSize.restype is ctypes.c_size_t
    assert fake_user32.EnumClipboardFormats.restype is ctypes.c_uint
    # Never calls OpenClipboard(0) — uses owned HWND_MESSAGE handle!
    assert opened_hwnds and all(h == 0x2_0000_0001 for h in opened_hwnds)
    # Snapshotted BOTH CF_UNICODETEXT and custom HTML format!
    assert dict(snap)[49300] == b"<b>prior-html</b>"

    # Write + atomic restore_if_owned restores BOTH formats!
    win_backend.write_text_with_sentinel("pasted", "tok-abc")
    assert win_backend.read_sentinel() == "tok-abc"
    assert win_backend.restore_if_owned("tok-abc", snap) is True
    assert clipboard_store[49300] == b"<b>prior-html</b>"
    assert sfmt_id not in clipboard_store

    # EmptyClipboard returning 0 raises ClipboardPasteError
    empty_return[0] = 0
    with pytest.raises(ClipboardPasteError, match="EmptyClipboard failed"):
        win_backend.write_text_with_sentinel("x", "tok-fail")
    empty_return[0] = 1

    # Non-HGLOBAL format (CF_BITMAP=2) fails closed BEFORE EmptyClipboard!
    clipboard_store[2] = b"gdi-bitmap"
    with pytest.raises(ClipboardPasteError, match="non-HGLOBAL"):
        win_backend.snapshot()
    win_backend.close()

    # --- B. LinuxClipboardBackend: fail-closed snapshot, empty distinction, custom MIME sentinel ---
    lin_backend = LinuxClipboardBackend(timeout_s=1.0)
    lin_backend._is_wayland = True

    with patch("praisonai.computer.drivers.paste.shutil.which", return_value="/usr/bin/wl-tool"):
        # Nonzero exit with real error -> raises ClipboardPasteError (never returns b"")
        with patch(
            "praisonai.computer.drivers.paste.subprocess.run",
            return_value=subprocess.CompletedProcess(["wl-paste"], 1, b"", b"Failed to connect to display"),
        ):
            with pytest.raises(ClipboardPasteError, match="wl-paste snapshot failed"):
                lin_backend.snapshot()

        # Genuinely empty clipboard -> returns None cleanly
        with patch(
            "praisonai.computer.drivers.paste.subprocess.run",
            return_value=subprocess.CompletedProcess(["wl-paste"], 1, b"", b"Nothing is copied"),
        ):
            assert lin_backend.snapshot() is None

        # write_text_with_sentinel writes ONLY text in ONE wl-copy call (never a second
        # sentinel-only call that would wipe the Wayland selection!) and verifies SHA-256
        # ownership in read_sentinel() / restore_if_owned().
        live_clip = [b"prior-user-clip"]
        wl_copy_calls: list[tuple[list[str], bytes | None]] = []

        def _fake_linux_wayland_sub(cmd, **kwargs):
            if cmd[0] == "wl-copy":
                wl_copy_calls.append((list(cmd), kwargs.get("input")))
                if kwargs.get("input") == b"fail-restore":
                    return subprocess.CompletedProcess(cmd, 1, b"", b"copy error")
                live_clip[0] = b"" if "--clear" in cmd else (kwargs.get("input") or b"")
                return subprocess.CompletedProcess(cmd, 0, b"", b"")
            if cmd[0] == "wl-paste":
                return subprocess.CompletedProcess(cmd, 0, live_clip[0], b"")
            return subprocess.CompletedProcess(cmd, 0, b"", b"")

        with patch("praisonai.computer.drivers.paste.subprocess.run", side_effect=_fake_linux_wayland_sub):
            # Before writing, read_sentinel fails closed with None
            assert lin_backend.read_sentinel() is None

            lin_backend.write_text_with_sentinel("hello pasted", "tok-linux")
            # Invoked ONCE with the exact pasted text — NOT overwritten by a sentinel-only call!
            assert len(wl_copy_calls) == 1
            assert wl_copy_calls[0][1] == b"hello pasted"
            assert SENTINEL_MIME_TYPE not in wl_copy_calls[0][0]
            assert live_clip[0] == b"hello pasted"
            assert lin_backend.read_sentinel() == "tok-linux"

            # Concurrent user copy invalidates ownership and fails closed without clobbering!
            live_clip[0] = b"user-copied-secret"
            assert lin_backend.read_sentinel() is None
            assert lin_backend.restore_if_owned("tok-linux", b"prior-user-clip") is False
            assert live_clip[0] == b"user-copied-secret"
            assert len(wl_copy_calls) == 1  # No restore write occurred!

            # Re-write with untouched clipboard -> restore_if_owned succeeds cleanly
            wl_copy_calls.clear()
            lin_backend.write_text_with_sentinel("second paste", "tok-linux-2")
            assert len(wl_copy_calls) == 1
            assert wl_copy_calls[0][1] == b"second paste"
            assert lin_backend.restore_if_owned("tok-linux-2", b"restored-ok") is True
            assert live_clip[0] == b"restored-ok"
            assert lin_backend.read_sentinel() is None

            with pytest.raises(ClipboardPasteError, match="wl-copy restore failed"):
                lin_backend.restore(b"fail-restore")

    # X11 xclip backend: ALSO invokes xclip ONCE with pasted text and verifies SHA-256 ownership
    x11_backend = LinuxClipboardBackend(timeout_s=1.0)
    x11_backend._is_wayland = False
    x11_live = [b"x11-original"]
    xclip_writes: list[tuple[list[str], bytes | None]] = []

    def _fake_xclip_sub(cmd, **kwargs):
        if cmd[0] == "xclip" and "-i" in cmd:
            xclip_writes.append((list(cmd), kwargs.get("input")))
            x11_live[0] = kwargs.get("input") or b""
            return subprocess.CompletedProcess(cmd, 0, b"", b"")
        if cmd[0] == "xclip" and "-o" in cmd:
            return subprocess.CompletedProcess(cmd, 0, x11_live[0], b"")
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    with (
        patch("praisonai.computer.drivers.paste.shutil.which", return_value="/usr/bin/xclip"),
        patch("praisonai.computer.drivers.paste.subprocess.run", side_effect=_fake_xclip_sub),
    ):
        x11_backend.write_text_with_sentinel("x11 text", "tok-x11")
        assert len(xclip_writes) == 1
        assert xclip_writes[0][1] == b"x11 text"
        assert SENTINEL_MIME_TYPE not in xclip_writes[0][0]
        assert x11_backend.read_sentinel() == "tok-x11"
        assert x11_backend.restore_if_owned("tok-x11", b"x11-original") is True
        assert x11_live[0] == b"x11-original"

    # --- C. UUIDPasteGuard: restored=False when restore fails; deadline checked before write ---
    class _FailingRestoreBackend(InMemoryClipboardBackend):
        def restore_if_owned(self, sentinel: str, snapshot):
            return False

    fail_b = _FailingRestoreBackend("orig")
    g_fail = UUIDPasteGuard(backend=fail_b, timeout_s=1.0, restore_delay_s=0.0)
    r_fail = g_fail.paste("hello", lambda: None)
    assert r_fail.pasted is True
    assert r_fail.restored is False  # NEVER lies about restored=True!

    now = [100.0]

    class _DeadlineAdvancingBackend(InMemoryClipboardBackend):
        def __init__(self):
            super().__init__("untouched")
            self.writes = 0

        def snapshot(self):
            now[0] += 1.5  # Exceeds 1.0s deadline before clipboard mutation
            return super().snapshot()

        def write_text_with_sentinel(self, text: str, sentinel: str) -> None:
            self.writes += 1
            super().write_text_with_sentinel(text, sentinel)

    slow_b = _DeadlineAdvancingBackend()
    g_dead = UUIDPasteGuard(backend=slow_b, timeout_s=1.0, restore_delay_s=0.0)
    with patch("praisonai.computer.drivers.paste.time.monotonic", side_effect=lambda: now[0]):
        r_dead = g_dead.paste("never-write", lambda: None)
    assert r_dead.success is False
    assert r_dead.pasted is False
    assert r_dead.reason == "deadline_exceeded"
    assert slow_b.writes == 0
    assert slow_b.items["text/plain"] == b"untouched"


def test_macos_ax_diff_adopts_latest_snapshot_ref_id_and_rejects_stale_obs1(monkeypatch):
    """Consecutive macOS observations + AXDiffEngine.diff() yield clickable live ref_ids while old refs stay stale."""
    monkeypatch.setattr(sys, "platform", "darwin")

    posted_hid: list[tuple] = []
    fake_quartz = MagicMock()
    fake_quartz.CGEventPost.side_effect = lambda tap, ev: posted_hid.append((tap, ev))

    btn_elem = {
        "AXRole": "AXButton",
        "AXTitle": "Submit",
        "AXPosition": (100.0, 100.0),
        "AXSize": (200.0, 50.0),
        "AXEnabled": True,
        "AXChildren": (),
    }
    win_elem = {
        "AXRole": "AXWindow",
        "AXTitle": "Main",
        "AXPosition": (0.0, 0.0),
        "AXSize": (1000.0, 1000.0),
        "AXChildren": (btn_elem,),
    }
    app_elem = {"AXWindows": (win_elem,), "AXManualAccessibility": False}

    class FakeAX:
        def __init__(self) -> None:
            self.pressed: list[tuple] = []

        def AXUIElementCreateApplication(self, pid):
            return app_elem

        def AXUIElementCopyAttributeValue(self, elem, attr, _):
            if isinstance(elem, dict) and attr in elem:
                return (0, elem[attr])
            return (-25212, None)

        def AXUIElementSetAttributeValue(self, elem, attr, val):
            elem[attr] = val
            return 0

        def AXUIElementPerformAction(self, elem, action_name):
            self.pressed.append((elem, action_name))
            return 0

    fake_ax = FakeAX()
    ledger = ManualAccessibilityLedger(ax_module=fake_ax, register_atexit=False)
    driver = MacOSComputerDriver(manual_ax_ledger=ledger)
    diff = AXDiffEngine()
    disp = DisplayGeometry(
        display_id="1",
        x=0.0,
        y=0.0,
        width_pt=1000.0,
        height_pt=1000.0,
        width_px=1000,
        height_px=1000,
        scale_factor=1.0,
        is_primary=True,
    )

    with (
        patch("praisonai.computer.drivers.macos._try_quartz", return_value=fake_quartz),
        patch("praisonai.computer.drivers.macos._try_ax", return_value=fake_ax),
        patch.object(driver, "list_displays", return_value=[disp]),
    ):
        # Observation #1
        t1 = driver.snapshot_a11y(pid=42)
        r1 = diff.diff(t1)
        obs1_btn = next(n for n in r1.stable_nodes if n.role == "AXButton")
        assert obs1_btn.ref_id.startswith("ax-42-s1-")
        assert obs1_btn.ref_id in r1.formatted_text

        # Observation #2 (same UI -> new snapshot-scoped ref_ids minted by macOS driver)
        t2 = driver.snapshot_a11y(pid=42)
        r2 = diff.diff(t2)
        assert r2.changed is False
        obs2_btn = next(n for n in r2.stable_nodes if n.role == "AXButton")
        assert obs2_btn.ref_id.startswith("ax-42-s2-")
        assert obs2_btn.ref_id != obs1_btn.ref_id

        # Obs #2 ref_id from AXDiffEngine is LIVE and clickable via AXPress!
        res_live = driver.execute_action(
            ComputerAction(verb="click", target_ref=obs2_btn.ref_id, point=NormPoint(200.0, 125.0))
        )
        assert res_live.success is True
        assert res_live.delivered_via == "ax_press"
        assert len(fake_ax.pressed) == 1

        # Stale Obs #1 ref_id is STILL rejected as stale_ax_ref (zero HID fallthrough)!
        res_stale = driver.execute_action(
            ComputerAction(verb="click", target_ref=obs1_btn.ref_id, point=NormPoint(200.0, 125.0))
        )
        assert res_stale.success is False
        assert res_stale.blocked_reason == "stale_ax_ref"
        assert posted_hid == []

        # Observation #3 (title modified) -> diff reports modified with latest live ref_id in text & nodes
        btn_elem["AXTitle"] = "Confirm"
        t3 = driver.snapshot_a11y(pid=42)
        r3 = diff.diff(t3)
        assert r3.changed is True
        assert len(r3.modified) == 1
        obs3_btn = next(n for n in r3.stable_nodes if n.role == "AXButton")
        assert obs3_btn.ref_id.startswith("ax-42-s3-")
        assert f"[{obs3_btn.ref_id}]" in r3.formatted_text

        res_live_3 = driver.execute_action(
            ComputerAction(verb="click", target_ref=obs3_btn.ref_id, point=NormPoint(200.0, 125.0))
        )
        assert res_live_3.success is True
        assert res_live_3.delivered_via == "ax_press"
        assert len(fake_ax.pressed) == 2
