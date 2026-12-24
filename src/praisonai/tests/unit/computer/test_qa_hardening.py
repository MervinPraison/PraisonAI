"""Regression tests for Track 3 QA hardening fixes (P0/P1/P2).

Covers:
1. MacOSComputerDriver.capture_frame row-stride compaction & IOSurface trailing-page stripping.
2. ensure_ollama_image_bytes FrameEnvelope codec call + padded raw BGRA -> PNG encoding.
3. DesktopBridgeDriver.execute_action multi-monitor display_id forwarding & atomic env pair.
4. parse_confirm_pill_result timeout reason handling.
5. SafetyFirewall TypedLine split-command detection for verb='key' / 'key_press'.
6. ComputerTools.act verb normalization & ComputerTools.set_mode preemption lifecycle.
7. ComputerRunJournal atomic _write_secure_bytes & thread-safe _seq counter.
"""

from __future__ import annotations

import json
import os
import stat
import struct
import threading
import zlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import MagicMock, patch

import pytest

from praisonaiagents.computer.protocols import (
    A11yNode,
    A11yTree,
    ActionResult,
    ComputerAction,
    DisplayGeometry,
    FrameEnvelope,
    NormPoint,
    NormRect,
)
from praisonai.computer.drivers.base import MockComputerDriver
from praisonai.computer.drivers.bridge import (
    DesktopBridgeDriver,
    get_bridge_env_pair,
    set_bridge_env_pair,
)
from praisonai.computer.drivers.bridge_overlay import parse_confirm_pill_result
from praisonai.computer.drivers.macos import MacOSComputerDriver
from praisonai.computer.engine.latency import ExecutionMode
from praisonai.computer.journal import ComputerRunJournal, _write_secure_bytes
from praisonai.computer.privacy import PrivacyGuard
from praisonai.computer.realtime.ollama_vision import ensure_ollama_image_bytes
from praisonai.computer.safety import SafetyFirewall
from praisonai.computer.tools import ComputerTools


def _parse_png_ihdr(png: bytes) -> Tuple[int, int, int]:
    """Return ``(width, height, color_type)`` from a PNG byte buffer."""
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    length = struct.unpack(">I", png[8:12])[0]
    chunk_type = png[12:16]
    assert chunk_type == b"IHDR"
    assert length == 13
    w, h, bit_depth, color_type, _, _, _ = struct.unpack(">IIBBBBB", png[16:29])
    assert bit_depth == 8
    return w, h, color_type


def _decode_png_rgba_pixels(png: bytes) -> bytes:
    """Decode an uncompressed/filter-0 PNG IDAT stream into raw RGB/RGBA scanline bytes."""
    pos = 8
    idat_parts: List[bytes] = []
    w = h = color_type = 0
    while pos < len(png):
        length = struct.unpack(">I", png[pos : pos + 4])[0]
        ctype = png[pos + 4 : pos + 8]
        data = png[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            w, h, _, color_type, _, _, _ = struct.unpack(">IIBBBBB", data)
        elif ctype == b"IDAT":
            idat_parts.append(data)
    channels = 4 if color_type == 6 else 3
    raw = zlib.decompress(b"".join(idat_parts))
    row_stride = 1 + w * channels
    out = bytearray()
    for r in range(h):
        assert raw[r * row_stride] == 0
        out.extend(raw[r * row_stride + 1 : (r + 1) * row_stride])
    return bytes(out)


def _make_fake_quartz(width: int, height: int, bpr: int, raw_bytes: bytes) -> MagicMock:
    fake_quartz = MagicMock()
    fake_quartz.CGGetActiveDisplayList.return_value = (0, [1], 1)
    fake_quartz.CGMainDisplayID.return_value = 1
    fake_quartz.CGDisplayBounds.return_value = SimpleNamespace(
        origin=SimpleNamespace(x=0.0, y=0.0),
        size=SimpleNamespace(width=float(width), height=float(height)),
    )
    fake_quartz.CGDisplayCopyDisplayMode.return_value = object()
    fake_quartz.CGDisplayModeGetPixelWidth.return_value = width
    fake_quartz.CGDisplayModeGetPixelHeight.return_value = height
    fake_quartz.CGDisplayCreateImage.return_value = object()
    fake_quartz.CGImageGetWidth.return_value = width
    fake_quartz.CGImageGetHeight.return_value = height
    fake_quartz.CGImageGetBytesPerRow.return_value = bpr
    fake_quartz.CGImageGetDataProvider.return_value = object()
    fake_quartz.CGDataProviderCopyData.return_value = raw_bytes
    return fake_quartz


# ---------------------------------------------------------------------------
# 1. P0 — macOS CoreGraphics stride/page padding & Ollama Vision PNG encoding
# ---------------------------------------------------------------------------


def test_macos_capture_frame_compacts_row_stride_and_prevents_shear() -> None:
    width, height = 5, 4
    expected_row = width * 4  # 20 bytes
    bpr = 32  # 12 bytes of row stride padding per row

    # Build deterministic BGRA rows: pixel (x, y) has B=10+y, G=20+x, R=30+y, A=255.
    tight_rows = []
    padded_buf = bytearray()
    for y in range(height):
        row = bytearray()
        for x in range(width):
            row.extend((10 + y, 20 + x, 30 + y, 255))
        tight_rows.append(bytes(row))
        padded_buf.extend(row)
        padded_buf.extend(b"\xee" * (bpr - expected_row))
    # Also add IOSurface trailing page padding after the last row.
    padded_buf.extend(b"\xdd" * 4096)

    fake_quartz = _make_fake_quartz(width, height, bpr, bytes(padded_buf))
    driver = MacOSComputerDriver()
    with (
        patch.object(driver, "_require_darwin", return_value=None),
        patch("praisonai.computer.drivers.macos._try_quartz", return_value=fake_quartz),
    ):
        frame = driver.capture_frame()

    assert frame.mime_type == "image/x-raw-bgra"
    assert frame.width == width
    assert frame.height == height
    assert len(frame.image_bytes) == width * height * 4
    assert frame.image_bytes == b"".join(tight_rows)
    assert b"\xee" not in frame.image_bytes
    assert b"\xdd" not in frame.image_bytes

    # Verify PrivacyGuard masks exact rect without diagonal stride shear.
    pg = PrivacyGuard()
    masked = pg.mask_secure_rects(
        frame.image_bytes,
        width,
        height,
        [NormRect(x=0.0, y=500.0, width=1000.0, height=500.0)],
        channels=4,
    )
    # Top 2 rows untouched, bottom 2 rows masked to opaque black (0, 0, 0, 255).
    assert masked[: expected_row * 2] == b"".join(tight_rows[:2])
    assert masked[expected_row * 2 :] == b"\x00\x00\x00\xff" * (width * 2)

    # Verify ensure_ollama_image_bytes encodes compacted frame to valid PNG.
    png = ensure_ollama_image_bytes(frame)
    assert png is not None
    w, h, color_type = _parse_png_ihdr(png)
    assert (w, h, color_type) == (width, height, 6)
    rgba = _decode_png_rgba_pixels(png)
    # First pixel was BGRA=(10, 20, 30, 255) -> RGBA=(30, 20, 10, 255).
    assert tuple(rgba[:4]) == (30, 20, 10, 255)


def test_macos_capture_frame_strips_iosurface_trailing_page_padding() -> None:
    width, height = 8, 6
    expected_row = width * 4  # 32 bytes (tight bpr)
    tight = bytes([12, 34, 56, 255] * (width * height))
    padded = tight + (b"\xaa" * 12288)

    fake_quartz = _make_fake_quartz(width, height, expected_row, padded)
    driver = MacOSComputerDriver()
    with (
        patch.object(driver, "_require_darwin", return_value=None),
        patch("praisonai.computer.drivers.macos._try_quartz", return_value=fake_quartz),
    ):
        frame = driver.capture_frame()

    assert len(frame.image_bytes) == width * height * 4
    assert frame.image_bytes == tight


def test_ensure_ollama_image_bytes_handles_tight_and_page_padded_raw_frames() -> None:
    geom = DisplayGeometry("1", 0.0, 0.0, 4.0, 3.0, 4, 3, 1.0, True)
    tight_bgra = bytes([10, 20, 30, 255] * 12)
    padded_bgra = tight_bgra + (b"\x00" * 12288)

    tight_env = FrameEnvelope(
        image_bytes=tight_bgra,
        mime_type="image/x-raw-bgra",
        width=4,
        height=3,
        generation_id=1,
        capture_ntp_ms=100,
        geometry=geom,
        display_id="1",
    )
    padded_env = FrameEnvelope(
        image_bytes=padded_bgra,
        mime_type="image/x-raw-bgra",
        width=4,
        height=3,
        generation_id=2,
        capture_ntp_ms=200,
        geometry=geom,
        display_id="1",
    )

    from praisonai.computer.perception import image_codec

    codec_calls: List[FrameEnvelope] = []
    real_ensure = image_codec.ensure_png_or_jpeg

    def _spy(frame: FrameEnvelope) -> Tuple[bytes, str]:
        codec_calls.append(frame)
        return real_ensure(frame)

    with patch.object(image_codec, "ensure_png_or_jpeg", side_effect=_spy):
        png_tight = ensure_ollama_image_bytes(tight_env)
        png_padded = ensure_ollama_image_bytes(padded_env)

    assert len(codec_calls) == 2
    assert isinstance(codec_calls[0], FrameEnvelope)
    assert isinstance(codec_calls[1], FrameEnvelope)
    assert png_tight is not None and png_padded is not None
    assert _parse_png_ihdr(png_tight) == (4, 3, 6)
    assert _parse_png_ihdr(png_padded) == (4, 3, 6)
    # Pixel data matches identically after stripping page padding and swapping B<->R.
    assert _decode_png_rgba_pixels(png_tight) == _decode_png_rgba_pixels(png_padded)
    assert tuple(_decode_png_rgba_pixels(png_padded)[:4]) == (30, 20, 10, 255)


# ---------------------------------------------------------------------------
# 2. P1 — Bridge display_id, atomic bridge env pair, confirm timeout reason
# ---------------------------------------------------------------------------


def test_bridge_execute_action_forwards_display_id() -> None:
    driver = DesktopBridgeDriver(endpoint="/tmp/fake-bridge.sock", token="tok")
    seen: List[Tuple[str, Dict[str, Any]]] = []

    def _fake_rpc(method: str, params: Optional[Dict[str, Any]] = None, **_: Any) -> Dict[str, Any]:
        seen.append((method, dict(params or {})))
        return {"success": True, "action_id": "act-1", "delivered_via": "desktop_bridge"}

    driver.call_rpc = _fake_rpc  # type: ignore[method-assign]
    action = ComputerAction(
        verb="click",
        point=NormPoint(x=250.0, y=750.0),
        display_id="display-secondary-2",
        generation_id=driver.fence.current_generation,
    )
    res = driver.execute_action(action)
    assert res.success is True
    assert len(seen) == 1
    assert seen[0][0] == "execute_action"
    assert seen[0][1]["display_id"] == "display-secondary-2"


def test_bridge_env_pair_is_atomic_under_concurrent_rebind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PRAISONAI_COMPUTER_SOCKET", "/tmp/bridge-init.sock")
    monkeypatch.setenv("PRAISONAI_COMPUTER_TOKEN", "tok-init")
    set_bridge_env_pair("/tmp/bridge-0.sock", "tok-0")

    stop = threading.Event()
    torn_reads: List[Tuple[str, str]] = []

    def _writer() -> None:
        for i in range(1, 500):
            set_bridge_env_pair(f"/tmp/bridge-{i}.sock", f"tok-{i}")
        stop.set()

    def _reader() -> None:
        while not stop.is_set():
            sock, tok = get_bridge_env_pair()
            sock_id = sock.rsplit("-", 1)[-1].removesuffix(".sock")
            tok_id = tok.rsplit("-", 1)[-1]
            if sock_id != tok_id:
                torn_reads.append((sock, tok))
            drv = DesktopBridgeDriver()
            drv_sock_id = drv.endpoint.rsplit("-", 1)[-1].removesuffix(".sock")
            drv_tok_id = drv.token.rsplit("-", 1)[-1]
            if drv_sock_id != drv_tok_id:
                torn_reads.append((drv.endpoint, drv.token))

    threads = [threading.Thread(target=_writer)] + [
        threading.Thread(target=_reader) for _ in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
        assert not t.is_alive()

    assert torn_reads == []


def test_parse_confirm_pill_result_treats_timeout_reason_as_timed_out() -> None:
    r1 = parse_confirm_pill_result(
        "req-t1", {"request_id": "req-t1", "decision": "deny", "reason": "timeout"}
    )
    assert r1.approved is False
    assert r1.timed_out is True

    r2 = parse_confirm_pill_result(
        "req-t2", {"request_id": "req-t2", "approved": False, "reason": "timed_out"}
    )
    assert r2.approved is False
    assert r2.timed_out is True

    # Fail-closed even if payload erroneously claims approved=True alongside timeout reason.
    r3 = parse_confirm_pill_result(
        "req-t3", {"request_id": "req-t3", "approved": True, "reason": "TIMEOUT"}
    )
    assert r3.approved is False
    assert r3.timed_out is True


# ---------------------------------------------------------------------------
# 3. P1 — SafetyFirewall verb='key' TypedLine, ComputerTools.act & set_mode
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("submit_verb", ["key", "key_press", "press"])
def test_safety_firewall_blocks_typedline_split_command_with_key_verb(
    submit_verb: str,
) -> None:
    fw = SafetyFirewall()
    # Split across two benign-looking type chunks, then submitted with verb='key'/'key_press'.
    v1 = fw.evaluate(ComputerAction(verb="type", text="rm -rf ", app_name="Terminal"))
    assert v1.decision != "deny"
    v2 = fw.evaluate(ComputerAction(verb="type", text="/", app_name="Terminal"))
    assert v2.decision != "deny"
    v3 = fw.evaluate(ComputerAction(verb=submit_verb, key="Return", app_name="Terminal"))
    assert v3.decision == "deny"
    assert v3.reason.startswith("destructive_command:")


def test_computer_tools_act_normalizes_key_and_key_press_to_press() -> None:
    driver = MockComputerDriver()
    tools = ComputerTools(mode="drive", driver=driver)
    tools.observe_screen(include_a11y=False)

    r1 = tools.act("key", key="Return")
    r2 = tools.act("key_press", key="Tab")
    assert r1["success"] is True
    assert r2["success"] is True
    assert [a.verb for a in driver.executed_actions] == ["press", "press"]
    assert [a.key for a in driver.executed_actions] == ["Return", "Tab"]


def test_computer_tools_set_mode_starts_and_stops_preemption_monitor() -> None:
    hook_events: List[str] = []

    class _NonMockHookDriver:
        def __init__(self) -> None:
            self.released = 0

        def register_physical_input_hook(self, cb: Any) -> Any:
            hook_events.append("registered")

            def _cleanup() -> None:
                hook_events.append("unregistered")

            return _cleanup

        def release_all_modifiers(self) -> None:
            self.released += 1

        def list_displays(self) -> List[DisplayGeometry]:
            return [DisplayGeometry("1", 0.0, 0.0, 100.0, 100.0, 100, 100, 1.0, True)]

        def capture_frame(self, display_id: Optional[str] = None, app_scope: Any = None) -> FrameEnvelope:
            geom = self.list_displays()[0]
            return FrameEnvelope(b"", "image/png", 100, 100, 1, 0, geom, "1")

        def snapshot_a11y(self, pid: Optional[int] = None, redact_secrets: bool = True) -> A11yTree:
            return A11yTree()

        def execute_action(self, action: ComputerAction) -> ActionResult:
            return ActionResult(success=True)

        def frontmost_app(self) -> Tuple[Optional[int], str]:
            return (1, "TestApp")

        def window_at(self, point: NormPoint, display_id: Optional[str] = None) -> Tuple[Optional[int], str]:
            return (1, "TestApp")

        def is_secure_input_active(self) -> bool:
            return False

    driver = _NonMockHookDriver()
    tools = ComputerTools(mode="guide", driver=driver)  # type: ignore[arg-type]
    # Guide mode should not start physical-input preemption monitor.
    assert hook_events == []
    assert tools.mode is ExecutionMode.GUIDE
    assert tools.engine.mode is ExecutionMode.GUIDE

    # Escalating into DRIVE starts the monitor.
    new_mode = tools.set_mode("drive")
    assert new_mode is ExecutionMode.DRIVE
    assert tools.mode is ExecutionMode.DRIVE
    assert tools.engine.mode is ExecutionMode.DRIVE
    assert hook_events == ["registered"]

    # Calling set_mode("drive") again is idempotent.
    assert tools.set_mode(ExecutionMode.DRIVE) is ExecutionMode.DRIVE
    assert hook_events == ["registered"]

    # Leaving DRIVE stops and cleans up the monitor.
    downgraded = tools.set_mode("review")
    assert downgraded is ExecutionMode.REVIEW
    assert tools.mode is ExecutionMode.REVIEW
    assert tools.engine.mode is ExecutionMode.REVIEW
    assert hook_events == ["registered", "unregistered"]


# ---------------------------------------------------------------------------
# 4. P2 — Atomic _write_secure_bytes & thread-safe ComputerRunJournal._seq
# ---------------------------------------------------------------------------


def test_write_secure_bytes_is_atomic_and_cleans_up_on_failure(tmp_path: Path) -> None:
    target = tmp_path / "run.json"
    _write_secure_bytes(target, b'{"status":"initial"}')
    assert target.read_bytes() == b'{"status":"initial"}'
    if os.name == "posix":
        assert stat.S_IMODE(target.stat().st_mode) == 0o600
    assert [p.name for p in tmp_path.iterdir()] == ["run.json"]

    # Simulate os.replace failure: original file remains intact and temp file is removed.
    with patch("praisonai.computer.journal.os.replace", side_effect=OSError("disk full")):
        with pytest.raises(OSError, match="disk full"):
            _write_secure_bytes(target, b'{"status":"corrupt"}')

    assert target.read_bytes() == b'{"status":"initial"}'
    assert [p.name for p in tmp_path.iterdir()] == ["run.json"]


def test_journal_record_event_seq_is_thread_safe(tmp_path: Path) -> None:
    journal = ComputerRunJournal(run_id="concurrent-run", root_dir=tmp_path)
    num_threads = 8
    per_thread = 25
    recorded_seqs: List[int] = []
    seq_collect_lock = threading.Lock()

    def _worker(tid: int) -> None:
        local = []
        for idx in range(per_thread):
            entry = journal.record_event("step", {"worker": tid, "idx": idx})
            local.append(entry["seq"])
        with seq_collect_lock:
            recorded_seqs.extend(local)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(num_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
        assert not t.is_alive()

    expected_total = num_threads * per_thread
    assert sorted(recorded_seqs) == list(range(1, expected_total + 1))

    meta = journal.finalize(status="completed")
    assert meta["event_count"] == expected_total

    lines = journal.journal_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == expected_total
    disk_seqs = [json.loads(line)["seq"] for line in lines]
    assert sorted(disk_seqs) == list(range(1, expected_total + 1))
