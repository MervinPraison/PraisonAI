"""Unit tests for MockComputerDriver, OS driver helpers, and DesktopBridgeDriver IPC."""

from __future__ import annotations

import base64
import json
import os
import stat
import struct
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest
from praisonaiagents.computer.protocols import (
    A11yNode,
    A11yTree,
    ActionResult,
    ComputerAction,
    ComputerDriverProtocol,
    NormPoint,
    NormRect,
)
from praisonai.computer.drivers import (
    DesktopBridgeDriver,
    LinuxComputerDriver,
    MacOSComputerDriver,
    MockComputerDriver,
    WindowsComputerDriver,
    create_driver,
)
from praisonai.computer.drivers.bridge import (
    MAX_MEDIA_FRAME_BYTES,
    MEDIA_FRAME_HEADER_FORMAT,
    MEDIA_FRAME_HEADER_LEN,
    WIRE_PREFIX_FORMAT,
    WIRE_PREFIX_LEN,
    MediaFrame,
    MediaFrameError,
    MediaFrameKind,
    WireChannel,
    bind_secure_unix_socket,
    build_user_sid_sddl,
    decode_jsonrpc_line,
    encode_jsonrpc_stop,
    encode_wire_frame,
    install_exit_with_parent,
    owner_dacl_sddl,
    resolve_ipc_endpoint,
)
from praisonai.computer.drivers.linux import WaylandPortalStore, detect_linux_compositor
from praisonai.computer.drivers.macos import (
    CG_EVENT_FIELD_WINDOW_UNDER_MOUSE,
    CG_EVENT_FIELD_WINDOW_UNDER_MOUSE_SUB,
    MACOS_MODIFIER_KEYCODES,
    AXDiffEngine,
)
from praisonai.computer.drivers.windows import (
    DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2,
    PerMonitorDpiContext,
    encode_utf16_code_units,
    virtual_desktop_coords,
)


def test_mock_driver_satisfies_protocol_and_features():
    driver = MockComputerDriver()
    assert isinstance(driver, ComputerDriverProtocol)

    displays = driver.list_displays()
    assert len(displays) == 1
    assert displays[0].is_primary is True

    frame = driver.capture_frame()
    assert frame.generation_id == driver.fence.current_generation
    assert len(frame.image_bytes) == frame.width * frame.height * 3

    # A11y redaction strips password value
    tree = driver.snapshot_a11y(redact_secrets=True)
    pwd_node = next(n for n in tree.nodes if n.ref_id == "pwd-1")
    assert pwd_node.value == ""

    # Occluder changes window_at result inside occluded rect
    driver.add_occluder(NormRect(0.0, 0.0, 200.0, 200.0), "OverlayApp", pid=777)
    assert driver.window_at(NormPoint(50.0, 50.0)) == (777, "OverlayApp")
    assert driver.window_at(NormPoint(500.0, 500.0)) == (1001, "Safari")

    # Stale generation_id is rejected
    stale = driver.execute_action(
        ComputerAction(verb="click", point=NormPoint(500.0, 500.0), generation_id=999)
    )
    assert stale.success is False
    assert stale.stale_fence is True

    # Secure input blocks execution
    driver.set_secure_input(True)
    assert driver.is_secure_input_active() is True
    blocked = driver.execute_action(
        ComputerAction(verb="click", point=NormPoint(500.0, 500.0))
    )
    assert blocked.success is False
    assert blocked.blocked_reason == "secure_input_active"

    # Modifiers tracked and released
    driver.set_secure_input(False)
    driver.execute_action(ComputerAction(verb="key_down", key="cmd"))
    assert "cmd" in driver.held_modifiers
    driver.release_all_modifiers()
    assert not driver.held_modifiers
    assert driver.modifier_release_count == 1


def test_create_driver_factory():
    assert isinstance(create_driver("mock"), MockComputerDriver)
    assert isinstance(create_driver("macos"), MacOSComputerDriver)
    assert isinstance(create_driver("windows"), WindowsComputerDriver)
    assert isinstance(create_driver("linux"), LinuxComputerDriver)
    assert isinstance(create_driver("bridge"), DesktopBridgeDriver)
    with pytest.raises(ValueError):
        create_driver("nonexistent-driver")


def test_macos_ax_diff_engine_and_constants():
    assert MACOS_MODIFIER_KEYCODES == (54, 55, 56, 58, 59, 60, 61, 62)
    assert CG_EVENT_FIELD_WINDOW_UNDER_MOUSE == 91
    assert CG_EVENT_FIELD_WINDOW_UNDER_MOUSE_SUB == 92

    diff = AXDiffEngine()
    t1 = A11yTree(
        nodes=(
            A11yNode(ref_id="a", role="AXButton", name="OK"),
            A11yNode(ref_id="b", role="AXStaticText", name="Hello"),
        )
    )
    r1 = diff.diff(t1)
    assert r1.changed is True
    assert r1.added == ("a", "b")

    # Identical tree -> Pass 1 fast no-change exit
    r2 = diff.diff(t1)
    assert r2.changed is False
    assert r2.fingerprint == r1.fingerprint

    # Modify 'b', remove 'a', add 'c'
    t2 = A11yTree(
        nodes=(
            A11yNode(ref_id="b", role="AXStaticText", name="Updated"),
            A11yNode(ref_id="c", role="AXButton", name="Cancel"),
        )
    )
    r3 = diff.diff(t2)
    assert r3.changed is True
    assert r3.added == ("c",)
    assert r3.removed == ("a",)
    assert r3.modified == ("b",)


def test_windows_helpers_dpi_raii_utf16_and_virtualdesk():
    calls = []

    class FakeUser32:
        def SetThreadDpiAwarenessContext(self, ctx):
            calls.append(ctx)
            return -2  # previous context

    with PerMonitorDpiContext(user32=FakeUser32()) as ctx:
        assert ctx.active is True
    assert ctx.active is False
    assert calls == [DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, -2]

    # Surrogate pair handling (😀 = U+1F600 -> 2 UTF-16 code units)
    units = encode_utf16_code_units("A😀")
    assert len(units) == 3
    assert units[0] == ord("A")

    # Virtual desktop mapping across negative left monitor [-1920..1920)
    assert virtual_desktop_coords(-1920, 0, -1920, 0, 3840, 1080) == (0, 0)
    assert virtual_desktop_coords(0, 540, -1920, 0, 3840, 1080) == (32768, 32768)
    assert virtual_desktop_coords(1920, 1080, -1920, 0, 3840, 1080) == (65535, 65535)


def test_linux_compositor_detection_and_wayland_restore_token(tmp_path: Path):
    w = detect_linux_compositor(
        {"XDG_SESSION_TYPE": "wayland", "WAYLAND_DISPLAY": "wayland-0", "XDG_CURRENT_DESKTOP": "GNOME"}
    )
    assert w["tier"] == "wayland"
    assert w["compositor"] == "mutter"

    x = detect_linux_compositor({"XDG_SESSION_TYPE": "x11", "DISPLAY": ":0"})
    assert x["tier"] == "x11"

    token_file = tmp_path / "wayland_restore_token"
    store = WaylandPortalStore(path=token_file)
    assert store.load_token() is None
    assert store.build_portal_options() == {"persist_mode": 2}

    store.save_token("portal-tok-abc123")
    assert store.load_token() == "portal-tok-abc123"
    assert store.build_portal_options() == {
        "persist_mode": 2,
        "restore_token": "portal-tok-abc123",
    }
    mode = stat.S_IMODE(os.stat(token_file).st_mode)
    assert mode == 0o600


def test_bridge_media_frame_13_byte_big_endian_codec():
    assert MEDIA_FRAME_HEADER_LEN == 13
    assert MEDIA_FRAME_HEADER_FORMAT == ">BdI"

    samples = [
        (MediaFrameKind.JPEG, 1_734_359_812.25, 42, b"\xff\xd8\xff\xd9"),
        (MediaFrameKind.PCM16K_IN, 12.5, 1, b"\x00\x80\x7f\xff"),
        (MediaFrameKind.PCM24K_OUT, 0.0, 0xFFFFFFFF, b"\x01\x02\x03\x04\x05\x06"),
    ]
    for kind, ts, seq, payload in samples:
        frame = MediaFrame(kind=kind, timestamp=ts, seq=seq, payload=payload)
        encoded = frame.encode()
        # Exact Big-Endian wire layout matching Rust ipc.rs
        expected_header = struct.pack(">BdI", int(kind), ts, seq)
        assert encoded[:13] == expected_header
        assert encoded[13:] == payload
        decoded = MediaFrame.decode(encoded)
        assert decoded == frame

    # Invalid/truncated/non-finite/oversized frames raise MediaFrameError
    with pytest.raises(MediaFrameError):
        MediaFrame.decode(b"\x01\x00\x00")
    with pytest.raises(MediaFrameError):
        MediaFrame.decode(struct.pack(">BdI", 0x99, 1.0, 0))
    with pytest.raises(MediaFrameError):
        MediaFrame(kind=MediaFrameKind.JPEG, timestamp=float("nan"), seq=0, payload=b"").encode()
    with pytest.raises(MediaFrameError):
        MediaFrame(
            kind=MediaFrameKind.JPEG,
            timestamp=1.0,
            seq=0,
            payload=b"\x00" * (MAX_MEDIA_FRAME_BYTES - 12),
        ).encode()


def test_bridge_endpoints_and_exit_with_parent():
    assert resolve_ipc_endpoint("darwin", home="/Users/alice") == (
        "unix",
        "/Users/alice/Library/Application Support/PraisonAI/computer.sock",
    )
    assert resolve_ipc_endpoint("linux", xdg_runtime_dir="/run/user/1000") == (
        "unix",
        "/run/user/1000/praisonai-computer.sock",
    )
    assert resolve_ipc_endpoint("win32", user="alice") == (
        "named_pipe",
        r"\\.\pipe\praisonai-computer-alice",
    )
    assert (
        build_user_sid_sddl("S-1-5-21-100-200-300-1001")
        == "D:P(A;;GA;;;SY)(A;;GA;;;S-1-5-21-100-200-300-1001)"
    )
    assert "OW" not in owner_dacl_sddl()

    # Simulated parent exit triggers callback
    ppid = [5000]
    exited = threading.Event()
    t = install_exit_with_parent(
        force=True,
        poll_interval_s=0.01,
        on_parent_exit=exited.set,
        getppid=lambda: ppid[0],
    )
    assert t is not None
    ppid[0] = 1
    assert exited.wait(timeout=1.0) is True


def test_bridge_driver_uds_roundtrip_and_async_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # Local AF_UNIX IPC socket (no outbound TCP); allow past network_guard's connect wrapper
    monkeypatch.setenv("PRAISONAI_ALLOW_NETWORK", "1")
    # Keep Unix socket path short for macOS 104-char AF_UNIX limit
    sock_path = Path(f"/tmp/prai_test_bridge_{os.getpid()}.sock")
    if sock_path.exists():
        sock_path.unlink()

    srv = bind_secure_unix_socket(sock_path)
    assert stat.S_IMODE(os.stat(sock_path).st_mode) == 0o600
    srv.listen(1)

    received_methods: list[str] = []
    stop_seen = threading.Event()
    rpc_started = threading.Event()
    release_rpc = threading.Event()
    stop_arrived_before_release = [False]
    server_write_lock = threading.Lock()

    def _recv_exact(conn, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = conn.recv(n - len(buf))
            if not chunk:
                return b""
            buf.extend(chunk)
        return bytes(buf)

    def server_loop() -> None:
        conn, _ = srv.accept()
        with conn:
            def _send_delayed_reply(reply_id: object) -> None:
                release_rpc.wait(timeout=2.0)
                resp = {"jsonrpc": "2.0", "id": reply_id, "result": {"delayed": True}}
                wire = encode_wire_frame(
                    WireChannel.RPC, (json.dumps(resp) + "\n").encode("utf-8")
                )
                with server_write_lock:
                    try:
                        conn.sendall(wire)
                    except OSError:
                        pass

            while True:
                hdr = _recv_exact(conn, WIRE_PREFIX_LEN)
                if not hdr:
                    break
                ch_byte, body_len = struct.unpack(WIRE_PREFIX_FORMAT, hdr)
                assert ch_byte == int(WireChannel.RPC)
                body = _recv_exact(conn, body_len)
                if not body:
                    break
                req = decode_jsonrpc_line(body)
                method = req["method"]
                received_methods.append(method)
                if method == "stop":
                    stop_arrived_before_release[0] = not release_rpc.is_set()
                    stop_seen.set()
                    continue
                req_id = req.get("id")
                if method == "slow_rpc":
                    rpc_started.set()
                    threading.Thread(
                        target=_send_delayed_reply, args=(req_id,), daemon=True
                    ).start()
                    continue
                if method == "auth":
                    assert req["params"]["token"] == "tok-secret"
                    result = {"ok": True}
                elif method == "list_displays":
                    result = [
                        {
                            "display_id": "d0",
                            "x": 0.0,
                            "y": 0.0,
                            "width_pt": 1440.0,
                            "height_pt": 900.0,
                            "width_px": 2880,
                            "height_px": 1800,
                            "scale_factor": 2.0,
                            "is_primary": True,
                        }
                    ]
                elif method == "capture_frame":
                    result = {
                        "image_b64": base64.b64encode(b"\xff\xd8\xff\xd9").decode("ascii"),
                        "mime_type": "image/jpeg",
                        "width": 10,
                        "height": 10,
                        "generation_id": 1,
                        "geometry": {
                            "display_id": "d0",
                            "width_pt": 1440.0,
                            "height_pt": 900.0,
                            "width_px": 2880,
                            "height_px": 1800,
                            "scale_factor": 2.0,
                            "is_primary": True,
                        },
                    }
                elif method == "execute_action":
                    result = {"success": True, "delivered_via": "desktop_bridge"}
                elif method == "frontmost_app":
                    result = {"pid": 123, "app_name": "Safari"}
                else:
                    result = True
                resp = {"jsonrpc": "2.0", "id": req_id, "result": result}
                wire = encode_wire_frame(
                    WireChannel.RPC, (json.dumps(resp) + "\n").encode("utf-8")
                )
                with server_write_lock:
                    conn.sendall(wire)

    t = threading.Thread(target=server_loop, daemon=True)
    t.start()

    try:
        driver = DesktopBridgeDriver(
            endpoint=str(sock_path), token="tok-secret", session_id="sess-1"
        )
        assert isinstance(driver, ComputerDriverProtocol)
        displays = driver.list_displays()
        assert len(displays) == 1 and displays[0].display_id == "d0"

        frame = driver.capture_frame()
        assert frame.image_bytes == b"\xff\xd8\xff\xd9"

        res = driver.execute_action(
            ComputerAction(verb="click", point=NormPoint(500.0, 500.0))
        )
        assert res.success is True
        assert driver.frontmost_app() == (123, "Safari")

        # Async stop notification MUST arrive while an RPC is actively in-flight!
        stop_wire = encode_jsonrpc_stop("sess-1", reason="double_esc")
        assert decode_jsonrpc_line(stop_wire)["method"] == "stop"

        rpc_result: list[object] = []
        rpc_thread = threading.Thread(
            target=lambda: rpc_result.append(driver.call_rpc("slow_rpc")),
            daemon=True,
        )
        rpc_thread.start()
        assert rpc_started.wait(timeout=1.0) is True
        driver.send_stop(reason="double_esc")
        assert stop_seen.wait(timeout=1.0) is True
        assert stop_arrived_before_release[0] is True
        assert rpc_thread.is_alive() is True
        release_rpc.set()
        rpc_thread.join(timeout=2.0)
        assert rpc_result == [{"delayed": True}]
        driver.close()
    finally:
        release_rpc.set()
        srv.close()
        if sock_path.exists():
            sock_path.unlink()
        t.join(timeout=1.0)


def test_bridge_dir_perms_conn_lock_id_validation_and_media_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("PRAISONAI_ALLOW_NETWORK", "1")

    # 1. bind_secure_unix_socket MUST NOT chmod a pre-existing caller-owned parent dir,
    #    and MUST chmod 0o700 newly created directories.
    existing_dir = Path(f"/tmp/prai_exist_{os.getpid()}")
    existing_dir.mkdir(exist_ok=True)
    os.chmod(existing_dir, 0o755)
    sock_existing = existing_dir / "s.sock"
    nested_new_dir = existing_dir / "created_sub"
    sock_nested = nested_new_dir / "s.sock"
    try:
        srv1 = bind_secure_unix_socket(sock_existing)
        try:
            assert stat.S_IMODE(os.stat(existing_dir).st_mode) == 0o755
            assert stat.S_IMODE(os.stat(sock_existing).st_mode) == 0o600
        finally:
            srv1.close()
            if sock_existing.exists():
                sock_existing.unlink()

        srv2 = bind_secure_unix_socket(sock_nested)
        try:
            assert stat.S_IMODE(os.stat(existing_dir).st_mode) == 0o755
            assert stat.S_IMODE(os.stat(nested_new_dir).st_mode) == 0o700
            assert stat.S_IMODE(os.stat(sock_nested).st_mode) == 0o600
        finally:
            srv2.close()
            if sock_nested.exists():
                sock_nested.unlink()
    finally:
        if nested_new_dir.exists():
            nested_new_dir.rmdir()
        if existing_dir.exists():
            existing_dir.rmdir()

    # 2. Cold-start _conn_lock prevents double-connect when call_rpc & send_stop race.
    sock_path = Path(f"/tmp/prai_race_{os.getpid()}.sock")
    if sock_path.exists():
        sock_path.unlink()
    srv = bind_secure_unix_socket(sock_path)
    srv.listen(4)
    accepted_count = [0]
    stop_received = threading.Event()

    def race_server() -> None:
        conn, _ = srv.accept()
        accepted_count[0] += 1
        with conn:
            f = conn.makefile("rwb", buffering=0)
            while True:
                line = f.readline()
                if not line:
                    break
                req = decode_jsonrpc_line(line)
                if req["method"] == "stop":
                    stop_received.set()
                    continue
                if req["method"] == "wrong_id":
                    resp = {"jsonrpc": "2.0", "id": 999999, "result": "bad"}
                    f.write((json.dumps(resp) + "\n").encode("utf-8"))
                    continue
                resp = {"jsonrpc": "2.0", "id": req.get("id"), "result": "ok"}
                f.write((json.dumps(resp) + "\n").encode("utf-8"))

    t = threading.Thread(target=race_server, daemon=True)
    t.start()
    try:
        driver = DesktopBridgeDriver(endpoint=str(sock_path), timeout_s=1.0, framed=False)
        barrier = threading.Barrier(2)
        rpc_out: list[object] = []

        def _do_rpc() -> None:
            barrier.wait()
            rpc_out.append(driver.call_rpc("ping"))

        def _do_stop() -> None:
            barrier.wait()
            driver.send_stop(reason="cold_start")

        t1 = threading.Thread(target=_do_rpc, daemon=True)
        t2 = threading.Thread(target=_do_stop, daemon=True)
        t1.start()
        t2.start()
        t1.join(timeout=2.0)
        t2.join(timeout=2.0)
        assert rpc_out == ["ok"]
        assert stop_received.wait(timeout=1.0) is True
        assert accepted_count[0] == 1

        # 3. Response ID mismatch closes self._sock and clears self._read_buf.
        driver._read_buf.extend(b"")  # clean before call
        with pytest.raises(RuntimeError, match="id mismatch"):
            driver.call_rpc("wrong_id")
        assert driver._sock is None
        assert len(driver._read_buf) == 0
    finally:
        srv.close()
        if sock_path.exists():
            sock_path.unlink()
        t.join(timeout=1.0)

    # 4. recv_media_frame acquires _rpc_lock and invalidates on framing error.
    import socket as _sock

    s1, s2 = _sock.socketpair()
    try:
        driver = DesktopBridgeDriver(endpoint="/tmp/unused.sock", framed=False)
        driver._sock = s2
        frame = MediaFrame(kind=MediaFrameKind.JPEG, timestamp=1.5, seq=7, payload=b"\xff\xd8")
        enc = frame.encode()
        s1.sendall(struct.pack(">I", len(enc)) + enc)
        assert driver._rpc_lock.locked() is False
        got = driver.recv_media_frame()
        assert got == frame
        assert driver._rpc_lock.locked() is False

        # Oversized media frame header invalidates connection & clears _read_buf
        s1.sendall(struct.pack(">I", MAX_MEDIA_FRAME_BYTES + 1))
        with pytest.raises(MediaFrameError):
            driver.recv_media_frame()
        assert driver._sock is None
        assert len(driver._read_buf) == 0
    finally:
        s1.close()
        s2.close()


@pytest.mark.parametrize("driver_class, names", [
    (MacOSComputerDriver, ["ax_press", "cg_post_to_pid", "cg_hid_tagged"]),
    (WindowsComputerDriver, ["win32_post_message", "win32_send_input"]),
])
def test_layout_change_refuses_actions_of_the_older_frame(driver_class, names):
    """macOS and Windows refuse an action when the displays changed after its screenshot."""
    driver = driver_class()
    displays = MockComputerDriver().list_displays()
    driver.list_displays = lambda: list(displays)
    delivered = []

    class Chain:
        def execute_monotonic_chain(self, rungs):
            delivered.append([name for name, _ in rungs])
            return ActionResult(success=True, message="sent")

    driver.actionability = Chain()
    driver._sync_layout_fence()
    first = driver.fence.current_generation
    click = ComputerAction(verb="click", point=NormPoint(1, 1), generation_id=first)

    assert driver.execute_action(click).message == "sent"
    unknown = driver.execute_action(ComputerAction(verb="click", display_id="nope"))
    assert (unknown.message, unknown.stale_fence) == ("unknown_display:nope", True)

    displays[0] = replace(displays[0], width_pt=1000.0)
    changed = driver.execute_action(click)
    assert (changed.message, changed.blocked_reason) == ("display_layout_changed", "stale_fence")
    assert driver.fence.current_generation == first + 1
    assert driver.execute_action(click).message == "stale_generation_id"

    displays[0] = replace(displays[0], width_pt=900.0)
    driver._sync_layout_fence()
    assert driver.fence.current_generation == first + 2
    assert delivered == [names]
