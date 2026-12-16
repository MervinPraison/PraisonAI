"""Comprehensive tests for PR 2A.1 hardened DesktopBridgeDriver, wire framing, and overlapped pipe."""

from __future__ import annotations

import ast
import ctypes
import inspect
import json
import os
import socket
import stat
import struct
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest

from praisonai.computer.drivers import bridge as bridge_mod
from praisonai.computer.drivers.bridge import (
    DEFAULT_SYSTEM_SDDL,
    MAX_MEDIA_FRAME_BYTES,
    MAX_UNIX_SOCKET_PATH_BYTES,
    MAX_VIDEO_FRAME_BYTES,
    WIRE_PREFIX_FORMAT,
    WIRE_PREFIX_LEN,
    DesktopBridgeDriver,
    MediaFrame,
    MediaFrameError,
    MediaFrameKind,
    WireChannel,
    _ERROR_BROKEN_PIPE,
    _ERROR_IO_PENDING,
    _ERROR_PIPE_BUSY,
    _FILE_FLAG_OVERLAPPED,
    _WAIT_OBJECT_0,
    _WAIT_TIMEOUT,
    _OverlappedNamedPipe,
    _verify_private_dir,
    bind_secure_unix_socket,
    build_user_sid_sddl,
    current_windows_user_sid,
    decode_jsonrpc_line,
    decode_wire_frame,
    encode_jsonrpc_request,
    encode_jsonrpc_stop,
    encode_wire_frame,
    owner_dacl_sddl,
    resolve_ipc_endpoint,
)


_CONTRACTS_DIR = (
    Path(__file__).resolve().parents[4]
    / "praisonai-desktop"
    / "tests"
    / "contracts"
)


# ---------------------------------------------------------------------------
# 1. Golden Byte Parity & Wire Framing Contract
# ---------------------------------------------------------------------------


def test_golden_contract_byte_parity_with_rust():
    jpeg = MediaFrame(
        MediaFrameKind.JPEG, 1734359812.25, 42, b"\xff\xd8\xff\xd9"
    ).encode()
    expected_jpeg_hex = "0141d9d80ec11000000000002affd8ffd9"
    assert jpeg.hex() == expected_jpeg_hex

    pcm = MediaFrame(
        MediaFrameKind.PCM16K_IN, 12.5, 7, b"\x00\x80\x7f\xff"
    ).encode()
    expected_pcm_hex = "0240290000000000000000000700807fff"
    assert pcm.hex() == expected_pcm_hex

    stop_wire = encode_wire_frame(
        WireChannel.RPC, encode_jsonrpc_stop("sess-1", "user")
    )
    expected_stop_hex = (
        "0000000053"
        "7b226a736f6e727063223a22322e30222c226d6574686f64223a2273746f70222c"
        "22706172616d73223a7b22726561736f6e223a2275736572222c2273657373696f"
        "6e5f6964223a22736573732d31227d7d0a"
    )
    assert stop_wire.hex() == expected_stop_hex

    ch, body = decode_wire_frame(stop_wire)
    assert ch == WireChannel.RPC
    assert decode_jsonrpc_line(body) == {
        "jsonrpc": "2.0",
        "method": "stop",
        "params": {"session_id": "sess-1", "reason": "user"},
    }

    # Verify byte-for-byte against Rust golden fixtures when present in monorepo
    jpeg_bin = _CONTRACTS_DIR / "media_frame_jpeg.bin"
    if jpeg_bin.exists():
        assert jpeg == jpeg_bin.read_bytes()
    pcm_bin = _CONTRACTS_DIR / "media_frame_pcm16k.bin"
    if pcm_bin.exists():
        assert pcm == pcm_bin.read_bytes()
    stop_bin = _CONTRACTS_DIR / "wire_rpc_stop.bin"
    if stop_bin.exists():
        assert stop_wire == stop_bin.read_bytes()


def test_wire_frame_video_cap_and_validation():
    # 4 MiB cap enforced on JPEG frames over multiplexed WireChannel.MEDIA
    oversized_jpeg = MediaFrame(
        MediaFrameKind.JPEG,
        1.0,
        1,
        b"\x00" * (MAX_VIDEO_FRAME_BYTES - 12),
    ).encode()
    assert len(oversized_jpeg) == MAX_VIDEO_FRAME_BYTES + 1
    assert len(oversized_jpeg) < MAX_MEDIA_FRAME_BYTES

    # Raw MediaFrame.decode still accepts up to 16 MiB for backward compatibility
    assert MediaFrame.decode(oversized_jpeg).kind == MediaFrameKind.JPEG

    with pytest.raises(MediaFrameError, match="4194304"):
        encode_wire_frame(WireChannel.MEDIA, oversized_jpeg)

    raw_bad = struct.pack(WIRE_PREFIX_FORMAT, int(WireChannel.MEDIA), len(oversized_jpeg)) + oversized_jpeg
    with pytest.raises(MediaFrameError, match="4194304"):
        decode_wire_frame(raw_bad)

    # Non-JPEG PCM frame > 4 MiB still allowed up to 16 MiB
    large_pcm = MediaFrame(
        MediaFrameKind.PCM16K_IN,
        1.0,
        2,
        b"\x00" * (MAX_VIDEO_FRAME_BYTES + 100),
    ).encode()
    wire_pcm = encode_wire_frame(WireChannel.MEDIA, large_pcm)
    ch, body = decode_wire_frame(wire_pcm)
    assert ch == WireChannel.MEDIA
    assert len(body) == len(large_pcm)

    # Invalid channel / truncated prefix rejected
    with pytest.raises(ValueError):
        decode_wire_frame(b"\x00\x00")
    with pytest.raises(ValueError):
        decode_wire_frame(struct.pack(WIRE_PREFIX_FORMAT, 0x09, 0))


# ---------------------------------------------------------------------------
# 2. Live Multiplexed UDS Server + Auth + 60-frame Burst + <10ms Stop + Callbacks
# ---------------------------------------------------------------------------


def _recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            return b""
        buf.extend(chunk)
    return bytes(buf)


def _send_rpc_frame(conn: socket.socket, lock: threading.Lock, obj: Dict[str, Any]) -> None:
    payload = (json.dumps(obj, separators=(",", ":")) + "\n").encode("utf-8")
    wire = encode_wire_frame(WireChannel.RPC, payload)
    with lock:
        conn.sendall(wire)


def _send_media_wire(conn: socket.socket, lock: threading.Lock, frame: MediaFrame) -> None:
    wire = encode_wire_frame(WireChannel.MEDIA, frame.encode())
    with lock:
        conn.sendall(wire)


def test_multiplexed_uds_auth_reject_and_accept(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PRAISONAI_ALLOW_NETWORK", "1")
    with tempfile.TemporaryDirectory(prefix="prai-auth-") as tmpdir:
        sock_path = Path(tmpdir) / "c.sock"
        srv = bind_secure_unix_socket(sock_path)
        srv.listen(4)

        def server_worker() -> None:
            for _ in range(2):
                conn, _ = srv.accept()
                wlock = threading.Lock()
                with conn:
                    while True:
                        hdr = _recv_exact(conn, WIRE_PREFIX_LEN)
                        if not hdr:
                            break
                        ch, length = struct.unpack(WIRE_PREFIX_FORMAT, hdr)
                        body = _recv_exact(conn, length)
                        if not body:
                            break
                        if ch != int(WireChannel.RPC):
                            continue
                        req = decode_jsonrpc_line(body)
                        if req["method"] == "auth":
                            if req["params"].get("token") == "valid-secret":
                                _send_rpc_frame(
                                    conn,
                                    wlock,
                                    {"jsonrpc": "2.0", "id": req["id"], "result": {"ok": True}},
                                )
                            else:
                                _send_rpc_frame(
                                    conn,
                                    wlock,
                                    {
                                        "jsonrpc": "2.0",
                                        "id": req["id"],
                                        "error": {"code": -32001, "message": "unauthorized"},
                                    },
                                )
                                break
                        elif req["method"] == "frontmost_app":
                            _send_rpc_frame(
                                conn,
                                wlock,
                                {
                                    "jsonrpc": "2.0",
                                    "id": req["id"],
                                    "result": {"pid": 42, "app_name": "Finder"},
                                },
                            )

        t = threading.Thread(target=server_worker, daemon=True)
        t.start()
        try:
            bad = DesktopBridgeDriver(
                endpoint=str(sock_path), token="wrong-token", session_id="s1", timeout_s=2.0
            )
            with pytest.raises(PermissionError, match="unauthorized"):
                bad.connect()

            good = DesktopBridgeDriver(
                endpoint=str(sock_path), token="valid-secret", session_id="s1", timeout_s=2.0
            )
            assert good.frontmost_app() == (42, "Finder")
            good.close()
        finally:
            srv.close()
            t.join(timeout=2.0)


def test_multiplexed_burst_concurrent_rpc_fast_stop_notifications_and_latest_wins(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("PRAISONAI_ALLOW_NETWORK", "1")
    with tempfile.TemporaryDirectory(prefix="prai-mux-") as tmpdir:
        sock_path = Path(tmpdir) / "mux.sock"
        srv = bind_secure_unix_socket(sock_path)
        srv.listen(1)

        stop_received_at: List[float] = []
        stop_event = threading.Event()
        burst_done = threading.Event()

        def server_worker() -> None:
            conn, _ = srv.accept()
            wlock = threading.Lock()
            with conn:
                while True:
                    hdr = _recv_exact(conn, WIRE_PREFIX_LEN)
                    if not hdr:
                        break
                    ch, length = struct.unpack(WIRE_PREFIX_FORMAT, hdr)
                    body = _recv_exact(conn, length)
                    if not body:
                        break
                    if ch != int(WireChannel.RPC):
                        continue
                    req = decode_jsonrpc_line(body)
                    method = req["method"]
                    if method == "auth":
                        _send_rpc_frame(
                            conn,
                            wlock,
                            {"jsonrpc": "2.0", "id": req["id"], "result": {"ok": True}},
                        )
                    elif method == "trigger_burst":
                        # Stream 60 JPEG frames + unsolicited preempt & confirm_decision
                        # concurrently while also replying to RPC!
                        def _blast() -> None:
                            for seq in range(60):
                                _send_media_wire(
                                    conn,
                                    wlock,
                                    MediaFrame(
                                        MediaFrameKind.JPEG,
                                        1700000000.0 + seq * 0.016,
                                        seq,
                                        b"\xff\xd8" + bytes([seq % 256]) * 64 + b"\xff\xd9",
                                    ),
                                )
                            _send_rpc_frame(
                                conn,
                                wlock,
                                {
                                    "jsonrpc": "2.0",
                                    "method": "preempt",
                                    "params": {"reason": "user_mouse_move", "seq": 59},
                                },
                            )
                            _send_rpc_frame(
                                conn,
                                wlock,
                                {
                                    "jsonrpc": "2.0",
                                    "method": "confirm_decision",
                                    "params": {"request_id": "req-99", "approved": True},
                                },
                            )
                            burst_done.set()

                        threading.Thread(target=_blast, daemon=True).start()
                        _send_rpc_frame(
                            conn,
                            wlock,
                            {"jsonrpc": "2.0", "id": req["id"], "result": {"started": True}},
                        )
                    elif method == "slow_rpc":
                        # Simulate a slow RPC that runs while send_stop arrives
                        def _delayed(rid: Any) -> None:
                            time.sleep(0.08)
                            _send_rpc_frame(
                                conn,
                                wlock,
                                {"jsonrpc": "2.0", "id": rid, "result": {"done": True}},
                            )

                        threading.Thread(
                            target=_delayed, args=(req["id"],), daemon=True
                        ).start()
                    elif method == "stop":
                        stop_received_at.append(time.monotonic())
                        stop_event.set()
                    elif method == "frontmost_app":
                        _send_rpc_frame(
                            conn,
                            wlock,
                            {
                                "jsonrpc": "2.0",
                                "id": req["id"],
                                "result": {"pid": 900, "app_name": "Terminal"},
                            },
                        )

        t = threading.Thread(target=server_worker, daemon=True)
        t.start()
        try:
            all_notifs: List[Tuple[str, Dict[str, Any]]] = []
            preempt_seen = threading.Event()
            confirm_seen = threading.Event()
            preempt_params: List[Dict[str, Any]] = []
            confirm_params: List[Dict[str, Any]] = []

            driver = DesktopBridgeDriver(
                endpoint=str(sock_path),
                token="tok-mux",
                session_id="sess-mux",
                timeout_s=3.0,
                media_queue_size=4,
                on_notification=lambda m, p: all_notifs.append((m, p)),
            )
            driver.register_notification_handler(
                "preempt",
                lambda p: (preempt_params.append(p), preempt_seen.set()),
            )
            driver.register_notification_handler(
                "confirm_decision",
                lambda p: (confirm_params.append(p), confirm_seen.set()),
            )

            assert driver.call_rpc("trigger_burst") == {"started": True}

            # Start slow RPC in parallel; fire send_stop while slow_rpc is in flight
            slow_result: List[Any] = []
            slow_thread = threading.Thread(
                target=lambda: slow_result.append(driver.call_rpc("slow_rpc"))
            )
            slow_thread.start()
            time.sleep(0.01)

            t0 = time.monotonic()
            driver.send_stop(reason="double_esc")
            assert stop_event.wait(timeout=1.0) is True
            stop_latency_ms = (stop_received_at[0] - t0) * 1000.0
            assert stop_latency_ms < 10.0, f"stop latency {stop_latency_ms:.2f}ms exceeded 10ms"

            # Concurrent RPC during burst still completes cleanly
            assert driver.frontmost_app() == (900, "Terminal")
            slow_thread.join(timeout=2.0)
            assert slow_result == [{"done": True}]

            # Wait for 60-frame burst + unsolicited notifications
            assert burst_done.wait(timeout=2.0) is True
            assert preempt_seen.wait(timeout=2.0) is True
            assert confirm_seen.wait(timeout=2.0) is True

            assert preempt_params == [{"reason": "user_mouse_move", "seq": 59}]
            assert confirm_params == [{"request_id": "req-99", "approved": True}]
            assert ("preempt", {"reason": "user_mouse_move", "seq": 59}) in all_notifs
            assert ("confirm_decision", {"request_id": "req-99", "approved": True}) in all_notifs

            # Slow consumer: 60 frames sent into queue of size 4 -> latest-wins drops oldest
            assert driver.dropped_media_frames >= 50
            drained = []
            for _ in range(4):
                drained.append(driver.recv_media_frame(timeout_s=0.5))
            assert [f.seq for f in drained] == [56, 57, 58, 59]

            driver.close()
        finally:
            srv.close()
            t.join(timeout=2.0)


def test_close_cancels_inflight_rpc_cleanly(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PRAISONAI_ALLOW_NETWORK", "1")
    with tempfile.TemporaryDirectory(prefix="prai-close-") as tmpdir:
        sock_path = Path(tmpdir) / "c.sock"
        srv = bind_secure_unix_socket(sock_path)
        srv.listen(1)

        accepted = threading.Event()
        release_srv = threading.Event()

        def server_worker() -> None:
            conn, _ = srv.accept()
            accepted.set()
            with conn:
                release_srv.wait(timeout=3.0)

        t = threading.Thread(target=server_worker, daemon=True)
        t.start()
        try:
            driver = DesktopBridgeDriver(
                endpoint=str(sock_path), token="", session_id="s-close", timeout_s=5.0
            )
            driver.connect()
            assert accepted.wait(timeout=1.0) is True

            rpc_exc: List[BaseException] = []

            def _call() -> None:
                try:
                    driver.call_rpc("never_replies")
                except BaseException as exc:
                    rpc_exc.append(exc)

            rt = threading.Thread(target=_call)
            rt.start()
            time.sleep(0.05)
            driver.close()
            rt.join(timeout=2.0)
            assert len(rpc_exc) == 1
            assert isinstance(rpc_exc[0], ConnectionError)
        finally:
            release_srv.set()
            srv.close()
            t.join(timeout=2.0)


# ---------------------------------------------------------------------------
# 3. Unix Socket Hardening: SUN_LEN fallback, _verify_private_dir, live peer, no os.umask
# ---------------------------------------------------------------------------


def test_macos_sun_len_fallback_and_zero_os_umask():
    # Normal short macOS home stays under Application Support
    kind, ep = resolve_ipc_endpoint("darwin", home="/Users/alice")
    assert kind == "unix"
    assert ep == "/Users/alice/Library/Application Support/PraisonAI/computer.sock"
    assert len(ep.encode("utf-8")) < MAX_UNIX_SOCKET_PATH_BYTES

    # Long home path >= 100 bytes falls back to /tmp/praisonai-{uid}/c.sock
    long_home = "/Users/" + ("a" * 60)
    kind2, ep2 = resolve_ipc_endpoint("darwin", home=long_home)
    assert kind2 == "unix"
    assert ep2 == f"/tmp/praisonai-{os.getuid()}/c.sock"
    assert len(ep2.encode("utf-8")) < MAX_UNIX_SOCKET_PATH_BYTES

    # AST check: bridge.py must have ZERO os.umask calls
    src = inspect.getsource(bridge_mod)
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "umask":
            pytest.fail("bridge.py must not call os.umask()")
        if isinstance(node, ast.Name) and node.id == "umask":
            pytest.fail("bridge.py must not reference umask")


def test_verify_private_dir_and_live_socket_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("PRAISONAI_ALLOW_NETWORK", "1")

    # Creates missing dir with 0o700
    fresh = tmp_path / "fresh_ipc_dir"
    _verify_private_dir(fresh)
    assert stat.S_IMODE(os.lstat(fresh).st_mode) == 0o700

    # Rejects symlink squatting
    real_target = tmp_path / "real_target"
    real_target.mkdir(mode=0o700)
    os.chmod(real_target, 0o700)
    link_dir = tmp_path / "symlink_dir"
    link_dir.symlink_to(real_target)
    with pytest.raises(PermissionError, match="symlink"):
        _verify_private_dir(link_dir)

    # Rejects group/world-accessible directory (0o755)
    loose_dir = tmp_path / "loose_dir"
    loose_dir.mkdir(mode=0o755)
    os.chmod(loose_dir, 0o755)
    with pytest.raises(PermissionError, match="unsafe permissions"):
        _verify_private_dir(loose_dir)

    # Rejects regular file masquerading as dir
    reg_file = tmp_path / "not_a_dir"
    reg_file.write_text("hi")
    with pytest.raises(PermissionError, match="not a directory"):
        _verify_private_dir(reg_file)

    # bind_secure_unix_socket refuses to unlink a socket in use by a live process
    with tempfile.TemporaryDirectory(prefix="prai-live-") as td:
        sock_path = Path(td) / "live.sock"
        srv = bind_secure_unix_socket(sock_path)
        srv.listen(1)
        try:
            with pytest.raises(OSError, match="already in use by live process"):
                bind_secure_unix_socket(sock_path)
        finally:
            srv.close()

        # Once closed (stale socket), rebinding succeeds cleanly
        srv2 = bind_secure_unix_socket(sock_path)
        try:
            assert stat.S_IMODE(os.lstat(sock_path).st_mode) == 0o600
        finally:
            srv2.close()
            if sock_path.exists():
                sock_path.unlink()

        # Symlink at socket path itself is rejected
        sym_sock = Path(td) / "sym.sock"
        sym_sock.symlink_to(Path(td) / "nonexistent")
        with pytest.raises(PermissionError, match="symlink"):
            bind_secure_unix_socket(sym_sock)


# ---------------------------------------------------------------------------
# 4. Pure-Stdlib ctypes Overlapped Named Pipe + Dynamic User SID SDDL
# ---------------------------------------------------------------------------


class _FakeKernel32:
    """In-memory mock of Win32 kernel32 overlapped Named Pipe APIs for cross-platform CI."""

    def __init__(
        self,
        *,
        busy_attempts: int = 0,
        read_chunks: List[bytes] | None = None,
        read_pending: bool = True,
        write_pending: bool = True,
        timeout_on_read: bool = False,
        block_read_event: threading.Event | None = None,
        on_write: Any = None,
    ) -> None:
        self.busy_attempts = busy_attempts
        self.create_calls = 0
        self.wait_pipe_calls: List[Tuple[str, int]] = []
        self.create_flags: List[int] = []
        self.events_created: List[int] = []
        self.closed_handles: List[int] = []
        self.cancel_calls: List[int] = []
        self.written_data = bytearray()
        self.read_events_used: List[int] = []
        self.write_events_used: List[int] = []

        self._next_handle = 100
        self._pipe_handle = 42
        self._read_chunks = list(read_chunks or [])
        self._read_pending = read_pending
        self._write_pending = write_pending
        self._timeout_on_read = timeout_on_read
        self._block_read_event = block_read_event
        self._on_write = on_write
        self._cancelled = False
        self._read_cond = threading.Condition()
        self._tls = threading.local()
        self._pending_by_event: Dict[int, Tuple[Any, int, bytes]] = {}
        self._lock = threading.Lock()

    def push_read_chunk(self, data: bytes) -> None:
        with self._read_cond:
            self._read_chunks.append(data)
            self._read_cond.notify_all()

    def _set_err(self, code: int) -> None:
        self._tls.last_error = code

    def GetLastError(self) -> int:
        return int(getattr(self._tls, "last_error", 0))

    def CreateFileW(
        self, name: str, access: int, share: int, sec: Any, disp: int, flags: int, tmpl: Any
    ) -> int:
        self.create_calls += 1
        self.create_flags.append(flags)
        if self.create_calls <= self.busy_attempts:
            self._set_err(_ERROR_PIPE_BUSY)
            return -1
        self._set_err(0)
        return self._pipe_handle

    def WaitNamedPipeW(self, name: str, timeout_ms: int) -> int:
        self.wait_pipe_calls.append((name, timeout_ms))
        return 1

    def CreateEventW(self, sec: Any, manual: bool, init: bool, name: Any) -> int:
        with self._lock:
            h = self._next_handle
            self._next_handle += 1
            self.events_created.append(h)
            return h

    def ResetEvent(self, h: int) -> int:
        return 1

    def ReadFile(self, handle: int, buf: Any, n: int, nread_ref: Any, ov_ref: Any) -> int:
        ov = ov_ref._obj
        ev = int(ov.hEvent)
        self.read_events_used.append(ev)

        if self._block_read_event is not None:
            self._block_read_event.wait(timeout=2.0)

        with self._read_cond:
            if self._on_write is not None:
                while not self._read_chunks and not self._cancelled:
                    self._read_cond.wait(timeout=0.5)
            if not self._read_chunks or self._cancelled:
                self._set_err(_ERROR_BROKEN_PIPE)
                return 0
            chunk = self._read_chunks.pop(0)
            if len(chunk) > n:
                self._read_chunks.insert(0, chunk[n:])
                chunk = chunk[:n]

        if self._read_pending:
            self._pending_by_event[ev] = (buf, len(chunk), chunk)
            self._set_err(_ERROR_IO_PENDING)
            return 0
        ctypes.memmove(buf, chunk, len(chunk))
        nread_ref._obj.value = len(chunk)
        self._set_err(0)
        return 1

    def WriteFile(self, handle: int, buf: Any, n: int, nwritten_ref: Any, ov_ref: Any) -> int:
        ov = ov_ref._obj
        ev = int(ov.hEvent)
        self.write_events_used.append(ev)
        data = bytes(buf.raw[:n])
        if self._write_pending:
            self._pending_by_event[ev] = (None, len(data), data)
            self._set_err(_ERROR_IO_PENDING)
            return 0
        self.written_data.extend(data)
        nwritten_ref._obj.value = len(data)
        self._set_err(0)
        return 1

    def WaitForSingleObject(self, ev: int, timeout_ms: int) -> int:
        if self._timeout_on_read and ev == self.events_created[0]:
            return _WAIT_TIMEOUT
        return _WAIT_OBJECT_0

    def GetOverlappedResult(self, handle: int, ov_ref: Any, nbytes_ref: Any, wait: bool) -> int:
        ov = ov_ref._obj
        ev = int(ov.hEvent)
        if self._cancelled:
            self._pending_by_event.pop(ev, None)
            self.wait_after_cancel_calls = getattr(self, "wait_after_cancel_calls", 0) + (
                1 if wait else 0
            )
            nbytes_ref._obj.value = 0
            self._set_err(995)  # ERROR_OPERATION_ABORTED
            return 0
        entry = self._pending_by_event.pop(ev, None)
        if entry is None:
            self._set_err(_ERROR_BROKEN_PIPE)
            return 0
        buf, count, data = entry
        if buf is not None:
            ctypes.memmove(buf, data, count)
        else:
            self.written_data.extend(data)
            if self._on_write is not None:
                self._on_write(self, data)
        nbytes_ref._obj.value = count
        self._set_err(0)
        return 1

    def CancelIoEx(self, handle: int, ov_ref: Any) -> int:
        self.cancel_calls.append(handle)
        with self._read_cond:
            self._cancelled = True
            self._read_cond.notify_all()
        return 1

    def CloseHandle(self, handle: int) -> int:
        self.closed_handles.append(handle)
        return 1


def test_overlapped_named_pipe_busy_retry_pending_io_and_separate_events():
    fake = _FakeKernel32(
        busy_attempts=2,
        read_chunks=[b"hello-", b"world"],
        read_pending=True,
        write_pending=True,
    )
    pipe = _OverlappedNamedPipe(
        r"\\.\pipe\praisonai-computer-test",
        timeout_s=2.0,
        _kernel32=fake,
        max_retries=4,
        base_backoff_s=0.01,
    )
    pipe.connect()

    # Verified FILE_FLAG_OVERLAPPED + exponential WaitNamedPipeW backoff
    assert fake.create_calls == 3
    assert all(f == _FILE_FLAG_OVERLAPPED for f in fake.create_flags)
    assert [ms for _, ms in fake.wait_pipe_calls] == [10, 20]

    # Separate read and write event handles created
    assert len(fake.events_created) == 2
    assert fake.events_created[0] != fake.events_created[1]

    # Overlapped read & write complete via ERROR_IO_PENDING -> GetOverlappedResult
    assert pipe.recv(64) == b"hello-"
    assert pipe.recv(64) == b"world"
    assert pipe.recv(64) == b""  # ERROR_BROKEN_PIPE -> EOF

    pipe.sendall(b"ping-stop")
    assert bytes(fake.written_data) == b"ping-stop"
    assert set(fake.read_events_used) == {fake.events_created[0]}
    assert set(fake.write_events_used) == {fake.events_created[1]}

    pipe.close()
    assert 42 in fake.cancel_calls
    assert set(fake.closed_handles) == {42, fake.events_created[0], fake.events_created[1]}


def test_overlapped_named_pipe_concurrent_write_while_read_blocked_and_timeout():
    # Prove write does NOT block while read is stalled on _read_event
    unblock_read = threading.Event()
    fake = _FakeKernel32(
        read_chunks=[b"late"],
        block_read_event=unblock_read,
    )
    pipe = _OverlappedNamedPipe(r"\\.\pipe\concurrent", timeout_s=2.0, _kernel32=fake)
    pipe.connect()

    read_out: List[bytes] = []
    rt = threading.Thread(target=lambda: read_out.append(pipe.recv(16)))
    rt.start()
    time.sleep(0.02)

    # Write succeeds immediately while reader thread is blocked inside ReadFile
    t0 = time.monotonic()
    pipe.sendall(b"urgent-stop")
    assert (time.monotonic() - t0) < 0.1
    assert bytes(fake.written_data) == b"urgent-stop"

    unblock_read.set()
    rt.join(timeout=2.0)
    assert read_out == [b"late"]
    pipe.close()

    # Timeout path cancels I/O and raises TimeoutError
    timeout_fake = _FakeKernel32(read_chunks=[b"never"], timeout_on_read=True)
    pipe2 = _OverlappedNamedPipe(r"\\.\pipe\timeout", timeout_s=0.1, _kernel32=timeout_fake)
    pipe2.connect()
    with pytest.raises(TimeoutError, match="timed out"):
        pipe2.recv(16)
    assert 42 in timeout_fake.cancel_calls
    assert getattr(timeout_fake, "wait_after_cancel_calls", 0) >= 1
    pipe2.close()


def test_bridge_driver_over_injected_overlapped_pipe():
    def _respond(fk: _FakeKernel32, data: bytes) -> None:
        ch, n = struct.unpack_from(WIRE_PREFIX_FORMAT, data, 0)
        if ch != int(WireChannel.RPC):
            return
        req = decode_jsonrpc_line(data[WIRE_PREFIX_LEN : WIRE_PREFIX_LEN + n])
        if req["method"] == "frontmost_app":
            resp = {
                "jsonrpc": "2.0",
                "id": req["id"],
                "result": {"pid": 321, "app_name": "Notepad"},
            }
            fk.push_read_chunk(
                encode_wire_frame(
                    WireChannel.RPC, (json.dumps(resp) + "\n").encode("utf-8")
                )
            )

    fake = _FakeKernel32(on_write=_respond)
    driver = DesktopBridgeDriver(
        endpoint=r"\\.\pipe\praisonai-computer-win",
        token="",
        session_id="win-sess",
        timeout_s=2.0,
        _kernel32=fake,
    )
    assert driver.transport == "named_pipe"
    assert driver.frontmost_app() == (321, "Notepad")
    driver.send_stop(reason="user")
    driver.close()

    # Verify both RPC request and stop notification were written in multiplexed wire format
    written = bytes(fake.written_data)
    ch1, n1 = struct.unpack_from(WIRE_PREFIX_FORMAT, written, 0)
    assert ch1 == int(WireChannel.RPC)
    req1 = decode_jsonrpc_line(written[WIRE_PREFIX_LEN : WIRE_PREFIX_LEN + n1])
    assert req1["method"] == "frontmost_app"

    off2 = WIRE_PREFIX_LEN + n1
    ch2, n2 = struct.unpack_from(WIRE_PREFIX_FORMAT, written, off2)
    assert ch2 == int(WireChannel.RPC)
    req2 = decode_jsonrpc_line(written[off2 + WIRE_PREFIX_LEN : off2 + WIRE_PREFIX_LEN + n2])
    assert req2["method"] == "stop"


def test_dynamic_windows_user_sid_sddl_validation():
    sid = "S-1-5-21-3623811015-3361044348-30300820-1013"
    sddl = build_user_sid_sddl(sid)
    assert sddl == f"D:P(A;;GA;;;SY)(A;;GA;;;{sid})"
    assert owner_dacl_sddl(sid) == sddl

    # Never uses broken Owner Rights ("OW")
    assert "OW" not in owner_dacl_sddl()
    assert "OW" not in DEFAULT_SYSTEM_SDDL

    # On non-Windows, current_windows_user_sid returns None and owner_dacl_sddl() returns safe default
    if os.name != "nt":
        assert current_windows_user_sid() is None
        assert owner_dacl_sddl() == DEFAULT_SYSTEM_SDDL

    # Reject invalid / injection SID strings
    for bad_sid in [
        "",
        "OW",
        "S-1-5",
        "S-2-5-21-100-200",
        "S-1-5-21-100)(A;;GA;;;WD",
        "S-1-5-21-abc-100",
    ]:
        with pytest.raises(ValueError, match="Invalid Windows user SID"):
            build_user_sid_sddl(bad_sid)


def test_call_rpc_per_call_timeout_framed_and_unframed(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("PRAISONAI_ALLOW_NETWORK", "1")
    with tempfile.TemporaryDirectory(prefix="prai-rpc-to-") as tmpdir:
        # 1. Framed mode: explicit timeout_s overrides short driver.timeout_s
        framed_sock = Path(tmpdir) / "framed.sock"
        srv_f = bind_secure_unix_socket(framed_sock)
        srv_f.listen(1)

        def _framed_worker() -> None:
            conn, _ = srv_f.accept()
            wlock = threading.Lock()
            with conn:
                while True:
                    hdr = _recv_exact(conn, WIRE_PREFIX_LEN)
                    if not hdr:
                        break
                    ch, length = struct.unpack(WIRE_PREFIX_FORMAT, hdr)
                    body = _recv_exact(conn, length)
                    if not body:
                        break
                    if ch != int(WireChannel.RPC):
                        continue
                    req = decode_jsonrpc_line(body)
                    method = req.get("method")
                    if method == "delayed_ok":
                        time.sleep(0.12)
                        _send_rpc_frame(
                            conn,
                            wlock,
                            {"jsonrpc": "2.0", "id": req["id"], "result": {"ok": True}},
                        )
                    elif method == "never":
                        continue

        tf = threading.Thread(target=_framed_worker, daemon=True)
        tf.start()
        driver_f = DesktopBridgeDriver(
            endpoint=str(framed_sock),
            token="",
            session_id="s-to-f",
            timeout_s=0.05,
            framed=True,
        )
        try:
            assert driver_f.call_rpc("delayed_ok", timeout_s=0.5) == {"ok": True}
            with pytest.raises(TimeoutError, match="0.08s"):
                driver_f.call_rpc("never", timeout_s=0.08)
        finally:
            driver_f.close()
            srv_f.close()
            tf.join(timeout=2.0)

        # 2. Legacy unframed mode: explicit timeout_s succeeds and restores socket timeout
        raw_sock = Path(tmpdir) / "raw.sock"
        srv_u = bind_secure_unix_socket(raw_sock)
        srv_u.listen(1)

        def _unframed_worker() -> None:
            conn, _ = srv_u.accept()
            buf = bytearray()
            with conn:
                while True:
                    chunk = conn.recv(4096)
                    if not chunk:
                        break
                    buf.extend(chunk)
                    while b"\n" in buf:
                        nl = buf.index(b"\n")
                        line = bytes(buf[: nl + 1])
                        del buf[: nl + 1]
                        req = decode_jsonrpc_line(line)
                        if req.get("method") == "delayed_ok":
                            time.sleep(0.12)
                            resp = (
                                json.dumps(
                                    {"jsonrpc": "2.0", "id": req["id"], "result": {"ok": True}}
                                )
                                + "\n"
                            ).encode("utf-8")
                            conn.sendall(resp)

        tu = threading.Thread(target=_unframed_worker, daemon=True)
        tu.start()
        driver_u = DesktopBridgeDriver(
            endpoint=str(raw_sock),
            token="",
            session_id="s-to-u",
            timeout_s=0.05,
            framed=False,
        )
        try:
            assert driver_u.call_rpc("delayed_ok", timeout_s=0.5) == {"ok": True}
            assert driver_u._sock is not None
            assert driver_u._sock.gettimeout() == pytest.approx(0.05)
        finally:
            driver_u.close()
            srv_u.close()
            tu.join(timeout=2.0)
