"""DesktopBridgeDriver: authenticated local IPC over 0600 UDS / Named Pipe.

Wire protocol matches ``praisonai-desktop/src-tauri/src/computer/ipc.rs``:
- Exact 13-byte Big-Endian binary ``MediaFrame`` header (``struct.pack('>BdI', kind, ts, seq)``)
  followed by payload bytes, capped at 16 MiB.
- NDJSON JSON-RPC 2.0 control plane including asynchronous ``stop`` cancellation.
- ``EXIT_WITH_PARENT=1`` orphan-prevention support.
"""

from __future__ import annotations

import base64
import json
import logging
import math
import os
import socket
import struct
import sys
import threading
import time
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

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
from praisonai.computer.drivers.base import BaseComputerDriver
from praisonai.computer.privacy import redact_a11y_tree

logger = logging.getLogger(__name__)

MEDIA_FRAME_HEADER_FORMAT: str = ">BdI"
MEDIA_FRAME_HEADER_LEN: int = struct.calcsize(MEDIA_FRAME_HEADER_FORMAT)  # 13 bytes
MAX_MEDIA_FRAME_BYTES: int = 16 * 1024 * 1024  # 16 MiB
OWNER_ONLY_DACL_SDDL: str = "D:(A;;GA;;;OW)"
_NAMED_PIPE_PREFIX: str = "\\\\.\\pipe\\"
_SHARED_TMP_DIRS = frozenset({"/tmp", "/private/tmp", "/var/tmp", "/private/var/tmp"})


class MediaFrameKind(IntEnum):
    """Binary media payload discriminator byte (``B`` in ``>BdI``)."""

    JPEG = 0x01
    PCM16K_IN = 0x02
    PCM24K_OUT = 0x03


class MediaFrameError(ValueError):
    """Raised when encoding or decoding an invalid binary ``MediaFrame``."""


@dataclass(frozen=True)
class MediaFrame:
    """Wire-level binary media frame (13-byte Big-Endian ``>BdI`` + payload)."""

    kind: MediaFrameKind
    timestamp: float
    seq: int
    payload: bytes

    def encode(self) -> bytes:
        """Encode to exact 13-byte Big-Endian ``>BdI`` header + payload bytes."""
        try:
            kind_enum = MediaFrameKind(int(self.kind))
        except ValueError as exc:
            raise MediaFrameError(f"Unknown media frame kind: {self.kind!r}") from exc

        ts = float(self.timestamp)
        if not math.isfinite(ts):
            raise MediaFrameError("MediaFrame timestamp must be finite")

        seq_int = int(self.seq)
        if seq_int < 0 or seq_int > 0xFFFFFFFF:
            raise MediaFrameError(f"MediaFrame seq out of uint32 range: {seq_int}")

        total = MEDIA_FRAME_HEADER_LEN + len(self.payload)
        if total > MAX_MEDIA_FRAME_BYTES:
            raise MediaFrameError(
                f"MediaFrame oversized: {total} bytes exceeds {MAX_MEDIA_FRAME_BYTES} byte cap"
            )

        header = struct.pack(MEDIA_FRAME_HEADER_FORMAT, int(kind_enum), ts, seq_int)
        return header + self.payload

    @classmethod
    def decode(cls, data: bytes | bytearray | memoryview) -> "MediaFrame":
        """Decode from exact 13-byte Big-Endian ``>BdI`` header + payload bytes."""
        raw = bytes(data)
        if len(raw) < MEDIA_FRAME_HEADER_LEN:
            raise MediaFrameError(
                f"MediaFrame truncated: got {len(raw)} bytes, need at least {MEDIA_FRAME_HEADER_LEN}"
            )
        if len(raw) > MAX_MEDIA_FRAME_BYTES:
            raise MediaFrameError(
                f"MediaFrame oversized: {len(raw)} bytes exceeds {MAX_MEDIA_FRAME_BYTES} byte cap"
            )
        kind_byte, ts, seq = struct.unpack_from(MEDIA_FRAME_HEADER_FORMAT, raw, 0)
        try:
            kind_enum = MediaFrameKind(kind_byte)
        except ValueError as exc:
            raise MediaFrameError(
                f"Unknown media frame kind: 0x{kind_byte:02x}"
            ) from exc
        if not math.isfinite(ts):
            raise MediaFrameError("MediaFrame timestamp must be finite")
        return cls(
            kind=kind_enum,
            timestamp=ts,
            seq=seq,
            payload=raw[MEDIA_FRAME_HEADER_LEN:],
        )


def encode_jsonrpc_request(
    method: str,
    params: Optional[Dict[str, Any]] = None,
    req_id: Optional[Any] = None,
) -> bytes:
    """Encode a JSON-RPC 2.0 request/notification as an NDJSON line."""
    msg: Dict[str, Any] = {
        "jsonrpc": "2.0",
        "method": method,
        "params": params if params is not None else {},
    }
    if req_id is not None:
        msg["id"] = req_id
    return (json.dumps(msg, separators=(",", ":")) + "\n").encode("utf-8")


def encode_jsonrpc_stop(session_id: str, reason: str = "user") -> bytes:
    """Encode an asynchronous JSON-RPC 2.0 ``stop`` cancellation notification."""
    return encode_jsonrpc_request(
        "stop",
        {"session_id": session_id, "reason": reason},
        req_id=None,
    )


def decode_jsonrpc_line(line: bytes | str) -> Dict[str, Any]:
    """Decode one NDJSON JSON-RPC 2.0 line."""
    text = line.decode("utf-8") if isinstance(line, (bytes, bytearray)) else str(line)
    obj = json.loads(text.strip())
    if not isinstance(obj, dict):
        raise ValueError("JSON-RPC message must be a JSON object")
    return obj


def _sanitize_user(user: Optional[str]) -> str:
    cleaned = "".join(
        ch for ch in (user or "") if ch.isascii() and (ch.isalnum() or ch in "-_")
    )[:48]
    return cleaned or "default"


def resolve_ipc_endpoint(
    platform: Optional[str] = None,
    home: Optional[Path | str] = None,
    xdg_runtime_dir: Optional[Path | str] = None,
    user: Optional[str] = None,
) -> Tuple[str, str]:
    """Resolve platform-specific local IPC endpoint matching Rust ``ipc.rs``.

    Returns ``("unix", path)`` on macOS/Linux or ``("named_pipe", pipe_name)``
    on Windows.
    """
    plat = (platform or sys.platform).lower()
    home_path = Path(home) if home is not None else Path.home()
    user_str = user if user is not None else (os.environ.get("USER") or os.environ.get("USERNAME"))

    if plat in ("darwin", "mac", "macos"):
        return (
            "unix",
            str(home_path / "Library" / "Application Support" / "PraisonAI" / "computer.sock"),
        )
    if plat in ("win32", "windows"):
        return ("named_pipe", rf"\\.\pipe\praisonai-computer-{_sanitize_user(user_str)}")
    xdg = str(xdg_runtime_dir) if xdg_runtime_dir is not None else os.environ.get("XDG_RUNTIME_DIR", "")
    if xdg.strip():
        return ("unix", str(Path(xdg) / "praisonai-computer.sock"))
    uid = os.getuid() if hasattr(os, "getuid") else _sanitize_user(user_str)
    return ("unix", f"/tmp/praisonai-{uid}/praisonai-computer.sock")


def _user_tmp_socket_dir() -> Path:
    uid = os.getuid() if hasattr(os, "getuid") else _sanitize_user(
        os.environ.get("USER") or os.environ.get("USERNAME")
    )
    user_dir = Path(f"/tmp/praisonai-{uid}")
    user_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(user_dir, 0o700)
    return user_dir


def bind_secure_unix_socket(path: Optional[Path | str] = None) -> socket.socket:
    """Bind an ``AF_UNIX`` socket with ``0600`` mode and ``0700`` on newly created dirs."""
    if path is None or not str(path).strip():
        sock_path = _user_tmp_socket_dir() / "praisonai-computer.sock"
    else:
        sock_path = Path(path)
        parent = sock_path.parent
        missing: List[Path] = []
        cur = parent
        while not cur.exists():
            missing.append(cur)
            next_parent = cur.parent
            if next_parent == cur:
                break
            cur = next_parent
        for d in reversed(missing):
            try:
                d.mkdir(mode=0o700, exist_ok=False)
            except FileExistsError:
                continue
            if str(d.resolve()) not in _SHARED_TMP_DIRS:
                try:
                    os.chmod(d, 0o700)
                except OSError as exc:
                    logger.debug(
                        "Failed to chmod created unix socket parent dir %s: %s", d, exc
                    )
    if sock_path.exists():
        sock_path.unlink()
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    old_umask = os.umask(0o177)
    try:
        srv.bind(str(sock_path))
    except Exception:
        srv.close()
        raise
    finally:
        os.umask(old_umask)
    os.chmod(sock_path, 0o600)
    return srv


def owner_dacl_sddl() -> str:
    """Return Windows Named Pipe owner-only SDDL security descriptor string."""
    return OWNER_ONLY_DACL_SDDL


def install_exit_with_parent(
    *,
    force: bool = False,
    poll_interval_s: float = 0.5,
    on_parent_exit: Optional[Callable[[], Any]] = None,
    getppid: Callable[[], int] = os.getppid,
) -> Optional[threading.Thread]:
    """Ensure sidecar exits if its parent dies when ``EXIT_WITH_PARENT=1``.

    Uses ``prctl(PR_SET_PDEATHSIG, SIGTERM)`` on Linux when available and a
    lightweight daemon watcher thread on all platforms.
    """
    if not force and os.environ.get("EXIT_WITH_PARENT", "").strip() != "1":
        return None

    initial_ppid = getppid()

    if sys.platform.startswith("linux") and on_parent_exit is None:
        try:
            import ctypes
            import signal

            libc = ctypes.CDLL("libc.so.6")
            PR_SET_PDEATHSIG = 1
            libc.prctl(PR_SET_PDEATHSIG, signal.SIGTERM)
        except Exception as exc:
            logger.debug("PR_SET_PDEATHSIG unavailable: %s", exc)

    def _watch() -> None:
        while True:
            time.sleep(poll_interval_s)
            current_ppid = getppid()
            if current_ppid != initial_ppid or current_ppid <= 1:
                logger.info(
                    "Parent process exited (initial=%d current=%d); shutting down sidecar",
                    initial_ppid,
                    current_ppid,
                )
                if on_parent_exit is not None:
                    on_parent_exit()
                else:
                    os._exit(0)
                return

    thread = threading.Thread(
        target=_watch, name="praisonai-exit-with-parent", daemon=True
    )
    thread.start()
    return thread


class DesktopBridgeDriver(BaseComputerDriver):
    """``ComputerDriverProtocol`` client communicating with the Tauri Desktop bridge."""

    def __init__(
        self,
        *,
        endpoint: Optional[str] = None,
        token: Optional[str] = None,
        session_id: str = "",
        timeout_s: float = 10.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        env_endpoint = os.environ.get("PRAISONAI_COMPUTER_SOCKET", "").strip()
        if endpoint is not None:
            self.transport = "named_pipe" if endpoint.startswith(_NAMED_PIPE_PREFIX) else "unix"
            self.endpoint = endpoint
        elif env_endpoint:
            self.transport = (
                "named_pipe" if env_endpoint.startswith(_NAMED_PIPE_PREFIX) else "unix"
            )
            self.endpoint = env_endpoint
        else:
            self.transport, self.endpoint = resolve_ipc_endpoint()

        self.token = token or os.environ.get("PRAISONAI_COMPUTER_TOKEN", "")
        self.session_id = session_id
        self.timeout_s = float(timeout_s)
        self._sock: Optional[socket.socket] = None
        self._read_buf = bytearray()
        self._conn_lock = threading.Lock()
        self._rpc_lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._next_id: int = 0

    def _connect_locked(self) -> socket.socket:
        if self._sock is not None:
            return self._sock
        if self.transport == "named_pipe":
            raise RuntimeError(
                "Windows Named Pipe client requires Windows pywin32/win32file."
            )
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout_s)
        try:
            sock.connect(self.endpoint)
        except Exception:
            sock.close()
            raise
        self._read_buf.clear()
        self._sock = sock
        return sock

    def connect(self) -> None:
        """Open connection to the local desktop IPC endpoint."""
        with self._conn_lock:
            self._connect_locked()

    def _ensure_connected(self) -> socket.socket:
        with self._conn_lock:
            return self._connect_locked()

    def _invalidate_connection(
        self, expected_sock: Optional[socket.socket] = None
    ) -> None:
        with self._conn_lock:
            sock = self._sock
            if expected_sock is not None and sock is not expected_sock:
                return
            self._read_buf.clear()
            if sock is not None:
                self._sock = None
                try:
                    sock.close()
                except OSError as exc:
                    logger.debug("Ignoring socket close error: %s", exc)

    def _readline(self, sock: socket.socket) -> bytes:
        while True:
            nl = self._read_buf.find(b"\n")
            if nl != -1:
                if nl + 1 > MAX_MEDIA_FRAME_BYTES:
                    self._read_buf.clear()
                    raise ValueError(
                        f"JSON-RPC line exceeds maximum size ({MAX_MEDIA_FRAME_BYTES} bytes)"
                    )
                line = bytes(self._read_buf[: nl + 1])
                del self._read_buf[: nl + 1]
                return line
            if len(self._read_buf) > MAX_MEDIA_FRAME_BYTES:
                self._read_buf.clear()
                raise ValueError(
                    f"JSON-RPC line exceeds maximum size ({MAX_MEDIA_FRAME_BYTES} bytes)"
                )
            chunk = sock.recv(4096)
            if not chunk:
                if self._read_buf:
                    line = bytes(self._read_buf)
                    self._read_buf.clear()
                    return line
                raise ConnectionError("Desktop bridge closed connection")
            self._read_buf.extend(chunk)

    def call_rpc(
        self, method: str, params: Optional[Dict[str, Any]] = None
    ) -> Any:
        """Send an authenticated NDJSON JSON-RPC 2.0 request and await its response."""
        with self._rpc_lock:
            sock = self._ensure_connected()
            self._next_id += 1
            req_id = self._next_id
            payload = dict(params or {})
            if self.token:
                payload.setdefault("token", self.token)
            if self.session_id:
                payload.setdefault("session_id", self.session_id)
            wire = encode_jsonrpc_request(method, payload, req_id=req_id)
            try:
                with self._write_lock:
                    sock.sendall(wire)
                resp = decode_jsonrpc_line(self._readline(sock))
            except Exception:
                self._invalidate_connection(expected_sock=sock)
                raise
            if resp.get("id") != req_id:
                self._invalidate_connection(expected_sock=sock)
                raise RuntimeError(
                    f"DesktopBridge RPC response id mismatch: expected {req_id!r}, got {resp.get('id')!r}"
                )
            if resp.get("error"):
                err = resp["error"]
                raise RuntimeError(
                    f"DesktopBridge RPC error ({err.get('code')}): {err.get('message')}"
                )
            return resp.get("result")

    def send_stop(self, reason: str = "user") -> None:
        """Send an asynchronous NDJSON ``stop`` notification without blocking on RPC lock."""
        sock = self._ensure_connected()
        wire = encode_jsonrpc_stop(self.session_id or "default", reason=reason)
        with self._write_lock:
            sock.sendall(wire)

    def send_media_frame(self, frame: MediaFrame) -> None:
        """Send a length-prefixed 13-byte binary ``MediaFrame`` over the bridge."""
        sock = self._ensure_connected()
        encoded = frame.encode()
        prefix = struct.pack(">I", len(encoded))
        with self._write_lock:
            sock.sendall(prefix + encoded)

    def recv_media_frame(self) -> MediaFrame:
        """Receive a length-prefixed 13-byte binary ``MediaFrame`` from the bridge."""
        with self._rpc_lock:
            sock = self._ensure_connected()
            try:
                len_raw = self._recv_exact(sock, 4)
                (frame_len,) = struct.unpack(">I", len_raw)
                if frame_len > MAX_MEDIA_FRAME_BYTES:
                    raise MediaFrameError(
                        f"Incoming MediaFrame length {frame_len} exceeds cap {MAX_MEDIA_FRAME_BYTES}"
                    )
                body = self._recv_exact(sock, frame_len)
                return MediaFrame.decode(body)
            except Exception:
                self._invalidate_connection(expected_sock=sock)
                raise

    def _recv_exact(self, sock: socket.socket, n: int) -> bytes:
        buf = bytearray()
        if self._read_buf:
            take = min(n, len(self._read_buf))
            buf.extend(self._read_buf[:take])
            del self._read_buf[:take]
        while len(buf) < n:
            chunk = sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("Unexpected EOF reading binary MediaFrame")
            buf.extend(chunk)
        return bytes(buf)

    # ------------------------------------------------------------------
    # ComputerDriverProtocol methods
    # ------------------------------------------------------------------

    def list_displays(self) -> List[DisplayGeometry]:
        res = self.call_rpc("list_displays") or []
        return [
            DisplayGeometry(
                display_id=str(d["display_id"]),
                x=float(d.get("x", 0.0)),
                y=float(d.get("y", 0.0)),
                width_pt=float(d["width_pt"]),
                height_pt=float(d["height_pt"]),
                width_px=int(d["width_px"]),
                height_px=int(d["height_px"]),
                scale_factor=float(d.get("scale_factor", 1.0)),
                is_primary=bool(d.get("is_primary", False)),
            )
            for d in res
        ]

    def capture_frame(
        self,
        display_id: Optional[str] = None,
        app_scope: Optional[Sequence[str]] = None,
    ) -> FrameEnvelope:
        res = self.call_rpc(
            "capture_frame",
            {
                "display_id": display_id,
                "app_scope": list(app_scope) if app_scope is not None else None,
            },
        )
        g = res["geometry"]
        geom = DisplayGeometry(
            display_id=str(g["display_id"]),
            x=float(g.get("x", 0.0)),
            y=float(g.get("y", 0.0)),
            width_pt=float(g["width_pt"]),
            height_pt=float(g["height_pt"]),
            width_px=int(g["width_px"]),
            height_px=int(g["height_px"]),
            scale_factor=float(g.get("scale_factor", 1.0)),
            is_primary=bool(g.get("is_primary", False)),
        )
        img_bytes = base64.b64decode(res["image_b64"])
        return FrameEnvelope(
            image_bytes=img_bytes,
            mime_type=str(res.get("mime_type", "image/jpeg")),
            width=int(res["width"]),
            height=int(res["height"]),
            generation_id=int(res.get("generation_id", self.fence.current_generation)),
            capture_ntp_ms=int(res.get("capture_ntp_ms", int(time.time() * 1000))),
            geometry=geom,
            display_id=str(res.get("display_id", geom.display_id)),
        )

    def snapshot_a11y(
        self,
        pid: Optional[int] = None,
        redact_secrets: bool = True,
    ) -> A11yTree:
        res = self.call_rpc(
            "snapshot_a11y", {"pid": pid, "redact_secrets": redact_secrets}
        ) or {}

        def _parse_node(raw: Dict[str, Any]) -> A11yNode:
            b = raw.get("bounds")
            rect = (
                NormRect(
                    x=float(b["x"]),
                    y=float(b["y"]),
                    width=float(b["width"]),
                    height=float(b["height"]),
                )
                if isinstance(b, dict)
                else None
            )
            return A11yNode(
                ref_id=str(raw["ref_id"]),
                role=str(raw.get("role", "")),
                name=str(raw.get("name", "")),
                value=str(raw.get("value", "")),
                bounds=rect,
                enabled=bool(raw.get("enabled", True)),
                focused=bool(raw.get("focused", False)),
                secure=bool(raw.get("secure", False)),
                pid=raw.get("pid"),
                children=tuple(_parse_node(c) for c in raw.get("children", ())),
            )

        tree = A11yTree(
            nodes=tuple(_parse_node(n) for n in res.get("nodes", ())),
            app_name=str(res.get("app_name", "")),
            bundle_id=str(res.get("bundle_id", "")),
            pid=res.get("pid"),
            truncated=bool(res.get("truncated", False)),
        )
        return redact_a11y_tree(tree) if redact_secrets else tree

    def execute_action(self, action: ComputerAction) -> ActionResult:
        if not self.fence.validate(action.generation_id):
            return ActionResult(
                success=False,
                stale_fence=True,
                blocked_reason="stale_fence",
                message="stale_generation_id",
            )
        params: Dict[str, Any] = {
            "verb": action.verb,
            "point": {"x": action.point.x, "y": action.point.y}
            if action.point is not None
            else None,
            "end_point": {"x": action.end_point.x, "y": action.end_point.y}
            if action.end_point is not None
            else None,
            "text": action.text,
            "key": action.key,
            "keys": list(action.keys),
            "delta_x": action.delta_x,
            "delta_y": action.delta_y,
            "target_ref": action.target_ref,
            "target_pid": action.target_pid,
            "app_name": action.app_name,
            "generation_id": action.generation_id,
            "duration_ms": action.duration_ms,
            "metadata": action.metadata,
        }
        res = self.call_rpc("execute_action", params) or {}
        return ActionResult(
            success=bool(res.get("success", False)),
            action_id=str(res.get("action_id", "")),
            message=str(res.get("message", "")),
            delivered_via=str(res.get("delivered_via", "desktop_bridge")),
            stale_fence=bool(res.get("stale_fence", False)),
            blocked_reason=str(res.get("blocked_reason", "")),
            metadata=dict(res.get("metadata", {})),
        )

    def release_all_modifiers(self) -> None:
        self.call_rpc("release_all_modifiers")

    def frontmost_app(self) -> Tuple[Optional[int], str]:
        res = self.call_rpc("frontmost_app") or {}
        return (res.get("pid"), str(res.get("app_name", "")))

    def window_at(
        self,
        point: NormPoint,
        display_id: Optional[str] = None,
    ) -> Tuple[Optional[int], str]:
        params: Dict[str, Any] = {"x": point.x, "y": point.y}
        if display_id is not None:
            params["display_id"] = display_id
        res = self.call_rpc("window_at", params) or {}
        return (res.get("pid"), str(res.get("app_name", "")))

    def is_secure_input_active(self) -> bool:
        res = self.call_rpc("is_secure_input_active")
        return bool(res)

    def close(self) -> None:
        self._invalidate_connection()
        super().close()


__all__ = [
    "MEDIA_FRAME_HEADER_FORMAT",
    "MEDIA_FRAME_HEADER_LEN",
    "MAX_MEDIA_FRAME_BYTES",
    "OWNER_ONLY_DACL_SDDL",
    "MediaFrameKind",
    "MediaFrameError",
    "MediaFrame",
    "encode_jsonrpc_request",
    "encode_jsonrpc_stop",
    "decode_jsonrpc_line",
    "resolve_ipc_endpoint",
    "bind_secure_unix_socket",
    "owner_dacl_sddl",
    "install_exit_with_parent",
    "DesktopBridgeDriver",
]
