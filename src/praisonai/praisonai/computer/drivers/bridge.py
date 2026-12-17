"""DesktopBridgeDriver: authenticated local IPC over 0600 UDS / Overlapped Named Pipe.

Wire protocol matches ``praisonai-desktop/src-tauri/src/computer/ipc.rs``:
- Unified 5-byte Big-Endian multiplexed framing prefix (``>BI``: 1B channel + 4B length)
  with ``WireChannel.RPC = 0x00`` and ``WireChannel.MEDIA = 0x01``.
- Exact 13-byte Big-Endian binary ``MediaFrame`` header (``struct.pack('>BdI', kind, ts, seq)``)
  followed by payload bytes (4 MiB cap for JPEG frames on the multiplexed channel;
  16 MiB cap on raw ``MediaFrame`` codec for backward compatibility).
- JSON-RPC 2.0 control plane with first-frame ``auth`` handshake, asynchronous ``stop``
  cancellation, unsolicited server notifications (``stop``, ``preempt``, ``confirm_decision``),
  and optional legacy ``framed=False`` NDJSON fallback.
- ``EXIT_WITH_PARENT=1`` orphan-prevention support.
"""

from __future__ import annotations

import base64
from collections import deque
import ctypes
import errno
import json
import logging
import math
import os
import queue
import re
import socket
import stat
import struct
import sys
import threading
import time
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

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
MAX_VIDEO_FRAME_BYTES: int = 4 * 1024 * 1024  # 4 MiB for multiplexed JPEG frames
WIRE_PREFIX_FORMAT: str = ">BI"
WIRE_PREFIX_LEN: int = struct.calcsize(WIRE_PREFIX_FORMAT)  # 5 bytes
MAX_UNIX_SOCKET_PATH_BYTES: int = 100
DEFAULT_SYSTEM_SDDL: str = "D:P(A;;GA;;;SY)(A;;GA;;;PS)"
_WINDOWS_SID_RE = re.compile(r"^S-1-\d+(?:-\d+)+$")
_NAMED_PIPE_PREFIX: str = "\\\\.\\pipe\\"
_SHARED_TMP_DIRS = frozenset({"/tmp", "/private/tmp", "/var/tmp", "/private/var/tmp"})

# Win32 constants for overlapped Named Pipe client
_GENERIC_READ: int = 0x80000000
_GENERIC_WRITE: int = 0x40000000
_OPEN_EXISTING: int = 3
_FILE_FLAG_OVERLAPPED: int = 0x40000000
_ERROR_PIPE_BUSY: int = 231
_ERROR_IO_PENDING: int = 997
_ERROR_BROKEN_PIPE: int = 109
_ERROR_MORE_DATA: int = 234
_WAIT_OBJECT_0: int = 0x00000000
_WAIT_TIMEOUT: int = 0x00000102
_INFINITE: int = 0xFFFFFFFF
_INVALID_HANDLE_VALUES = frozenset({0, -1, 0xFFFFFFFF, 0xFFFFFFFFFFFFFFFF})

_BRIDGE_ENV_LOCK = threading.RLock()


def get_bridge_env_pair() -> Tuple[str, str]:
    """Atomically read ``(PRAISONAI_COMPUTER_SOCKET, PRAISONAI_COMPUTER_TOKEN)``."""
    with _BRIDGE_ENV_LOCK:
        return (
            os.environ.get("PRAISONAI_COMPUTER_SOCKET", "").strip(),
            os.environ.get("PRAISONAI_COMPUTER_TOKEN", ""),
        )


def set_bridge_env_pair(socket_path: str, token: str) -> None:
    """Atomically write ``PRAISONAI_COMPUTER_SOCKET`` and ``PRAISONAI_COMPUTER_TOKEN``."""
    with _BRIDGE_ENV_LOCK:
        os.environ["PRAISONAI_COMPUTER_SOCKET"] = str(socket_path)
        os.environ["PRAISONAI_COMPUTER_TOKEN"] = str(token)


class WireChannel(IntEnum):
    """Multiplexed IPC wire channel discriminator byte (``B`` in ``>BI``)."""

    RPC = 0x00
    MEDIA = 0x01


class MediaFrameKind(IntEnum):
    """Binary media payload discriminator byte (``B`` in ``>BdI``)."""

    JPEG = 0x01
    PCM16K_IN = 0x02
    PCM24K_OUT = 0x03


class MediaFrameError(ValueError):
    """Raised when encoding or decoding an invalid binary ``MediaFrame``."""


class DesktopBridgeRPCError(RuntimeError):
    """Raised when the desktop bridge returns a JSON-RPC 2.0 error object."""

    def __init__(self, code: Optional[int], message: str) -> None:
        self.code: Optional[int] = code
        self.rpc_message: str = str(message or "")
        super().__init__(f"DesktopBridge RPC error ({code}): {self.rpc_message}")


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


def encode_wire_frame(channel: WireChannel, body: bytes) -> bytes:
    """Encode a multiplexed wire frame as ``[1B channel][4B BE len][body]``."""
    try:
        ch_enum = WireChannel(int(channel))
    except ValueError as exc:
        raise ValueError(f"Unknown wire channel: {channel!r}") from exc

    body_bytes = bytes(body)
    body_len = len(body_bytes)
    if body_len > MAX_MEDIA_FRAME_BYTES:
        raise ValueError(
            f"Wire frame body oversized: {body_len} bytes exceeds {MAX_MEDIA_FRAME_BYTES} byte cap"
        )
    if (
        ch_enum == WireChannel.MEDIA
        and body_len > 0
        and body_bytes[0] == int(MediaFrameKind.JPEG)
        and body_len > MAX_VIDEO_FRAME_BYTES
    ):
        raise MediaFrameError(
            f"JPEG media wire frame oversized: {body_len} bytes exceeds {MAX_VIDEO_FRAME_BYTES} byte cap"
        )
    return struct.pack(WIRE_PREFIX_FORMAT, int(ch_enum), body_len) + body_bytes


def decode_wire_frame(raw: bytes | bytearray | memoryview) -> Tuple[WireChannel, bytes]:
    """Decode one complete multiplexed wire frame ``[1B channel][4B BE len][body]``."""
    data = bytes(raw)
    if len(data) < WIRE_PREFIX_LEN:
        raise ValueError(
            f"Wire frame truncated: got {len(data)} bytes, need at least {WIRE_PREFIX_LEN}"
        )
    ch_byte, body_len = struct.unpack_from(WIRE_PREFIX_FORMAT, data, 0)
    try:
        ch_enum = WireChannel(ch_byte)
    except ValueError as exc:
        raise ValueError(f"Unknown wire channel: 0x{ch_byte:02x}") from exc

    if body_len > MAX_MEDIA_FRAME_BYTES:
        raise ValueError(
            f"Wire frame body oversized: {body_len} bytes exceeds {MAX_MEDIA_FRAME_BYTES} byte cap"
        )
    expected_total = WIRE_PREFIX_LEN + body_len
    if len(data) != expected_total:
        raise ValueError(
            f"Wire frame length mismatch: header declares {body_len} body bytes, got {len(data) - WIRE_PREFIX_LEN}"
        )
    body = data[WIRE_PREFIX_LEN:]
    if (
        ch_enum == WireChannel.MEDIA
        and body_len > 0
        and body[0] == int(MediaFrameKind.JPEG)
        and body_len > MAX_VIDEO_FRAME_BYTES
    ):
        raise MediaFrameError(
            f"JPEG media wire frame oversized: {body_len} bytes exceeds {MAX_VIDEO_FRAME_BYTES} byte cap"
        )
    return ch_enum, body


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
        {"reason": reason, "session_id": session_id},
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


def build_user_sid_sddl(user_sid: str) -> str:
    """Build a protected Windows Named Pipe DACL SDDL granting access only to SYSTEM and *user_sid*."""
    if not isinstance(user_sid, str) or not _WINDOWS_SID_RE.match(user_sid):
        raise ValueError(f"Invalid Windows user SID: {user_sid!r}")
    return f"D:P(A;;GA;;;SY)(A;;GA;;;{user_sid})"


def current_windows_user_sid() -> Optional[str]:
    """Query the current Windows process token for the user's SID string via stdlib ``ctypes``.

    Returns ``None`` on non-Windows platforms.
    """
    if sys.platform != "win32":
        return None

    from ctypes import wintypes

    TOKEN_QUERY = 0x0008
    TokenUser = 1

    class _SID_AND_ATTRIBUTES(ctypes.Structure):
        _fields_ = [
            ("Sid", ctypes.c_void_p),
            ("Attributes", wintypes.DWORD),
        ]

    class _TOKEN_USER(ctypes.Structure):
        _fields_ = [("User", _SID_AND_ATTRIBUTES)]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)

    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    kernel32.LocalFree.argtypes = [wintypes.HLOCAL]
    kernel32.LocalFree.restype = wintypes.HLOCAL

    advapi32.OpenProcessToken.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.HANDLE),
    ]
    advapi32.OpenProcessToken.restype = wintypes.BOOL
    advapi32.GetTokenInformation.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    advapi32.GetTokenInformation.restype = wintypes.BOOL
    advapi32.ConvertSidToStringSidW.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    advapi32.ConvertSidToStringSidW.restype = wintypes.BOOL

    token_handle = wintypes.HANDLE()
    if not advapi32.OpenProcessToken(
        kernel32.GetCurrentProcess(), TOKEN_QUERY, ctypes.byref(token_handle)
    ):
        logger.debug("OpenProcessToken failed with winerr=%d", ctypes.get_last_error())
        return None

    try:
        needed = wintypes.DWORD(0)
        advapi32.GetTokenInformation(
            token_handle, TokenUser, None, 0, ctypes.byref(needed)
        )
        if needed.value == 0:
            logger.debug(
                "GetTokenInformation size query failed with winerr=%d",
                ctypes.get_last_error(),
            )
            return None

        buf = ctypes.create_string_buffer(needed.value)
        if not advapi32.GetTokenInformation(
            token_handle, TokenUser, buf, needed.value, ctypes.byref(needed)
        ):
            logger.debug(
                "GetTokenInformation failed with winerr=%d", ctypes.get_last_error()
            )
            return None

        token_user = ctypes.cast(buf, ctypes.POINTER(_TOKEN_USER)).contents
        sid_str_ptr = ctypes.c_void_p()
        if not advapi32.ConvertSidToStringSidW(
            token_user.User.Sid, ctypes.byref(sid_str_ptr)
        ):
            logger.debug(
                "ConvertSidToStringSidW failed with winerr=%d", ctypes.get_last_error()
            )
            return None
        try:
            return ctypes.wstring_at(sid_str_ptr.value)
        finally:
            if sid_str_ptr.value:
                kernel32.LocalFree(sid_str_ptr.value)
    finally:
        kernel32.CloseHandle(token_handle)


def owner_dacl_sddl(user_sid: Optional[str] = None) -> str:
    """Return a protected Windows Named Pipe DACL SDDL string (never uses ``OW``).

    - If *user_sid* is explicitly supplied, validates and returns
      ``D:P(A;;GA;;;SY)(A;;GA;;;{user_sid})``.
    - On Windows when *user_sid* is omitted, queries ``current_windows_user_sid()``
      and raises ``ValueError`` if the token SID cannot be resolved.
    - On POSIX when *user_sid* is omitted, returns ``DEFAULT_SYSTEM_SDDL``
      (``D:P(A;;GA;;;SY)(A;;GA;;;PS)``, Principal Self).
    """
    if user_sid is not None:
        return build_user_sid_sddl(user_sid)
    if sys.platform == "win32":
        sid = current_windows_user_sid()
        if not sid:
            raise ValueError(
                "Failed to resolve current Windows user SID for Named Pipe DACL"
            )
        return build_user_sid_sddl(sid)
    return DEFAULT_SYSTEM_SDDL


def resolve_ipc_endpoint(
    platform: Optional[str] = None,
    home: Optional[Path | str] = None,
    xdg_runtime_dir: Optional[Path | str] = None,
    user: Optional[str] = None,
) -> Tuple[str, str]:
    """Resolve platform-specific local IPC endpoint matching Rust ``ipc.rs``.

    Returns ``("unix", path)`` on macOS/Linux or ``("named_pipe", pipe_name)``
    on Windows. On macOS, falls back to ``/tmp/praisonai-{uid}/c.sock`` if the
    ``Application Support`` socket path reaches or exceeds ``MAX_UNIX_SOCKET_PATH_BYTES``.
    """
    plat = (platform or sys.platform).lower()
    home_path = Path(home) if home is not None else Path.home()
    user_str = user if user is not None else (os.environ.get("USER") or os.environ.get("USERNAME"))

    if plat in ("darwin", "mac", "macos"):
        # Always emit POSIX separators: callers may resolve a darwin endpoint while
        # running the SDK/tests on Windows (Path would otherwise inject '\\').
        home_posix = PurePosixPath(str(home_path).replace("\\", "/"))
        candidate = str(
            home_posix / "Library" / "Application Support" / "PraisonAI" / "computer.sock"
        )
        if len(candidate.encode("utf-8")) >= MAX_UNIX_SOCKET_PATH_BYTES:
            uid = os.getuid() if hasattr(os, "getuid") else _sanitize_user(user_str)
            return ("unix", f"/tmp/praisonai-{uid}/c.sock")
        return ("unix", candidate)
    if plat in ("win32", "windows"):
        return ("named_pipe", rf"\\.\pipe\praisonai-computer-{_sanitize_user(user_str)}")
    xdg = str(xdg_runtime_dir) if xdg_runtime_dir is not None else os.environ.get("XDG_RUNTIME_DIR", "")
    if xdg.strip():
        xdg_posix = PurePosixPath(str(xdg).replace("\\", "/"))
        return ("unix", str(xdg_posix / "praisonai-computer.sock"))
    uid = os.getuid() if hasattr(os, "getuid") else _sanitize_user(user_str)
    return ("unix", f"/tmp/praisonai-{uid}/praisonai-computer.sock")


def _verify_private_dir(path: Path) -> None:
    """Create *path* with ``0o700`` if missing and verify it is private and safe.

    Skips chmod/ownership enforcement on shared system temp roots (``/tmp``, etc.).
    Uses ``os.lstat()`` so symlinks, non-directories, foreign owners, and
    group/world-accessible directories raise ``PermissionError``.
    """
    raw_str = str(path)
    if raw_str in _SHARED_TMP_DIRS:
        return

    try:
        st = os.lstat(path)
    except FileNotFoundError:
        try:
            path.mkdir(parents=True, exist_ok=True, mode=0o700)
            os.chmod(path, 0o700)
        except FileExistsError:
            logger.debug("Directory %s created concurrently; verifying via lstat", path)
        st = os.lstat(path)

    if stat.S_ISLNK(st.st_mode):
        raise PermissionError(f"Refusing symlink directory for IPC socket: {path}")
    if not stat.S_ISDIR(st.st_mode):
        raise PermissionError(f"IPC socket parent is not a directory: {path}")
    if str(path.resolve()) in _SHARED_TMP_DIRS:
        return
    if hasattr(os, "getuid"):
        expected_uid = os.getuid()
        if st.st_uid != expected_uid:
            raise PermissionError(
                f"IPC socket directory {path} owned by uid {st.st_uid}, expected {expected_uid}"
            )
        if (st.st_mode & 0o077) != 0:
            raise PermissionError(
                f"IPC socket directory {path} has unsafe permissions {oct(stat.S_IMODE(st.st_mode))}; expected 0o700"
            )


def _user_tmp_socket_dir() -> Path:
    uid = os.getuid() if hasattr(os, "getuid") else _sanitize_user(
        os.environ.get("USER") or os.environ.get("USERNAME")
    )
    user_dir = Path(f"/tmp/praisonai-{uid}")
    _verify_private_dir(user_dir)
    return user_dir


def bind_secure_unix_socket(path: Optional[Path | str] = None) -> socket.socket:
    """Bind an ``AF_UNIX`` socket with ``0600`` mode and ``0700`` on newly created dirs.

    Never mutates process-global file creation mode mask, never chmods
    pre-existing caller-owned parent directories, and refuses to unlink a
    socket currently served by a live peer or a symlink path.
    """
    if path is None or not str(path).strip():
        sock_path = _user_tmp_socket_dir() / "praisonai-computer.sock"
    else:
        sock_path = Path(path)
        parent = sock_path.parent
        missing: List[Path] = []
        cur = parent
        while not cur.exists():
            try:
                lst = os.lstat(cur)
                if stat.S_ISLNK(lst.st_mode):
                    raise PermissionError(
                        f"Refusing symlink directory for IPC socket: {cur}"
                    )
            except FileNotFoundError:
                pass
            missing.append(cur)
            next_parent = cur.parent
            if next_parent == cur:
                break
            cur = next_parent
        if parent.exists() and str(parent) not in _SHARED_TMP_DIRS:
            pst = os.lstat(parent)
            if stat.S_ISLNK(pst.st_mode):
                raise PermissionError(
                    f"Refusing symlink directory for IPC socket: {parent}"
                )
            if not stat.S_ISDIR(pst.st_mode):
                raise PermissionError(
                    f"IPC socket parent is not a directory: {parent}"
                )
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

    try:
        st = os.lstat(sock_path)
    except FileNotFoundError:
        st = None

    if st is not None:
        if stat.S_ISLNK(st.st_mode):
            raise PermissionError(f"Refusing symlink IPC socket path: {sock_path}")
        if not stat.S_ISSOCK(st.st_mode):
            raise OSError(f"Refusing to overwrite non-socket path: {sock_path}")
        probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        probe.setblocking(False)
        try:
            probe.connect(str(sock_path))
        except BlockingIOError as exc:
            raise OSError(f"Socket already in use by live process: {sock_path}") from exc
        except (ConnectionRefusedError, FileNotFoundError):
            logger.debug("Removing stale unix socket at %s", sock_path)
        except OSError as exc:
            if exc.errno in (errno.EINPROGRESS, errno.EAGAIN, errno.EWOULDBLOCK):
                raise OSError(
                    f"Socket already in use by live process: {sock_path}"
                ) from exc
            logger.debug("Probe connect on %s returned %s; treating as stale", sock_path, exc)
        else:
            raise OSError(f"Socket already in use by live process: {sock_path}")
        finally:
            probe.close()
        sock_path.unlink()

    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        srv.bind(str(sock_path))
        os.chmod(sock_path, 0o600)
    except Exception:
        srv.close()
        raise
    return srv


class _OVERLAPPED(ctypes.Structure):
    """Win32 ``OVERLAPPED`` structure for asynchronous I/O (cross-platform layout)."""

    _fields_ = [
        ("Internal", ctypes.c_size_t),
        ("InternalHigh", ctypes.c_size_t),
        ("Offset", ctypes.c_uint32),
        ("OffsetHigh", ctypes.c_uint32),
        ("hEvent", ctypes.c_void_p),
    ]


class _OverlappedNamedPipe:
    """Pure-stdlib ``ctypes`` ``FILE_FLAG_OVERLAPPED`` Windows Named Pipe client.

    Uses distinct manual-reset Win32 event handles for reads and writes so
    concurrent ``send_stop()`` writes never deadlock while the demux reader
    thread is blocked in ``ReadFile``.
    """

    def __init__(
        self,
        pipe_name: str,
        timeout_s: float = 10.0,
        *,
        _kernel32: Any = None,
        max_retries: int = 5,
        base_backoff_s: float = 0.05,
    ) -> None:
        self.pipe_name = pipe_name
        self._timeout_s: Optional[float] = float(timeout_s) if timeout_s is not None else None
        self.max_retries = max(0, int(max_retries))
        self.base_backoff_s = float(base_backoff_s)
        self._injected_k32 = _kernel32 is not None
        if _kernel32 is not None:
            self._k32 = _kernel32
        else:
            if sys.platform != "win32":
                raise RuntimeError(
                    "Windows Named Pipe transport is only available on Windows."
                )
            self._k32 = self._load_kernel32()

        self._handle: Any = None
        self._read_event: Any = None
        self._write_event: Any = None
        self._read_lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._closed = False

    @staticmethod
    def _load_kernel32() -> Any:
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateFileW.argtypes = [
            wintypes.LPCWSTR,
            wintypes.DWORD,
            wintypes.DWORD,
            ctypes.c_void_p,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.HANDLE,
        ]
        k32.CreateFileW.restype = wintypes.HANDLE
        k32.WaitNamedPipeW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD]
        k32.WaitNamedPipeW.restype = wintypes.BOOL
        k32.CreateEventW.argtypes = [
            ctypes.c_void_p,
            wintypes.BOOL,
            wintypes.BOOL,
            wintypes.LPCWSTR,
        ]
        k32.CreateEventW.restype = wintypes.HANDLE
        k32.ResetEvent.argtypes = [wintypes.HANDLE]
        k32.ResetEvent.restype = wintypes.BOOL
        k32.ReadFile.argtypes = [
            wintypes.HANDLE,
            ctypes.c_void_p,
            wintypes.DWORD,
            ctypes.POINTER(wintypes.DWORD),
            ctypes.POINTER(_OVERLAPPED),
        ]
        k32.ReadFile.restype = wintypes.BOOL
        k32.WriteFile.argtypes = [
            wintypes.HANDLE,
            ctypes.c_void_p,
            wintypes.DWORD,
            ctypes.POINTER(wintypes.DWORD),
            ctypes.POINTER(_OVERLAPPED),
        ]
        k32.WriteFile.restype = wintypes.BOOL
        k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        k32.WaitForSingleObject.restype = wintypes.DWORD
        k32.GetOverlappedResult.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(_OVERLAPPED),
            ctypes.POINTER(wintypes.DWORD),
            wintypes.BOOL,
        ]
        k32.GetOverlappedResult.restype = wintypes.BOOL
        k32.CancelIoEx.argtypes = [wintypes.HANDLE, ctypes.POINTER(_OVERLAPPED)]
        k32.CancelIoEx.restype = wintypes.BOOL
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        k32.CloseHandle.restype = wintypes.BOOL
        return k32

    def _last_error(self) -> int:
        if self._injected_k32:
            return int(self._k32.GetLastError())
        return int(ctypes.get_last_error())

    def _timeout_ms(self) -> int:
        if self._timeout_s is None:
            return _INFINITE
        return max(1, int(self._timeout_s * 1000))

    def settimeout(self, timeout_s: Optional[float]) -> None:
        self._timeout_s = float(timeout_s) if timeout_s is not None else None

    def connect(self) -> None:
        """Open the Named Pipe with ``FILE_FLAG_OVERLAPPED`` and ``ERROR_PIPE_BUSY`` backoff."""
        if self._handle is not None and not self._closed:
            return

        handle = None
        for attempt in range(self.max_retries + 1):
            candidate = self._k32.CreateFileW(
                self.pipe_name,
                _GENERIC_READ | _GENERIC_WRITE,
                0,
                None,
                _OPEN_EXISTING,
                _FILE_FLAG_OVERLAPPED,
                None,
            )
            if candidate is not None and candidate not in _INVALID_HANDLE_VALUES:
                handle = candidate
                break

            err = self._last_error()
            if err == _ERROR_PIPE_BUSY and attempt < self.max_retries:
                backoff_s = min(
                    self._timeout_s if self._timeout_s is not None else 10.0,
                    self.base_backoff_s * (2 ** attempt),
                )
                wait_ms = max(1, int(backoff_s * 1000))
                self._k32.WaitNamedPipeW(self.pipe_name, wait_ms)
                continue
            raise OSError(
                err,
                f"CreateFileW failed for Named Pipe {self.pipe_name!r} (winerr={err})",
            )

        read_ev = self._k32.CreateEventW(None, True, False, None)
        write_ev = self._k32.CreateEventW(None, True, False, None)
        if not read_ev or not write_ev:
            if read_ev:
                self._k32.CloseHandle(read_ev)
            if write_ev:
                self._k32.CloseHandle(write_ev)
            self._k32.CloseHandle(handle)
            raise OSError("CreateEventW failed initializing overlapped Named Pipe events")

        self._handle = handle
        self._read_event = read_ev
        self._write_event = write_ev
        self._closed = False

    def recv(self, bufsize: int) -> bytes:
        """Read up to *bufsize* bytes using the dedicated read ``OVERLAPPED`` event."""
        with self._read_lock:
            if self._closed or self._handle is None:
                return b""

            self._k32.ResetEvent(self._read_event)
            ov = _OVERLAPPED()
            ov.hEvent = self._read_event
            buf = ctypes.create_string_buffer(bufsize)
            nread = ctypes.c_uint32(0)

            ok = self._k32.ReadFile(
                self._handle,
                buf,
                bufsize,
                ctypes.byref(nread),
                ctypes.byref(ov),
            )
            if ok:
                return buf.raw[: nread.value]

            err = self._last_error()
            if err == _ERROR_IO_PENDING:
                wait_res = self._k32.WaitForSingleObject(
                    self._read_event, self._timeout_ms()
                )
                if wait_res == _WAIT_TIMEOUT:
                    self._k32.CancelIoEx(self._handle, ctypes.byref(ov))
                    # Must wait for kernel I/O cancellation/completion before releasing
                    # stack-owned OVERLAPPED and buf so Windows never writes into freed memory.
                    got_cancel = self._k32.GetOverlappedResult(
                        self._handle, ctypes.byref(ov), ctypes.byref(nread), True
                    )
                    if got_cancel and nread.value > 0:
                        return buf.raw[: nread.value]
                    raise TimeoutError(
                        f"Named pipe read timed out after {self._timeout_s}s"
                    )
                if wait_res != _WAIT_OBJECT_0:
                    raise OSError(
                        f"WaitForSingleObject failed during Named Pipe read: {wait_res}"
                    )
                got = self._k32.GetOverlappedResult(
                    self._handle, ctypes.byref(ov), ctypes.byref(nread), False
                )
                if not got:
                    err2 = self._last_error()
                    if err2 == _ERROR_BROKEN_PIPE or self._closed:
                        return b""
                    if err2 == _ERROR_MORE_DATA:
                        return buf.raw[: nread.value]
                    raise OSError(
                        err2,
                        f"GetOverlappedResult failed on Named Pipe read (winerr={err2})",
                    )
                return buf.raw[: nread.value]

            if err == _ERROR_BROKEN_PIPE:
                return b""
            if err == _ERROR_MORE_DATA:
                return buf.raw[: nread.value]
            raise OSError(err, f"ReadFile failed on Named Pipe (winerr={err})")

    def sendall(self, data: bytes) -> None:
        """Write all bytes using the dedicated write ``OVERLAPPED`` event."""
        with self._write_lock:
            if self._closed or self._handle is None:
                raise ConnectionError("Named pipe is closed")

            view = memoryview(data)
            while len(view) > 0:
                chunk = bytes(view)
                self._k32.ResetEvent(self._write_event)
                ov = _OVERLAPPED()
                ov.hEvent = self._write_event
                buf = ctypes.create_string_buffer(chunk, len(chunk))
                nwritten = ctypes.c_uint32(0)

                ok = self._k32.WriteFile(
                    self._handle,
                    buf,
                    len(chunk),
                    ctypes.byref(nwritten),
                    ctypes.byref(ov),
                )
                if not ok:
                    err = self._last_error()
                    if err == _ERROR_IO_PENDING:
                        wait_res = self._k32.WaitForSingleObject(
                            self._write_event, self._timeout_ms()
                        )
                        if wait_res == _WAIT_TIMEOUT:
                            self._k32.CancelIoEx(self._handle, ctypes.byref(ov))
                            # Wait for kernel cancellation/completion before releasing
                            # OVERLAPPED and buf to prevent use-after-free.
                            got_cancel = self._k32.GetOverlappedResult(
                                self._handle,
                                ctypes.byref(ov),
                                ctypes.byref(nwritten),
                                True,
                            )
                            if got_cancel and nwritten.value > 0:
                                pass
                            else:
                                raise TimeoutError(
                                    f"Named pipe write timed out after {self._timeout_s}s"
                                )
                        elif wait_res != _WAIT_OBJECT_0:
                            raise OSError(
                                f"WaitForSingleObject failed during Named Pipe write: {wait_res}"
                            )
                        else:
                            got = self._k32.GetOverlappedResult(
                                self._handle,
                                ctypes.byref(ov),
                                ctypes.byref(nwritten),
                                False,
                            )
                            if not got:
                                err2 = self._last_error()
                                raise ConnectionError(
                                    f"GetOverlappedResult failed on Named Pipe write (winerr={err2})"
                                )
                    else:
                        raise ConnectionError(
                            f"WriteFile failed on Named Pipe (winerr={err})"
                        )

                if nwritten.value == 0:
                    raise ConnectionError("Named pipe write transferred 0 bytes")
                view = view[nwritten.value :]

    def close(self) -> None:
        """Cancel pending overlapped I/O and close pipe and event handles."""
        if self._closed:
            return
        self._closed = True
        handle = self._handle
        self._handle = None
        if handle is not None:
            try:
                self._k32.CancelIoEx(handle, None)
            except Exception as exc:
                logger.debug("CancelIoEx error during pipe close: %s", exc)
            try:
                self._k32.CloseHandle(handle)
            except Exception as exc:
                logger.debug("CloseHandle error during pipe close: %s", exc)
        for ev_attr in ("_read_event", "_write_event"):
            ev = getattr(self, ev_attr)
            setattr(self, ev_attr, None)
            if ev is not None:
                try:
                    self._k32.CloseHandle(ev)
                except Exception as exc:
                    logger.debug("CloseHandle error for %s: %s", ev_attr, exc)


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
        framed: bool = True,
        media_queue_size: int = 4,
        audio_queue_size: int = 256,
        on_notification: Optional[Callable[[str, Dict[str, Any]], Any]] = None,
        on_audio_frame: Optional[Callable[[MediaFrame], Any]] = None,
        _kernel32: Any = None,
        _transport_factory: Optional[Callable[[], Any]] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        env_endpoint, env_token = get_bridge_env_pair()
        self._explicit_endpoint: bool = endpoint is not None
        self._explicit_token: bool = token is not None
        self._env_snapshot: Tuple[str, str] = (env_endpoint, env_token)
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

        self.token = token if token is not None else env_token
        self.session_id = session_id
        self.timeout_s = float(timeout_s)
        self.framed = bool(framed)
        self._media_queue_size = max(1, int(media_queue_size))
        self._audio_queue_size = max(1, int(audio_queue_size))
        self._on_notification = on_notification
        self._on_audio_frame = on_audio_frame
        self._kernel32 = _kernel32
        self._transport_factory = _transport_factory

        self._sock: Any = None
        self._connected = False
        self._ever_connected = False
        self._closing = False
        self._read_buf = bytearray()
        self._conn_lock = threading.RLock()
        self._connect_lock = self._conn_lock
        self._rpc_lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._id_lock = threading.Lock()
        self._next_id: int = 0

        # Multiplexed demux state (used when framed=True)
        self._pending_lock = threading.Lock()
        self._pending_rpcs: Dict[Any, Tuple[threading.Event, Dict[str, Any]]] = {}
        self._demux_error: Optional[BaseException] = None
        self._demux_thread: Optional[threading.Thread] = None

        self._notif_lock = threading.Lock()
        self._notif_handlers: Dict[str, List[Callable[[Dict[str, Any]], Any]]] = {}
        self._notif_queue: "queue.Queue[Optional[Tuple[str, Dict[str, Any]]]]" = queue.Queue()
        self._notif_thread: Optional[threading.Thread] = None

        self._media_cond = threading.Condition()
        self._media_queue: Deque[MediaFrame] = deque()
        self.dropped_media_frames: int = 0
        self.oversized_media_dropped: int = 0

        self._audio_cond = threading.Condition()
        self._audio_queue: Deque[MediaFrame] = deque(maxlen=self._audio_queue_size)
        self.dropped_audio_frames: int = 0
        self._audio_cb_lock = threading.Lock()
        self._audio_callbacks: List[Callable[[MediaFrame], Any]] = []

    def register_notification_handler(
        self, method: str, callback: Callable[[Dict[str, Any]], Any]
    ) -> None:
        """Register a callback invoked with ``params`` on unsolicited server notifications."""
        with self._notif_lock:
            self._notif_handlers.setdefault(method, []).append(callback)

    def unregister_notification_handler(
        self, method: str, callback: Callable[[Dict[str, Any]], Any]
    ) -> None:
        """Remove a previously registered notification callback."""
        with self._notif_lock:
            handlers = self._notif_handlers.get(method)
            if handlers and callback in handlers:
                handlers.remove(callback)

    def register_audio_callback(
        self, cb: Callable[[MediaFrame], Any]
    ) -> None:
        """Register a callback invoked on each incoming ``PCM16K_IN`` audio frame."""
        with self._audio_cb_lock:
            if cb not in self._audio_callbacks:
                self._audio_callbacks.append(cb)

    def unregister_audio_callback(
        self, cb: Callable[[MediaFrame], Any]
    ) -> None:
        """Remove a previously registered audio frame callback."""
        with self._audio_cb_lock:
            if cb in self._audio_callbacks:
                self._audio_callbacks.remove(cb)

    def connect(self) -> None:
        """Open connection to the local desktop IPC endpoint."""
        with self._conn_lock:
            if self._connected and self._sock is not None:
                return
            self._connect_locked()

    def _refresh_endpoint_from_env(self) -> None:
        """Re-read ``get_bridge_env_pair()`` when the bridge environment was rebound."""
        env_endpoint, env_token = get_bridge_env_pair()
        env_rebound = (env_endpoint, env_token) != self._env_snapshot
        if env_endpoint and (not self._explicit_endpoint or env_rebound):
            self.transport = (
                "named_pipe" if env_endpoint.startswith(_NAMED_PIPE_PREFIX) else "unix"
            )
            self.endpoint = env_endpoint
        if env_rebound or not self._explicit_token:
            if env_token or not self._explicit_token:
                self.token = env_token
        self._env_snapshot = (env_endpoint, env_token)

    def _connect_locked(self) -> Any:
        if self._connected and self._sock is not None:
            return self._sock
        if self._ever_connected:
            self._refresh_endpoint_from_env()
            if hasattr(self.fence, "reset"):
                self.fence.reset(0)
        if self._transport_factory is not None:
            sock = self._transport_factory()
        elif self.transport == "named_pipe":
            pipe = _OverlappedNamedPipe(
                self.endpoint,
                timeout_s=self.timeout_s,
                _kernel32=self._kernel32,
            )
            pipe.connect()
            sock = pipe
        else:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.settimeout(self.timeout_s)
            try:
                sock.connect(self.endpoint)
            except Exception:
                sock.close()
                raise

        self._read_buf.clear()
        self._closing = False
        self._demux_error = None
        with self._pending_lock:
            self._pending_rpcs.clear()
        with self._media_cond:
            self._media_queue.clear()
        with self._audio_cond:
            self._audio_queue.clear()
        self._notif_queue = queue.Queue()
        self._sock = sock

        if not self.framed:
            self._connected = True
            self._ever_connected = True
            return sock

        if isinstance(sock, socket.socket):
            sock.settimeout(min(0.25, max(0.05, self.timeout_s)))

        auth_event: Optional[threading.Event] = None
        auth_box: Optional[Dict[str, Any]] = None
        if self.token:
            auth_event = threading.Event()
            auth_box = {}
            with self._pending_lock:
                self._pending_rpcs[0] = (auth_event, auth_box)

        self._notif_thread = threading.Thread(
            target=self._notif_loop, name="praisonai-bridge-notif", daemon=True
        )
        self._notif_thread.start()

        self._demux_thread = threading.Thread(
            target=self._demux_loop,
            args=(sock,),
            name="praisonai-bridge-demux",
            daemon=True,
        )
        self._demux_thread.start()

        if self.token:
            assert auth_event is not None and auth_box is not None
            auth_req = encode_jsonrpc_request(
                "auth",
                {"token": self.token, "session_id": self.session_id},
                req_id=0,
            )
            wire = encode_wire_frame(WireChannel.RPC, auth_req)
            try:
                with self._write_lock:
                    sock.sendall(wire)
            except Exception:
                self.close()
                raise

            if not auth_event.wait(timeout=self.timeout_s):
                self.close()
                raise TimeoutError(
                    f"DesktopBridge auth handshake timed out after {self.timeout_s}s"
                )
            if "error_exc" in auth_box:
                exc = auth_box["error_exc"]
                self.close()
                raise exc
            resp = auth_box.get("response") or {}
            if resp.get("error"):
                err = resp["error"]
                self.close()
                raise PermissionError(
                    f"DesktopBridge auth rejected ({err.get('code')}): {err.get('message')}"
                )
            result = resp.get("result")
            if not (isinstance(result, dict) and result.get("ok") is True):
                self.close()
                raise PermissionError(
                    f"DesktopBridge auth rejected: unexpected result {result!r}"
                )

        self._connected = True
        self._ever_connected = True
        return sock

    def _ensure_connected(self) -> Any:
        if not self.framed:
            with self._conn_lock:
                if self._sock is not None:
                    return self._sock
                return self._connect_locked()
        if self._connected and self._sock is not None:
            return self._sock
        with self._conn_lock:
            if self._connected and self._sock is not None:
                return self._sock
            return self._connect_locked()

    def _invalidate_connection(
        self, expected_sock: Optional[Any] = None
    ) -> None:
        with self._conn_lock:
            sock = self._sock
            if expected_sock is not None and sock is not expected_sock:
                return
            self._connected = False
            self._read_buf.clear()
            if sock is not None:
                self._sock = None
                try:
                    sock.close()
                except OSError as exc:
                    logger.debug("Ignoring socket close error: %s", exc)

    def _notif_loop(self) -> None:
        while True:
            item = self._notif_queue.get()
            if item is None:
                return
            method, params = item
            if self._on_notification is not None:
                try:
                    self._on_notification(method, params)
                except Exception:
                    logger.exception(
                        "Error in DesktopBridge on_notification callback for %s", method
                    )
            with self._notif_lock:
                callbacks = list(self._notif_handlers.get(method, ()))
            for cb in callbacks:
                try:
                    cb(params)
                except Exception:
                    logger.exception(
                        "Error in DesktopBridge notification handler for %s", method
                    )

    def _read_exact_demux(self, sock: Any, n: int) -> Optional[bytes]:
        buf = bytearray()
        while len(buf) < n:
            if self._closing:
                return None
            try:
                chunk = sock.recv(n - len(buf))
            except TimeoutError:
                continue
            except OSError:
                if self._closing:
                    return None
                raise
            if not chunk:
                return None
            buf.extend(chunk)
        return bytes(buf)

    def _demux_loop(self, sock: Any) -> None:
        demux_exc: Optional[BaseException] = None
        try:
            while not self._closing:
                hdr = self._read_exact_demux(sock, WIRE_PREFIX_LEN)
                if hdr is None:
                    break
                ch_byte, body_len = struct.unpack(WIRE_PREFIX_FORMAT, hdr)
                try:
                    channel = WireChannel(ch_byte)
                except ValueError as exc:
                    demux_exc = ValueError(f"Unknown wire channel: 0x{ch_byte:02x}")
                    logger.warning("Closing bridge demux loop: %s", exc)
                    break
                if body_len > MAX_MEDIA_FRAME_BYTES:
                    demux_exc = ValueError(
                        f"Incoming wire frame length {body_len} exceeds cap {MAX_MEDIA_FRAME_BYTES}"
                    )
                    logger.warning("Closing bridge demux loop: %s", demux_exc)
                    break
                body = self._read_exact_demux(sock, body_len) if body_len > 0 else b""
                if body is None:
                    break

                if channel == WireChannel.RPC:
                    try:
                        msg = decode_jsonrpc_line(body)
                    except Exception as exc:
                        logger.warning("Ignoring malformed JSON-RPC frame: %s", exc)
                        continue
                    req_id = msg.get("id")
                    has_method = "method" in msg
                    if req_id is not None and not has_method:
                        with self._pending_lock:
                            waiter = self._pending_rpcs.pop(req_id, None)
                        if waiter is not None:
                            ev, box = waiter
                            box["response"] = msg
                            ev.set()
                    elif has_method:
                        method = str(msg["method"])
                        raw_params = msg.get("params")
                        params = raw_params if isinstance(raw_params, dict) else {"value": raw_params}
                        self._notif_queue.put((method, params))
                elif channel == WireChannel.MEDIA:
                    if (
                        body_len > 0
                        and body[0] == int(MediaFrameKind.JPEG)
                        and body_len > MAX_VIDEO_FRAME_BYTES
                    ):
                        self.oversized_media_dropped += 1
                        logger.warning(
                            "Dropping oversized JPEG frame (%d bytes > %d byte cap)",
                            body_len,
                            MAX_VIDEO_FRAME_BYTES,
                        )
                        continue
                    try:
                        frame = MediaFrame.decode(body)
                    except MediaFrameError as exc:
                        logger.warning("Dropping invalid MediaFrame: %s", exc)
                        continue
                    if frame.kind == MediaFrameKind.PCM16K_IN:
                        with self._audio_cond:
                            if len(self._audio_queue) >= self._audio_queue_size:
                                self._audio_queue.popleft()
                                self.dropped_audio_frames += 1
                            self._audio_queue.append(frame)
                            self._audio_cond.notify_all()
                        with self._audio_cb_lock:
                            audio_cbs = list(self._audio_callbacks)
                        if self._on_audio_frame is not None:
                            audio_cbs.insert(0, self._on_audio_frame)
                        for cb in audio_cbs:
                            try:
                                cb(frame)
                            except Exception:
                                logger.exception("Error in DesktopBridge audio frame callback")
                    else:
                        with self._media_cond:
                            if len(self._media_queue) >= self._media_queue_size:
                                if frame.kind == MediaFrameKind.JPEG:
                                    # Latest-wins: drop oldest JPEG frame first, else oldest entry
                                    dropped = False
                                    for idx, existing in enumerate(self._media_queue):
                                        if existing.kind == MediaFrameKind.JPEG:
                                            del self._media_queue[idx]
                                            dropped = True
                                            break
                                    if not dropped:
                                        self._media_queue.popleft()
                                else:
                                    self._media_queue.popleft()
                                self.dropped_media_frames += 1
                            self._media_queue.append(frame)
                            self._media_cond.notify_all()
        except BaseException as exc:
            if not self._closing:
                demux_exc = exc
        finally:
            final_err = (
                demux_exc
                if demux_exc is not None
                else ConnectionError("Desktop bridge closed connection")
            )
            self._invalidate_connection(expected_sock=sock)
            with self._pending_lock:
                self._demux_error = final_err
                pending = list(self._pending_rpcs.values())
                self._pending_rpcs.clear()
            for ev, box in pending:
                box["error_exc"] = final_err
                ev.set()
            with self._media_cond:
                self._media_cond.notify_all()
            with self._audio_cond:
                self._audio_cond.notify_all()
            self._notif_queue.put(None)

    def _readline(self, sock: Any) -> bytes:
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
        self,
        method: str,
        params: Optional[Dict[str, Any]] = None,
        *,
        timeout_s: Optional[float] = None,
    ) -> Any:
        """Send an authenticated JSON-RPC 2.0 request and await its response."""
        wait_timeout = self.timeout_s if timeout_s is None else float(timeout_s)
        if self.framed:
            sock = self._ensure_connected()
            with self._id_lock:
                self._next_id += 1
                req_id = self._next_id
            payload = dict(params or {})
            if self.token:
                payload.setdefault("token", self.token)
            if self.session_id:
                payload.setdefault("session_id", self.session_id)

            ev = threading.Event()
            box: Dict[str, Any] = {}
            with self._pending_lock:
                if self._demux_error is not None:
                    raise self._demux_error
                self._pending_rpcs[req_id] = (ev, box)

            wire = encode_wire_frame(
                WireChannel.RPC,
                encode_jsonrpc_request(method, payload, req_id=req_id),
            )
            try:
                with self._write_lock:
                    sock.sendall(wire)
            except Exception:
                with self._pending_lock:
                    self._pending_rpcs.pop(req_id, None)
                raise

            if not ev.wait(timeout=wait_timeout):
                with self._pending_lock:
                    self._pending_rpcs.pop(req_id, None)
                raise TimeoutError(
                    f"DesktopBridge RPC {method!r} timed out after {wait_timeout}s"
                )
            if "error_exc" in box:
                raise box["error_exc"]
            resp = box["response"]
            if resp.get("error"):
                err = resp["error"]
                raise DesktopBridgeRPCError(err.get("code"), str(err.get("message", "")))
            return resp.get("result")

        # Legacy NDJSON (framed=False)
        with self._rpc_lock:
            sock = self._ensure_connected()
            with self._id_lock:
                self._next_id += 1
                req_id = self._next_id
            payload = dict(params or {})
            if self.token:
                payload.setdefault("token", self.token)
            if self.session_id:
                payload.setdefault("session_id", self.session_id)
            wire = encode_jsonrpc_request(method, payload, req_id=req_id)
            restore_timeout = timeout_s is not None and hasattr(sock, "settimeout")
            if restore_timeout:
                sock.settimeout(wait_timeout)
            try:
                with self._write_lock:
                    sock.sendall(wire)
                resp = decode_jsonrpc_line(self._readline(sock))
            except Exception:
                self._invalidate_connection(expected_sock=sock)
                raise
            finally:
                if restore_timeout and self._sock is sock:
                    try:
                        sock.settimeout(self.timeout_s)
                    except OSError as exc:
                        logger.debug(
                            "Ignoring socket settimeout restore error: %s", exc
                        )
            if resp.get("id") != req_id:
                self._invalidate_connection(expected_sock=sock)
                raise RuntimeError(
                    f"DesktopBridge RPC response id mismatch: expected {req_id!r}, got {resp.get('id')!r}"
                )
            if resp.get("error"):
                err = resp["error"]
                raise DesktopBridgeRPCError(err.get("code"), str(err.get("message", "")))
            return resp.get("result")

    def send_stop(self, reason: str = "user") -> None:
        """Send an asynchronous ``stop`` notification without acquiring ``_rpc_lock``."""
        sock = self._ensure_connected()
        body = encode_jsonrpc_stop(self.session_id or "default", reason=reason)
        wire = encode_wire_frame(WireChannel.RPC, body) if self.framed else body
        with self._write_lock:
            sock.sendall(wire)

    def send_media_frame(self, frame: MediaFrame) -> None:
        """Send a binary ``MediaFrame`` over the bridge."""
        sock = self._ensure_connected()
        encoded = frame.encode()
        if self.framed:
            if frame.kind == MediaFrameKind.JPEG and len(encoded) > MAX_VIDEO_FRAME_BYTES:
                raise MediaFrameError(
                    f"JPEG MediaFrame oversized: {len(encoded)} bytes exceeds {MAX_VIDEO_FRAME_BYTES} byte cap"
                )
            wire = encode_wire_frame(WireChannel.MEDIA, encoded)
        else:
            wire = struct.pack(">I", len(encoded)) + encoded
        with self._write_lock:
            sock.sendall(wire)

    def recv_media_frame(self, timeout_s: Optional[float] = None) -> MediaFrame:
        """Receive a binary ``MediaFrame`` from the bridge."""
        if self.framed:
            self._ensure_connected()
            wait_s = self.timeout_s if timeout_s is None else float(timeout_s)
            deadline = time.monotonic() + wait_s
            with self._media_cond:
                while not self._media_queue:
                    if self._demux_error is not None:
                        raise self._demux_error
                    if self._closing:
                        raise ConnectionError("Desktop bridge closed connection")
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(
                            f"Timed out waiting for MediaFrame after {wait_s}s"
                        )
                    self._media_cond.wait(timeout=remaining)
                return self._media_queue.popleft()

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

    def recv_audio_frame(self, timeout_s: float = 0.1) -> Optional[MediaFrame]:
        """Receive the next queued ``PCM16K_IN`` audio frame, or ``None`` on timeout."""
        if not self.framed:
            return None
        if not self._connected and not self._closing:
            try:
                self._ensure_connected()
            except Exception as exc:
                logger.debug("recv_audio_frame reconnect skipped: %s", exc)
                return None
        wait_s = max(0.0, float(timeout_s))
        deadline = time.monotonic() + wait_s
        with self._audio_cond:
            while not self._audio_queue:
                if self._closing or self._demux_error is not None:
                    return None
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._audio_cond.wait(timeout=remaining)
            return self._audio_queue.popleft()

    def start_audio(self, aec_enabled: bool = True) -> Dict[str, Any]:
        """Start desktop microphone capture & TTS playback audio pipeline."""
        res = self.call_rpc("start_audio", {"aec_enabled": bool(aec_enabled)})
        if isinstance(res, dict):
            return dict(res)
        return {"ok": True if res is None else bool(res)}

    def stop_audio(self) -> Dict[str, Any]:
        """Stop desktop microphone capture & TTS playback audio pipeline."""
        res = self.call_rpc("stop_audio", {})
        if isinstance(res, dict):
            return dict(res)
        return {"ok": True if res is None else bool(res)}

    def barge_in_audio(self) -> Dict[str, Any]:
        """Immediately flush queued TTS playback audio on user barge-in."""
        res = self.call_rpc("barge_in_audio", {})
        if isinstance(res, dict):
            return dict(res)
        return {"ok": True if res is None else bool(res)}

    def audio_devices(self) -> List[Dict[str, Any]]:
        """List available desktop audio input/output devices."""
        res = self.call_rpc("audio_devices", {})
        if isinstance(res, list):
            return [dict(item) for item in res if isinstance(item, dict)]
        return []

    def audio_status(self) -> Dict[str, Any]:
        """Query current desktop audio capture/playback engine status."""
        res = self.call_rpc("audio_status", {})
        return dict(res) if isinstance(res, dict) else {}

    def voice_status(
        self,
        active: Optional[bool] = None,
        voice_state: Optional[str] = None,
        caption: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Update desktop HUD voice status indicator and optional caption."""
        params: Dict[str, Any] = {}
        if active is not None:
            params["active"] = bool(active)
        if voice_state is not None:
            params["voice_state"] = str(voice_state)
        if caption is not None:
            params["caption"] = str(caption)
        res = self.call_rpc("voice_status", params)
        if isinstance(res, dict):
            return dict(res)
        return {"ok": True if res is None else bool(res)}

    def send_tts_pcm24k(
        self,
        pcm_bytes: bytes,
        generation: int = 0,
        *,
        pace: bool = True,
        cancel_event: Optional[threading.Event] = None,
    ) -> int:
        """Stream 24 kHz 16-bit LE mono PCM audio as 20 ms (960-byte) ``PCM24K_OUT`` frames.

        When ``pace=True`` and the payload exceeds the initial 1.5 s pre-buffer
        (75 chunks), frames after the pre-buffer are paced at 18 ms intervals so
        long spoken replies do not overflow the native playback queue. Passing
        ``cancel_event`` allows barge-in to interrupt streaming immediately.

        Returns the number of frames transmitted.
        """
        data = bytes(pcm_bytes or b"")
        if not data:
            return 0
        chunk_bytes = 960  # 20 ms @ 24 kHz, 16-bit mono (480 samples * 2 bytes)
        prebuffer_chunks = 75  # 1.5 s initial pre-buffer sent immediately
        pace_interval_s = 0.018
        seq_tag = int(generation) & 0xFFFFFFFF
        chunks = [
            data[offset : offset + chunk_bytes]
            for offset in range(0, len(data), chunk_bytes)
        ]
        should_pace = bool(pace) and len(chunks) > prebuffer_chunks
        sent = 0
        for idx, chunk in enumerate(chunks):
            if cancel_event is not None and cancel_event.is_set():
                break
            if should_pace and idx >= prebuffer_chunks:
                if cancel_event is not None:
                    if cancel_event.wait(pace_interval_s):
                        break
                else:
                    time.sleep(pace_interval_s)
            frame = MediaFrame(
                kind=MediaFrameKind.PCM24K_OUT,
                timestamp=time.time(),
                seq=seq_tag,
                payload=chunk,
            )
            self.send_media_frame(frame)
            sent += 1
        return sent

    def get_permissions(self) -> Dict[str, Any]:
        """Query desktop OS permission status (screen, accessibility, microphone)."""
        res = self.call_rpc("get_permissions", {})
        return dict(res) if isinstance(res, dict) else {}

    def request_microphone_permission(self) -> Dict[str, Any]:
        """Prompt the user / OS to grant microphone permission via the desktop bridge."""
        res = self.call_rpc("request_microphone_permission", {})
        if isinstance(res, dict):
            return dict(res)
        return {"granted": bool(res)}

    def _recv_exact(self, sock: Any, n: int) -> bytes:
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
        raw_gen = res.get("generation_id")
        if isinstance(raw_gen, int) and raw_gen >= 1:
            if raw_gen < self.fence.current_generation and hasattr(self.fence, "reset"):
                self.fence.reset(raw_gen)
            else:
                while self.fence.current_generation < raw_gen:
                    self.fence.advance()
            gen_id = raw_gen
        else:
            gen_id = self.fence.current_generation
        frame = FrameEnvelope(
            image_bytes=img_bytes,
            mime_type=str(res.get("mime_type", "image/jpeg")),
            width=int(res["width"]),
            height=int(res["height"]),
            generation_id=gen_id,
            capture_ntp_ms=int(res.get("capture_ntp_ms", int(time.time() * 1000))),
            geometry=geom,
            display_id=str(res.get("display_id", geom.display_id)),
        )
        secure_rects_masked = bool(res.get("secure_rects_masked", False))
        secure_rects_truncated = bool(res.get("secure_rects_truncated", False))
        raw_secure_count = res.get("secure_rects_count", 0)
        try:
            secure_rects_count = max(0, int(raw_secure_count or 0))
        except (TypeError, ValueError):
            secure_rects_count = 0
        meta: Dict[str, Any] = {
            "secure_rects_masked": secure_rects_masked and not secure_rects_truncated,
            "secure_rects_count": secure_rects_count,
            "secure_rects_truncated": secure_rects_truncated,
        }
        raw_masked_rects = res.get("masked_secure_rects")
        if isinstance(raw_masked_rects, list):
            meta["masked_secure_rects"] = list(raw_masked_rects)
        frame.metadata = meta  # type: ignore[attr-defined]
        return frame

    def snapshot_a11y(
        self,
        pid: Optional[int] = None,
        redact_secrets: bool = True,
        display_id: Optional[str] = None,
    ) -> A11yTree:
        params: Dict[str, Any] = {"pid": pid, "redact_secrets": redact_secrets}
        if display_id is not None and str(display_id).strip():
            params["display_id"] = str(display_id).strip()
        res = self.call_rpc("snapshot_a11y", params) or {}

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
        resolved_app_name = (action.app_name or "").strip()
        if not resolved_app_name and (action.verb or "").strip().lower() == "launch":
            resolved_app_name = (action.text or "").strip()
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
            "display_id": action.display_id,
            "generation_id": action.generation_id,
            "duration_ms": action.duration_ms,
            "metadata": action.metadata,
        }
        if resolved_app_name:
            params["app_name"] = resolved_app_name
        try:
            res = self.call_rpc("execute_action", params) or {}
        except DesktopBridgeRPCError as exc:
            if exc.code in (-32602, -32004):
                reason_tag = "invalid_params" if exc.code == -32602 else "action_blocked"
                return ActionResult(
                    success=False,
                    delivered_via="desktop_bridge",
                    blocked_reason=f"rpc_{exc.code}:{reason_tag}",
                    message=exc.rpc_message or str(exc),
                    metadata={"rpc_error_code": exc.code},
                )
            raise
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
        with self._conn_lock:
            self._closing = True
            self._connected = False
            self._read_buf.clear()

            sock = self._sock
            self._sock = None
        if sock is not None:
            if hasattr(sock, "shutdown"):
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError as exc:
                    logger.debug("Ignoring socket shutdown error: %s", exc)
            try:
                sock.close()
            except OSError as exc:
                logger.debug("Ignoring socket close error: %s", exc)

        close_err = ConnectionError("Desktop bridge closed connection")
        with self._pending_lock:
            if self._demux_error is None:
                self._demux_error = close_err
            pending = list(self._pending_rpcs.values())
            self._pending_rpcs.clear()
        for ev, box in pending:
            box.setdefault("error_exc", close_err)
            ev.set()

        with self._media_cond:
            self._media_cond.notify_all()
        with self._audio_cond:
            self._audio_cond.notify_all()

        demux_t = self._demux_thread
        self._demux_thread = None
        if demux_t is not None and demux_t.is_alive() and demux_t is not threading.current_thread():
            demux_t.join(timeout=2.0)

        self._notif_queue.put(None)
        notif_t = self._notif_thread
        self._notif_thread = None
        if notif_t is not None and notif_t.is_alive() and notif_t is not threading.current_thread():
            notif_t.join(timeout=2.0)

        with self._media_cond:
            self._media_queue.clear()
        with self._audio_cond:
            self._audio_queue.clear()

        super().close()


__all__ = [
    "MEDIA_FRAME_HEADER_FORMAT",
    "MEDIA_FRAME_HEADER_LEN",
    "MAX_MEDIA_FRAME_BYTES",
    "MAX_VIDEO_FRAME_BYTES",
    "WIRE_PREFIX_FORMAT",
    "WIRE_PREFIX_LEN",
    "MAX_UNIX_SOCKET_PATH_BYTES",
    "DEFAULT_SYSTEM_SDDL",
    "WireChannel",
    "MediaFrameKind",
    "MediaFrameError",
    "DesktopBridgeRPCError",
    "MediaFrame",
    "encode_wire_frame",
    "decode_wire_frame",
    "encode_jsonrpc_request",
    "encode_jsonrpc_stop",
    "decode_jsonrpc_line",
    "build_user_sid_sddl",
    "current_windows_user_sid",
    "resolve_ipc_endpoint",
    "bind_secure_unix_socket",
    "owner_dacl_sddl",
    "get_bridge_env_pair",
    "set_bridge_env_pair",
    "install_exit_with_parent",
    "DesktopBridgeDriver",
]
