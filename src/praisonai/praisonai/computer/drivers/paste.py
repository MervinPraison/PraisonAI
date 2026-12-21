"""Cross-OS non-destructive UUID-sentinel clipboard paste guard.

Protects the user's clipboard during synthetic paste operations:
1. Snapshots the prior clipboard under a strict timeout (fails closed without
   overwriting the clipboard if the snapshot fails or times out).
2. Writes text alongside a fresh ``uuid.uuid4().hex`` sentinel stored under
   ``application/x-praisonai-paste-sentinel`` (plus ``org.nspasteboard.TransientType`` on
   macOS so clipboard history managers ignore it).
3. Verifies sentinel ownership **immediately before sending paste** AND
   **immediately before restoring**, ensuring a concurrent user copy is NEVER
   overwritten.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple, runtime_checkable

logger = logging.getLogger(__name__)

SENTINEL_MIME_TYPE: str = "application/x-praisonai-paste-sentinel"
NSPB_TRANSIENT_TYPE: str = "org.nspasteboard.TransientType"

# Win32 clipboard formats backed by GDI/owner-display handles rather than HGLOBAL
# memory blocks; they cannot be safely snapshotted with GlobalSize/GlobalLock.
_UNCOPYABLE_WIN32_FORMATS: frozenset[int] = frozenset(
    {
        2,     # CF_BITMAP
        3,     # CF_METAFILEPICT
        9,     # CF_PALETTE
        14,    # CF_ENHMETAFILE
        0x80,  # CF_OWNERDISPLAY
        0x81,  # CF_DSPTEXT
        0x82,  # CF_DSPBITMAP
        0x83,  # CF_DSPMETAFILEPICT
        0x8E,  # CF_DSPENHMETAFILE
    }
)


class ClipboardPasteError(RuntimeError):
    """Raised when a clipboard paste operation cannot complete safely."""


@dataclass(frozen=True)
class PasteResult:
    """Outcome of a ``UUIDPasteGuard.paste`` operation."""

    success: bool
    pasted: bool
    restored: bool
    sentinel: str = ""
    reason: str = ""


@runtime_checkable
class ClipboardBackendProtocol(Protocol):
    """Minimal cross-OS clipboard backend contract."""

    def snapshot(self) -> Any:
        """Capture current clipboard contents for later restoration."""
        ...

    def write_text_with_sentinel(self, text: str, sentinel: str) -> None:
        """Write ``text`` and the ``SENTINEL_MIME_TYPE`` token to the clipboard."""
        ...

    def read_sentinel(self) -> Optional[str]:
        """Read the current ``SENTINEL_MIME_TYPE`` token if still owned."""
        ...

    def restore(self, snapshot: Any) -> bool:
        """Restore a previously captured clipboard snapshot."""
        ...


def _run_with_timeout(fn: Callable[[], Any], timeout_s: float) -> Any:
    """Execute ``fn`` on a daemon thread so hung clipboard servers cannot block."""
    if timeout_s <= 0:
        return fn()

    done = threading.Event()
    result_box: List[Any] = []
    error_box: List[BaseException] = []

    def _worker() -> None:
        try:
            result_box.append(fn())
        except BaseException as exc:  # noqa: BLE001
            error_box.append(exc)
        finally:
            done.set()

    t = threading.Thread(target=_worker, name="praisonai-clipboard-guard", daemon=True)
    t.start()
    if not done.wait(timeout=timeout_s):
        raise TimeoutError(f"Clipboard operation timed out after {timeout_s:.2f}s")
    if error_box:
        raise error_box[0]
    return result_box[0] if result_box else None


class InMemoryClipboardBackend:
    """Deterministic in-memory clipboard backend for unit tests."""

    def __init__(self, initial_text: str = "") -> None:
        self._lock = threading.Lock()
        self.items: Dict[str, bytes] = {}
        if initial_text:
            self.items["text/plain"] = initial_text.encode("utf-8")

    def snapshot(self) -> Dict[str, bytes]:
        with self._lock:
            return dict(self.items)

    def write_text_with_sentinel(self, text: str, sentinel: str) -> None:
        with self._lock:
            self.items = {
                "text/plain": text.encode("utf-8"),
                SENTINEL_MIME_TYPE: sentinel.encode("utf-8"),
            }

    def read_sentinel(self) -> Optional[str]:
        with self._lock:
            raw = self.items.get(SENTINEL_MIME_TYPE)
            return raw.decode("utf-8", errors="ignore") if raw is not None else None

    def restore(self, snapshot: Any) -> bool:
        with self._lock:
            self.items = dict(snapshot or {})
            return True

    def restore_if_owned(self, sentinel: str, snapshot: Any) -> bool:
        """Atomically restore ``snapshot`` only if ``sentinel`` is still present."""
        with self._lock:
            raw = self.items.get(SENTINEL_MIME_TYPE)
            observed = raw.decode("utf-8", errors="ignore") if raw is not None else None
            if observed != sentinel:
                return False
            self.items = dict(snapshot or {})
            return True

    def simulate_user_copy(self, text: str) -> None:
        """Simulate a concurrent user Cmd/Ctrl+C overwriting the clipboard."""
        with self._lock:
            self.items = {"text/plain": text.encode("utf-8")}


class MacOSPasteboardBackend:
    """AppKit ``NSPasteboard`` backend preserving all pasteboard items/types."""

    def __init__(self, appkit: Any = None) -> None:
        self._appkit = appkit
        self._lock = threading.Lock()

    def _get_appkit(self) -> Any:
        if self._appkit is not None:
            return self._appkit
        import AppKit  # type: ignore[import-not-found]

        self._appkit = AppKit
        return AppKit

    def snapshot(self) -> List[Dict[str, bytes]]:
        AppKit = self._get_appkit()
        pb = AppKit.NSPasteboard.generalPasteboard()
        saved_items: List[Dict[str, bytes]] = []
        for item in pb.pasteboardItems() or ():
            entry: Dict[str, bytes] = {}
            for pb_type in item.types() or ():
                data = item.dataForType_(pb_type)
                if data is not None:
                    entry[str(pb_type)] = bytes(data)
            if entry:
                saved_items.append(entry)
        return saved_items

    def write_text_with_sentinel(self, text: str, sentinel: str) -> None:
        AppKit = self._get_appkit()
        pb = AppKit.NSPasteboard.generalPasteboard()
        pb.clearContents()
        pb.declareTypes_owner_(
            [
                AppKit.NSPasteboardTypeString,
                NSPB_TRANSIENT_TYPE,
                SENTINEL_MIME_TYPE,
            ],
            None,
        )
        pb.setString_forType_(text, AppKit.NSPasteboardTypeString)
        pb.setData_forType_(b"1", NSPB_TRANSIENT_TYPE)
        pb.setData_forType_(sentinel.encode("utf-8"), SENTINEL_MIME_TYPE)

    def read_sentinel(self) -> Optional[str]:
        AppKit = self._get_appkit()
        pb = AppKit.NSPasteboard.generalPasteboard()
        data = pb.dataForType_(SENTINEL_MIME_TYPE)
        if data is None:
            return None
        return bytes(data).decode("utf-8", errors="ignore").strip() or None

    def restore(self, snapshot: Any) -> bool:
        AppKit = self._get_appkit()
        pb = AppKit.NSPasteboard.generalPasteboard()
        pb.clearContents()
        for entry in snapshot or ():
            item = AppKit.NSPasteboardItem.alloc().init()
            for pb_type, raw in entry.items():
                item.setData_forType_(raw, pb_type)
            ok = pb.writeObjects_([item])
            if ok is False:
                raise ClipboardPasteError("NSPasteboard writeObjects_ failed during restore")
        return True

    def restore_if_owned(self, sentinel: str, snapshot: Any) -> bool:
        with self._lock:
            if self.read_sentinel() != sentinel:
                return False
            return self.restore(snapshot)


def _configure_win32_clipboard_prototypes(ct: Any, user32: Any, kernel32: Any) -> None:
    """Configure 64-bit pointer-safe ``argtypes``/``restype`` for Win32 clipboard APIs."""
    import ctypes as _real_ctypes

    c_void_p = getattr(ct, "c_void_p", _real_ctypes.c_void_p)
    c_wchar_p = getattr(ct, "c_wchar_p", _real_ctypes.c_wchar_p)
    c_uint = getattr(ct, "c_uint", _real_ctypes.c_uint)
    c_int = getattr(ct, "c_int", _real_ctypes.c_int)
    c_size_t = getattr(ct, "c_size_t", _real_ctypes.c_size_t)

    user32_specs = {
        "RegisterClipboardFormatW": ([c_wchar_p], c_uint),
        "OpenClipboard": ([c_void_p], c_int),
        "CloseClipboard": ([], c_int),
        "EmptyClipboard": ([], c_int),
        "IsClipboardFormatAvailable": ([c_uint], c_int),
        "GetClipboardData": ([c_uint], c_void_p),
        "SetClipboardData": ([c_uint, c_void_p], c_void_p),
        "EnumClipboardFormats": ([c_uint], c_uint),
        "CreateWindowExW": (
            [
                c_uint,
                c_wchar_p,
                c_wchar_p,
                c_uint,
                c_int,
                c_int,
                c_int,
                c_int,
                c_void_p,
                c_void_p,
                c_void_p,
                c_void_p,
            ],
            c_void_p,
        ),
        "DestroyWindow": ([c_void_p], c_int),
    }
    kernel32_specs = {
        "GlobalAlloc": ([c_uint, c_size_t], c_void_p),
        "GlobalLock": ([c_void_p], c_void_p),
        "GlobalUnlock": ([c_void_p], c_int),
        "GlobalFree": ([c_void_p], c_void_p),
        "GlobalSize": ([c_void_p], c_size_t),
    }

    for lib, specs in ((user32, user32_specs), (kernel32, kernel32_specs)):
        for fn_name, (argtypes, restype) in specs.items():
            fn = getattr(lib, fn_name, None)
            if fn is None:
                continue
            try:
                fn.argtypes = argtypes
                fn.restype = restype
            except (AttributeError, TypeError) as exc:
                logger.debug("Skipping prototype config for %s: %s", fn_name, exc)


class WindowsClipboardBackend:
    """Win32 clipboard backend using ``HWND_MESSAGE``, 64-bit prototypes, and full-format snapshot."""

    CF_UNICODETEXT = 13
    GMEM_MOVEABLE = 0x0002
    HWND_MESSAGE = -3

    def __init__(self, ctypes_mod: Any = None) -> None:
        self._ctypes = ctypes_mod
        self._sentinel_fmt: Optional[int] = None
        self._prototypes_configured: bool = False
        self._hwnd: Any = None

    def _get_win32(self) -> Tuple[Any, Any, Any, int]:
        ct = self._ctypes
        if ct is None:
            import ctypes

            ct = ctypes
            self._ctypes = ct
        user32 = ct.windll.user32
        kernel32 = ct.windll.kernel32
        if not self._prototypes_configured:
            _configure_win32_clipboard_prototypes(ct, user32, kernel32)
            self._prototypes_configured = True
        if self._sentinel_fmt is None:
            self._sentinel_fmt = int(user32.RegisterClipboardFormatW(SENTINEL_MIME_TYPE))
        return ct, user32, kernel32, self._sentinel_fmt

    def _ensure_hwnd(self, ct: Any, user32: Any) -> Any:
        if self._hwnd:
            return self._hwnd
        c_void_p = getattr(ct, "c_void_p", None)
        parent_hwnd = c_void_p(self.HWND_MESSAGE) if c_void_p is not None else self.HWND_MESSAGE
        hwnd = user32.CreateWindowExW(
            0,
            "STATIC",
            "PraisonAIClipboardGuard",
            0,
            0,
            0,
            0,
            0,
            parent_hwnd,
            None,
            None,
            None,
        )
        if not hwnd:
            raise ClipboardPasteError(
                "CreateWindowExW(HWND_MESSAGE) failed for Win32 clipboard ownership"
            )
        self._hwnd = hwnd
        return hwnd

    def close(self) -> None:
        if self._hwnd:
            try:
                ct = self._ctypes
                if ct is not None:
                    ct.windll.user32.DestroyWindow(self._hwnd)
            except Exception as exc:
                logger.debug("DestroyWindow failed during clipboard backend close: %s", exc)
            finally:
                self._hwnd = None

    def _read_unicode_locked(self, ct: Any, user32: Any, kernel32: Any, fmt: int) -> Optional[str]:
        if not user32.IsClipboardFormatAvailable(fmt):
            return None
        handle = user32.GetClipboardData(fmt)
        if not handle:
            return None
        ptr = kernel32.GlobalLock(handle)
        if not ptr:
            return None
        try:
            return ct.wstring_at(ptr)
        finally:
            kernel32.GlobalUnlock(handle)

    def _write_bytes_locked(
        self, ct: Any, user32: Any, kernel32: Any, fmt: int, raw: bytes
    ) -> None:
        hmem = kernel32.GlobalAlloc(self.GMEM_MOVEABLE, len(raw))
        if not hmem:
            raise ClipboardPasteError("GlobalAlloc failed for clipboard write")
        ptr = kernel32.GlobalLock(hmem)
        if not ptr:
            kernel32.GlobalFree(hmem)
            raise ClipboardPasteError("GlobalLock failed for clipboard write")
        try:
            ct.memmove(ptr, raw, len(raw))
        finally:
            kernel32.GlobalUnlock(hmem)
        if not user32.SetClipboardData(fmt, hmem):
            kernel32.GlobalFree(hmem)
            raise ClipboardPasteError("SetClipboardData failed")

    def _write_unicode_locked(
        self, ct: Any, user32: Any, kernel32: Any, fmt: int, text: str
    ) -> None:
        raw = (text + "\x00").encode("utf-16-le")
        self._write_bytes_locked(ct, user32, kernel32, fmt, raw)

    def _write_snapshot_locked(
        self, ct: Any, user32: Any, kernel32: Any, snapshot: Any
    ) -> None:
        if snapshot is None:
            return
        if isinstance(snapshot, str):
            self._write_unicode_locked(ct, user32, kernel32, self.CF_UNICODETEXT, snapshot)
            return
        for fmt, raw in snapshot:
            self._write_bytes_locked(ct, user32, kernel32, int(fmt), bytes(raw))

    def snapshot(self) -> List[Tuple[int, bytes]]:
        ct, user32, kernel32, sfmt = self._get_win32()
        hwnd = self._ensure_hwnd(ct, user32)
        if not user32.OpenClipboard(hwnd):
            raise ClipboardPasteError("OpenClipboard failed during snapshot")
        try:
            saved: List[Tuple[int, bytes]] = []
            seen: set[int] = set()
            fmt = int(user32.EnumClipboardFormats(0))
            while fmt:
                if fmt in seen:
                    break
                seen.add(fmt)
                if fmt == sfmt:
                    fmt = int(user32.EnumClipboardFormats(fmt))
                    continue
                if fmt in _UNCOPYABLE_WIN32_FORMATS:
                    raise ClipboardPasteError(
                        f"Clipboard contains non-HGLOBAL format ({fmt}); refusing to overwrite"
                    )
                handle = user32.GetClipboardData(fmt)
                if not handle:
                    raise ClipboardPasteError(
                        f"GetClipboardData failed for clipboard format {fmt}; failing closed"
                    )
                size = int(kernel32.GlobalSize(handle))
                if size <= 0:
                    raise ClipboardPasteError(
                        f"GlobalSize returned {size} for clipboard format {fmt}; failing closed"
                    )
                ptr = kernel32.GlobalLock(handle)
                if not ptr:
                    raise ClipboardPasteError(
                        f"GlobalLock failed for clipboard format {fmt}; failing closed"
                    )
                try:
                    raw = ct.string_at(ptr, size)
                finally:
                    kernel32.GlobalUnlock(handle)
                saved.append((fmt, raw))
                fmt = int(user32.EnumClipboardFormats(fmt))
            return saved
        finally:
            user32.CloseClipboard()

    def write_text_with_sentinel(self, text: str, sentinel: str) -> None:
        ct, user32, kernel32, sfmt = self._get_win32()
        if not sfmt:
            raise ClipboardPasteError("RegisterClipboardFormatW failed for sentinel format")
        hwnd = self._ensure_hwnd(ct, user32)
        if not user32.OpenClipboard(hwnd):
            raise ClipboardPasteError("OpenClipboard failed during write")
        try:
            if not user32.EmptyClipboard():
                raise ClipboardPasteError("EmptyClipboard failed during write")
            self._write_unicode_locked(ct, user32, kernel32, self.CF_UNICODETEXT, text)
            self._write_unicode_locked(ct, user32, kernel32, sfmt, sentinel)
        finally:
            user32.CloseClipboard()

    def read_sentinel(self) -> Optional[str]:
        ct, user32, kernel32, sfmt = self._get_win32()
        if not sfmt:
            return None
        hwnd = self._ensure_hwnd(ct, user32)
        if not user32.OpenClipboard(hwnd):
            return None
        try:
            return self._read_unicode_locked(ct, user32, kernel32, sfmt)
        finally:
            user32.CloseClipboard()

    def restore(self, snapshot: Any) -> bool:
        ct, user32, kernel32, _ = self._get_win32()
        hwnd = self._ensure_hwnd(ct, user32)
        if not user32.OpenClipboard(hwnd):
            raise ClipboardPasteError("OpenClipboard failed during restore")
        try:
            if not user32.EmptyClipboard():
                raise ClipboardPasteError("EmptyClipboard failed during restore")
            self._write_snapshot_locked(ct, user32, kernel32, snapshot)
            return True
        finally:
            user32.CloseClipboard()

    def restore_if_owned(self, sentinel: str, snapshot: Any) -> bool:
        """Atomically verify sentinel and restore clipboard under one OpenClipboard lock."""
        ct, user32, kernel32, sfmt = self._get_win32()
        if not sfmt:
            return False
        hwnd = self._ensure_hwnd(ct, user32)
        if not user32.OpenClipboard(hwnd):
            raise ClipboardPasteError("OpenClipboard failed during atomic restore")
        try:
            observed = self._read_unicode_locked(ct, user32, kernel32, sfmt)
            if observed != sentinel:
                return False
            if not user32.EmptyClipboard():
                raise ClipboardPasteError("EmptyClipboard failed during atomic restore")
            self._write_snapshot_locked(ct, user32, kernel32, snapshot)
            return True
        finally:
            user32.CloseClipboard()


class LinuxClipboardBackend:
    """Linux clipboard backend via ``wl-copy``/``wl-paste`` or ``xclip``."""

    _EMPTY_CLIPBOARD_MARKERS: Tuple[str, ...] = (
        "nothing is copied",
        "clipboard is empty",
        "no selection",
        "selection is empty",
    )

    def __init__(self, *, timeout_s: float = 1.0) -> None:
        self._timeout_s = float(timeout_s)
        self._is_wayland = bool(os.environ.get("WAYLAND_DISPLAY"))
        self._lock = threading.RLock()
        self._owned_sentinel: Optional[str] = None
        self._owned_text_digest: Optional[str] = None

    def _use_wayland(self) -> bool:
        return self._is_wayland and bool(shutil.which("wl-copy")) and bool(shutil.which("wl-paste"))

    @classmethod
    def _is_empty_clipboard_stderr(cls, stderr: bytes | str) -> bool:
        text = (
            stderr.decode("utf-8", errors="replace")
            if isinstance(stderr, (bytes, bytearray))
            else str(stderr or "")
        ).strip().lower()
        if not text:
            return False
        if any(marker in text for marker in cls._EMPTY_CLIPBOARD_MARKERS):
            return True
        if "selection" in text and "not owned" in text:
            return True
        return False

    def snapshot(self) -> Optional[bytes]:
        if self._use_wayland():
            res = subprocess.run(
                ["wl-paste", "--no-newline"],
                capture_output=True,
                timeout=self._timeout_s,
            )
            if res.returncode == 0:
                return res.stdout
            if self._is_empty_clipboard_stderr(res.stderr):
                return None
            err = (res.stderr or b"").decode("utf-8", errors="replace").strip()
            raise ClipboardPasteError(f"wl-paste snapshot failed (rc={res.returncode}): {err}")
        if shutil.which("xclip"):
            res = subprocess.run(
                ["xclip", "-selection", "clipboard", "-o"],
                capture_output=True,
                timeout=self._timeout_s,
            )
            if res.returncode == 0:
                return res.stdout
            if self._is_empty_clipboard_stderr(res.stderr):
                return None
            err = (res.stderr or b"").decode("utf-8", errors="replace").strip()
            raise ClipboardPasteError(f"xclip snapshot failed (rc={res.returncode}): {err}")
        raise ClipboardPasteError("Neither wl-paste nor xclip is installed")

    def _read_live_bytes(self) -> Optional[bytes]:
        """Read current live clipboard bytes for ownership verification; returns None on error/empty."""
        if self._use_wayland():
            res = subprocess.run(
                ["wl-paste", "--no-newline"],
                capture_output=True,
                timeout=self._timeout_s,
            )
            return res.stdout if res.returncode == 0 else None
        if shutil.which("xclip"):
            res = subprocess.run(
                ["xclip", "-selection", "clipboard", "-o"],
                capture_output=True,
                timeout=self._timeout_s,
            )
            return res.stdout if res.returncode == 0 else None
        return None

    def write_text_with_sentinel(self, text: str, sentinel: str) -> None:
        """Write ``text`` in ONE selection-owning CLI call and bind ``sentinel`` to its SHA-256."""
        data = text.encode("utf-8")
        digest = hashlib.sha256(data).hexdigest()
        if self._use_wayland():
            subprocess.run(
                ["wl-copy", "--type", "text/plain;charset=utf-8"],
                input=data,
                check=True,
                timeout=self._timeout_s,
            )
        elif shutil.which("xclip"):
            subprocess.run(
                ["xclip", "-selection", "clipboard", "-t", "text/plain;charset=utf-8", "-i"],
                input=data,
                check=True,
                timeout=self._timeout_s,
            )
        else:
            raise ClipboardPasteError("Neither wl-copy nor xclip is installed")
        with self._lock:
            self._owned_sentinel = sentinel
            self._owned_text_digest = digest

    def read_sentinel(self) -> Optional[str]:
        with self._lock:
            sentinel = self._owned_sentinel
            expected_digest = self._owned_text_digest
        if not sentinel or not expected_digest:
            return None
        live = self._read_live_bytes()
        if live is None:
            return None
        if hashlib.sha256(live).hexdigest() != expected_digest:
            return None
        return sentinel

    def restore(self, snapshot: Any) -> bool:
        if self._use_wayland():
            if snapshot is None:
                res = subprocess.run(
                    ["wl-copy", "--clear"],
                    capture_output=True,
                    timeout=self._timeout_s,
                )
            else:
                res = subprocess.run(
                    ["wl-copy"],
                    input=bytes(snapshot),
                    capture_output=True,
                    timeout=self._timeout_s,
                )
            if res.returncode != 0:
                err = (res.stderr or b"").decode("utf-8", errors="replace").strip()
                raise ClipboardPasteError(f"wl-copy restore failed (rc={res.returncode}): {err}")
            with self._lock:
                self._owned_sentinel = None
                self._owned_text_digest = None
            return True
        if shutil.which("xclip"):
            data = b"" if snapshot is None else bytes(snapshot)
            res = subprocess.run(
                ["xclip", "-selection", "clipboard", "-i"],
                input=data,
                capture_output=True,
                timeout=self._timeout_s,
            )
            if res.returncode != 0:
                err = (res.stderr or b"").decode("utf-8", errors="replace").strip()
                raise ClipboardPasteError(f"xclip restore failed (rc={res.returncode}): {err}")
            with self._lock:
                self._owned_sentinel = None
                self._owned_text_digest = None
            return True
        raise ClipboardPasteError("Neither wl-copy nor xclip is installed")

    def restore_if_owned(self, sentinel: str, snapshot: Any) -> bool:
        with self._lock:
            if not sentinel or self.read_sentinel() != sentinel:
                if self._owned_sentinel == sentinel:
                    self._owned_sentinel = None
                    self._owned_text_digest = None
                return False
            return self.restore(snapshot)


def default_clipboard_backend() -> ClipboardBackendProtocol:
    """Return the default OS clipboard backend for the active platform."""
    if sys.platform == "darwin":
        return MacOSPasteboardBackend()
    if sys.platform == "win32":
        return WindowsClipboardBackend()
    return LinuxClipboardBackend()


class UUIDPasteGuard:
    """Non-destructive UUID-sentinel clipboard paste orchestrator.

    Checks sentinel ownership BOTH immediately before sending the paste keystroke
    AND immediately before restoring the snapshot so concurrent user clipboard
    writes are never clobbered. Fails closed without modifying the clipboard if
    the initial snapshot fails or exceeds ``timeout_s``.
    """

    def __init__(
        self,
        backend: Optional[ClipboardBackendProtocol] = None,
        *,
        timeout_s: float = 1.0,
        restore_delay_s: float = 0.03,
    ) -> None:
        self._backend = backend
        self.timeout_s = float(timeout_s)
        self.restore_delay_s = float(restore_delay_s)

    def _get_backend(self) -> ClipboardBackendProtocol:
        if self._backend is None:
            self._backend = default_clipboard_backend()
        return self._backend

    def paste(
        self,
        text: str,
        send_paste_fn: Callable[[], Any],
        *,
        timeout_s: Optional[float] = None,
        restore_delay_s: Optional[float] = None,
    ) -> PasteResult:
        """Safely paste ``text`` using ``send_paste_fn`` without clobbering user clipboard."""
        guard_timeout = self.timeout_s if timeout_s is None else float(timeout_s)
        delay = self.restore_delay_s if restore_delay_s is None else float(restore_delay_s)
        backend = self._get_backend()
        deadline = (time.monotonic() + guard_timeout) if guard_timeout > 0 else None

        # Step 1: Fail-closed read-only clipboard snapshot under timeout guard.
        try:
            saved_snapshot = _run_with_timeout(backend.snapshot, guard_timeout)
        except TimeoutError as exc:
            logger.warning("Clipboard snapshot timed out; failing closed: %s", exc)
            return PasteResult(
                success=False,
                pasted=False,
                restored=False,
                reason="snapshot_timeout",
            )
        except Exception as exc:
            logger.warning("Clipboard snapshot failed; failing closed: %s", exc)
            return PasteResult(
                success=False,
                pasted=False,
                restored=False,
                reason=f"snapshot_failed:{type(exc).__name__}",
            )

        # Check deadline BEFORE mutating the clipboard (no fire-and-forget daemon mutation).
        if deadline is not None and time.monotonic() >= deadline:
            logger.warning("Clipboard deadline expired before write; failing closed")
            return PasteResult(
                success=False,
                pasted=False,
                restored=False,
                reason="deadline_exceeded",
            )

        token = uuid.uuid4().hex

        # Step 2: Write payload + fresh UUID sentinel directly on calling thread.
        try:
            backend.write_text_with_sentinel(text, token)
        except Exception as exc:
            logger.warning("Clipboard write failed: %s", exc)
            return PasteResult(
                success=False,
                pasted=False,
                restored=False,
                sentinel=token,
                reason=f"write_failed:{type(exc).__name__}",
            )

        pasted = False
        restored = False
        reason = ""

        try:
            # Step 3: Verify sentinel ownership IMMEDIATELY BEFORE sending paste.
            try:
                observed_before = backend.read_sentinel()
            except Exception as exc:
                logger.warning("Pre-paste sentinel read failed: %s", exc)
                reason = f"sentinel_read_failed:{type(exc).__name__}"
                observed_before = None

            if not reason:
                if observed_before != token:
                    logger.info(
                        "Clipboard sentinel lost before paste; aborting without overwrite"
                    )
                    reason = "sentinel_lost_before_paste"
                elif deadline is not None and time.monotonic() >= deadline:
                    logger.warning(
                        "Clipboard deadline expired before paste; aborting paste"
                    )
                    reason = "deadline_exceeded"
                else:
                    # Step 4: Send OS paste shortcut (Cmd+V / Ctrl+V).
                    send_paste_fn()
                    pasted = True
                    if delay > 0:
                        time.sleep(delay)
        finally:
            # Step 5: Atomically verify sentinel ownership and restore prior clipboard.
            restore_if_owned = getattr(backend, "restore_if_owned", None)
            if callable(restore_if_owned):
                try:
                    did_restore = bool(restore_if_owned(token, saved_snapshot))
                    if did_restore:
                        restored = True
                    elif pasted:
                        logger.info(
                            "Concurrent user clipboard copy detected; preserving user clipboard"
                        )
                        reason = reason or "concurrent_user_copy"
                except Exception as exc:
                    logger.warning("Atomic clipboard restore failed: %s", exc)
                    restored = False
                    reason = reason or f"restore_failed:{type(exc).__name__}"
            else:
                try:
                    observed_after = backend.read_sentinel()
                except Exception as exc:
                    logger.warning(
                        "Pre-restore sentinel check failed; skipping restore: %s", exc
                    )
                    observed_after = None

                if observed_after == token:
                    try:
                        ret = backend.restore(saved_snapshot)
                        if ret is False:
                            restored = False
                            reason = reason or "restore_failed"
                        else:
                            restored = True
                    except Exception as exc:
                        logger.warning("Clipboard restore failed: %s", exc)
                        restored = False
                        reason = reason or f"restore_failed:{type(exc).__name__}"
                elif pasted:
                    logger.info(
                        "Concurrent user clipboard copy detected; preserving user clipboard"
                    )
                    reason = reason or "concurrent_user_copy"

        return PasteResult(
            success=pasted,
            pasted=pasted,
            restored=restored,
            sentinel=token,
            reason=reason,
        )


__all__ = [
    "SENTINEL_MIME_TYPE",
    "NSPB_TRANSIENT_TYPE",
    "ClipboardPasteError",
    "PasteResult",
    "ClipboardBackendProtocol",
    "InMemoryClipboardBackend",
    "MacOSPasteboardBackend",
    "WindowsClipboardBackend",
    "LinuxClipboardBackend",
    "default_clipboard_backend",
    "UUIDPasteGuard",
]
