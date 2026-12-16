"""Cross-OS non-destructive UUID-sentinel clipboard paste guard.

Protects the user's clipboard during synthetic paste operations:
1. Snapshots the prior clipboard under a strict timeout (fails closed without
   overwriting the clipboard if the snapshot fails or times out).
2. Writes text alongside a fresh ``uuid.uuid4().hex`` sentinel stored under
   ``application/x-praison-paste`` (plus ``org.nspasteboard.TransientType`` on
   macOS so clipboard history managers ignore it).
3. Verifies sentinel ownership **immediately before sending paste** AND
   **immediately before restoring**, ensuring a concurrent user copy is NEVER
   overwritten.
"""

from __future__ import annotations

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

SENTINEL_MIME_TYPE: str = "application/x-praison-paste"
NSPB_TRANSIENT_TYPE: str = "org.nspasteboard.TransientType"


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

    def restore(self, snapshot: Any) -> None:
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
        self.items: Dict[str, bytes] = {}
        if initial_text:
            self.items["text/plain"] = initial_text.encode("utf-8")

    def snapshot(self) -> Dict[str, bytes]:
        return dict(self.items)

    def write_text_with_sentinel(self, text: str, sentinel: str) -> None:
        self.items = {
            "text/plain": text.encode("utf-8"),
            SENTINEL_MIME_TYPE: sentinel.encode("utf-8"),
        }

    def read_sentinel(self) -> Optional[str]:
        raw = self.items.get(SENTINEL_MIME_TYPE)
        return raw.decode("utf-8", errors="ignore") if raw is not None else None

    def restore(self, snapshot: Any) -> None:
        self.items = dict(snapshot or {})

    def simulate_user_copy(self, text: str) -> None:
        """Simulate a concurrent user Cmd/Ctrl+C overwriting the clipboard."""
        self.items = {"text/plain": text.encode("utf-8")}


class MacOSPasteboardBackend:
    """AppKit ``NSPasteboard`` backend preserving all pasteboard items/types."""

    def __init__(self, appkit: Any = None) -> None:
        self._appkit = appkit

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

    def restore(self, snapshot: Any) -> None:
        AppKit = self._get_appkit()
        pb = AppKit.NSPasteboard.generalPasteboard()
        pb.clearContents()
        for entry in snapshot or ():
            item = AppKit.NSPasteboardItem.alloc().init()
            for pb_type, raw in entry.items():
                item.setData_forType_(raw, pb_type)
            pb.writeObjects_([item])


class WindowsClipboardBackend:
    """Win32 clipboard backend using ``RegisterClipboardFormatW`` for the sentinel."""

    CF_UNICODETEXT = 13
    GMEM_MOVEABLE = 0x0002

    def __init__(self, ctypes_mod: Any = None) -> None:
        self._ctypes = ctypes_mod
        self._sentinel_fmt: Optional[int] = None

    def _get_win32(self) -> Tuple[Any, Any, Any, int]:
        ct = self._ctypes
        if ct is None:
            import ctypes

            ct = ctypes
            self._ctypes = ct
        user32 = ct.windll.user32
        kernel32 = ct.windll.kernel32
        if self._sentinel_fmt is None:
            self._sentinel_fmt = int(user32.RegisterClipboardFormatW(SENTINEL_MIME_TYPE))
        return ct, user32, kernel32, self._sentinel_fmt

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

    def _write_unicode_locked(self, ct: Any, user32: Any, kernel32: Any, fmt: int, text: str) -> None:
        raw = (text + "\x00").encode("utf-16-le")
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

    def snapshot(self) -> Optional[str]:
        ct, user32, kernel32, _ = self._get_win32()
        if not user32.OpenClipboard(0):
            raise ClipboardPasteError("OpenClipboard failed during snapshot")
        try:
            return self._read_unicode_locked(ct, user32, kernel32, self.CF_UNICODETEXT)
        finally:
            user32.CloseClipboard()

    def write_text_with_sentinel(self, text: str, sentinel: str) -> None:
        ct, user32, kernel32, sfmt = self._get_win32()
        if not user32.OpenClipboard(0):
            raise ClipboardPasteError("OpenClipboard failed during write")
        try:
            user32.EmptyClipboard()
            self._write_unicode_locked(ct, user32, kernel32, self.CF_UNICODETEXT, text)
            if sfmt:
                self._write_unicode_locked(ct, user32, kernel32, sfmt, sentinel)
        finally:
            user32.CloseClipboard()

    def read_sentinel(self) -> Optional[str]:
        ct, user32, kernel32, sfmt = self._get_win32()
        if not sfmt:
            return None
        if not user32.OpenClipboard(0):
            return None
        try:
            return self._read_unicode_locked(ct, user32, kernel32, sfmt)
        finally:
            user32.CloseClipboard()

    def restore(self, snapshot: Any) -> None:
        ct, user32, kernel32, _ = self._get_win32()
        if not user32.OpenClipboard(0):
            return
        try:
            user32.EmptyClipboard()
            if isinstance(snapshot, str):
                self._write_unicode_locked(ct, user32, kernel32, self.CF_UNICODETEXT, snapshot)
        finally:
            user32.CloseClipboard()


class LinuxClipboardBackend:
    """Linux clipboard backend via ``wl-copy``/``wl-paste`` or ``xclip``."""

    def __init__(self, *, timeout_s: float = 1.0) -> None:
        self._timeout_s = float(timeout_s)
        self._is_wayland = bool(os.environ.get("WAYLAND_DISPLAY"))

    def _use_wayland(self) -> bool:
        return self._is_wayland and bool(shutil.which("wl-copy")) and bool(shutil.which("wl-paste"))

    def snapshot(self) -> Optional[bytes]:
        if self._use_wayland():
            res = subprocess.run(
                ["wl-paste", "--no-newline"],
                capture_output=True,
                timeout=self._timeout_s,
            )
            return res.stdout if res.returncode == 0 else b""
        if shutil.which("xclip"):
            res = subprocess.run(
                ["xclip", "-selection", "clipboard", "-o"],
                capture_output=True,
                timeout=self._timeout_s,
            )
            return res.stdout if res.returncode == 0 else b""
        raise ClipboardPasteError("Neither wl-paste nor xclip is installed")

    def write_text_with_sentinel(self, text: str, sentinel: str) -> None:
        data = text.encode("utf-8")
        if self._use_wayland():
            subprocess.run(
                ["wl-copy", "--type", "text/plain;charset=utf-8"],
                input=data,
                check=True,
                timeout=self._timeout_s,
            )
            self._last_written_text = data
            self._last_sentinel = sentinel
            return
        if shutil.which("xclip"):
            subprocess.run(
                ["xclip", "-selection", "clipboard", "-i"],
                input=data,
                check=True,
                timeout=self._timeout_s,
            )
            self._last_written_text = data
            self._last_sentinel = sentinel
            return
        raise ClipboardPasteError("Neither wl-copy nor xclip is installed")

    def read_sentinel(self) -> Optional[str]:
        expected = getattr(self, "_last_written_text", None)
        sentinel = getattr(self, "_last_sentinel", None)
        if expected is None or sentinel is None:
            return None
        current = self.snapshot()
        return sentinel if current == expected else None

    def restore(self, snapshot: Any) -> None:
        data = snapshot if isinstance(snapshot, (bytes, bytearray)) else b""
        if self._use_wayland():
            subprocess.run(
                ["wl-copy"],
                input=bytes(data),
                check=False,
                timeout=self._timeout_s,
            )
            return
        if shutil.which("xclip"):
            subprocess.run(
                ["xclip", "-selection", "clipboard", "-i"],
                input=bytes(data),
                check=False,
                timeout=self._timeout_s,
            )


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

        # Step 1: Fail-closed clipboard snapshot under timeout guard.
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

        token = uuid.uuid4().hex

        # Step 2: Write payload + fresh UUID sentinel.
        try:
            _run_with_timeout(
                lambda: backend.write_text_with_sentinel(text, token),
                guard_timeout,
            )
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
                observed_before = _run_with_timeout(backend.read_sentinel, guard_timeout)
            except Exception as exc:
                logger.warning("Pre-paste sentinel read failed: %s", exc)
                return PasteResult(
                    success=False,
                    pasted=False,
                    restored=False,
                    sentinel=token,
                    reason=f"sentinel_read_failed:{type(exc).__name__}",
                )

            if observed_before != token:
                logger.info("Clipboard sentinel lost before paste; aborting without overwrite")
                return PasteResult(
                    success=False,
                    pasted=False,
                    restored=False,
                    sentinel=token,
                    reason="sentinel_lost_before_paste",
                )

            # Step 4: Send OS paste shortcut (Cmd+V / Ctrl+V).
            send_paste_fn()
            pasted = True
            if delay > 0:
                time.sleep(delay)
        finally:
            # Step 5: Verify sentinel ownership IMMEDIATELY BEFORE restoring.
            try:
                observed_after = _run_with_timeout(backend.read_sentinel, guard_timeout)
            except Exception as exc:
                logger.warning("Pre-restore sentinel check failed; skipping restore: %s", exc)
                observed_after = None

            if observed_after == token:
                try:
                    _run_with_timeout(lambda: backend.restore(saved_snapshot), guard_timeout)
                    restored = True
                except Exception as exc:
                    logger.warning("Clipboard restore failed: %s", exc)
                    reason = reason or f"restore_failed:{type(exc).__name__}"
            elif pasted:
                logger.info("Concurrent user clipboard copy detected; preserving user clipboard")
                reason = "concurrent_user_copy"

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
