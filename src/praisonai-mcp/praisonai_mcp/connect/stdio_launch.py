"""Windows-safe argv resolution and subprocess cleanup for MCP stdio servers."""

from __future__ import annotations

import os
import shutil
import subprocess
from typing import List, Sequence

# Only extensions Windows can launch without a separate interpreter.
_WINDOWS_LAUNCH_EXTS: Sequence[str] = (".COM", ".EXE", ".BAT", ".CMD")


def is_windows() -> bool:
    return os.name == "nt"


def resolve_stdio_argv(argv: List[str]) -> List[str]:
    """Return an argv list that ``Popen`` can start on this host.

    On Windows, ``npx`` / ``npm`` are usually ``.cmd`` shims. ``Popen`` does not
    apply ``PATHEXT``, so ``["npx", ...]`` fails with ``WinError 2``. A bare
    ``shutil.which("npx")`` may return the extension-less Node shim beside
    ``npx.cmd``, which fails with ``WinError 193``. This helper therefore tries
    only launchable extensions (``.COM`` … ``.CMD``), never ``.PS1`` / ``.JS``.
    """
    if not is_windows() or not argv or not argv[0]:
        return argv

    cmd = argv[0]
    allowed = {ext.lower() for ext in _WINDOWS_LAUNCH_EXTS}
    ext = os.path.splitext(cmd)[1].lower()
    if ext and ext in allowed:
        found = shutil.which(cmd)
        return [found or cmd, *argv[1:]]

    for suffix in _WINDOWS_LAUNCH_EXTS:
        found = shutil.which(cmd + suffix)
        if found:
            return [found, *argv[1:]]
    return argv


def _taskkill_tree(pid: int) -> bool:
    try:
        result = subprocess.run(
            ["taskkill", "/T", "/F", "/PID", str(pid)],
            capture_output=True,
            timeout=30,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0


def stop_subprocess_tree(proc: subprocess.Popen, *, wait_timeout: float = 5) -> None:
    """Stop ``proc`` and any children it spawned."""
    if proc.poll() is not None:
        return

    if is_windows():
        _taskkill_tree(proc.pid)
        try:
            proc.wait(timeout=wait_timeout)
        except subprocess.TimeoutExpired:
            pass
        return

    try:
        proc.terminate()
        proc.wait(timeout=wait_timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=wait_timeout)