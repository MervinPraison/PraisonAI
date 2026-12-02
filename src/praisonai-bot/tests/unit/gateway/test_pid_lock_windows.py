#!/usr/bin/env python3
"""Regression tests for PID liveness checks on Windows and POSIX.

On Windows, ``os.kill(pid, 0)`` maps to ``GenerateConsoleCtrlEvent(CTRL_C_EVENT, pid)``
which broadcasts a real Ctrl+C interrupt (and can also raise ``SystemError``),
instead of performing a POSIX liveness probe.
"""

import ctypes
import gc
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

# Resolve from the repository root so direct execution finds the packages.
REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src" / "praisonai-bot"))

import praisonai_bot.gateway.port_utils as port_utils
from praisonai_bot.gateway.port_utils import (
    GatewayPIDLock,
    _process_create_time,
    check_port_available,
    is_process_running,
)


def _make_lock(tmp_path):
    return GatewayPIDLock(lock_dir=tmp_path, host="127.0.0.1", port=18789)


def _patch_windows_kernel32(
    monkeypatch,
    *,
    handle,
    last_error=0,
    exit_code_ok=1,
    exit_code=259,
):
    """Patch ctypes kernel32 calls so Windows liveness logic runs on any OS."""
    calls = {"open": [], "get_exit": [], "close": []}

    class _FakeFunc:
        def __init__(self, impl):
            self._impl = impl
            self.argtypes = None
            self.restype = None

        def __call__(self, *args):
            return self._impl(*args)

    def _open_process(access, inherit, pid):
        calls["open"].append((access, inherit, pid))
        return handle

    def _get_exit_code(h, out_ptr):
        calls["get_exit"].append(h)
        if exit_code_ok:
            # ctypes.byref(c_uint32) exposes the underlying ctypes object via _obj.
            out_ptr._obj.value = exit_code
        return exit_code_ok

    def _close_handle(h):
        calls["close"].append(h)
        return 1

    class _FakeKernel32:
        OpenProcess = _FakeFunc(_open_process)
        GetExitCodeProcess = _FakeFunc(_get_exit_code)
        CloseHandle = _FakeFunc(_close_handle)

    def _forbid_kill(pid, sig):
        raise AssertionError(f"os.kill({pid}, {sig}) must not be called on Windows")

    monkeypatch.setattr(port_utils.sys, "platform", "win32")
    monkeypatch.setattr(os, "kill", _forbid_kill)
    monkeypatch.setattr(ctypes, "WinDLL", lambda name, use_last_error=False: _FakeKernel32(), raising=False)
    monkeypatch.setattr(ctypes, "set_last_error", lambda err: None, raising=False)
    monkeypatch.setattr(ctypes, "get_last_error", lambda: last_error, raising=False)
    return calls


# ---------------------------------------------------------------------------
# POSIX os.kill(pid, 0) semantics (pinned across all host platforms)
# ---------------------------------------------------------------------------

def test_is_process_running_systemerror(monkeypatch, tmp_path):
    """SystemError from os.kill must be treated as 'not running', not raised."""
    def bad_kill(pid, sig):
        raise SystemError("kill returned a result with an exception set")

    monkeypatch.setattr(port_utils.sys, "platform", "linux")
    monkeypatch.setattr(os, "kill", bad_kill)
    assert _make_lock(tmp_path)._is_process_running(12345) is False


def test_is_process_running_valueerror(monkeypatch, tmp_path):
    """ValueError from os.kill must be treated as 'not running', not raised."""
    def bad_kill(pid, sig):
        raise ValueError("invalid pid")

    monkeypatch.setattr(port_utils.sys, "platform", "linux")
    monkeypatch.setattr(os, "kill", bad_kill)
    assert _make_lock(tmp_path)._is_process_running(12345) is False
    assert _make_lock(tmp_path)._is_process_running(-1) is False


def test_is_process_running_dead_process(monkeypatch, tmp_path):
    """OSError still maps to 'not running' so stale locks are detected."""
    def dead_kill(pid, sig):
        raise ProcessLookupError()

    monkeypatch.setattr(port_utils.sys, "platform", "linux")
    monkeypatch.setattr(os, "kill", dead_kill)
    assert _make_lock(tmp_path)._is_process_running(99999) is False


def test_is_process_running_alive(monkeypatch, tmp_path):
    """A successful os.kill(pid, 0) reports the process as running."""
    monkeypatch.setattr(port_utils.sys, "platform", "linux")
    monkeypatch.setattr(os, "kill", lambda pid, sig: None)
    assert _make_lock(tmp_path)._is_process_running(4321) is True


def test_a_process_we_may_not_signal_is_treated_as_running(monkeypatch, tmp_path):
    """PermissionError means the process exists. Reporting it dead deletes a
    live gateway's lock and admits a second poller for the same bot token."""
    def denied_kill(pid, sig):
        raise PermissionError()

    monkeypatch.setattr(port_utils.sys, "platform", "linux")
    monkeypatch.setattr(os, "kill", denied_kill)
    assert _make_lock(tmp_path)._is_process_running(1) is True


# ---------------------------------------------------------------------------
# Windows OpenProcess / GetExitCodeProcess semantics (mocked, cross-platform)
# ---------------------------------------------------------------------------

def test_windows_openprocess_still_active_returns_true_and_closes_handle(monkeypatch):
    calls = _patch_windows_kernel32(monkeypatch, handle=0x1234, exit_code=259)
    assert is_process_running(4321) is True
    assert calls["open"] == [(0x1000, False, 4321)]
    assert calls["get_exit"] == [0x1234]
    assert calls["close"] == [0x1234]


def test_windows_openprocess_exited_process_returns_false_and_closes_handle(monkeypatch):
    calls = _patch_windows_kernel32(monkeypatch, handle=0x1234, exit_code=0)
    assert is_process_running(4321) is False
    assert calls["close"] == [0x1234]


def test_windows_openprocess_getexitcode_failure_returns_false_and_closes_handle(monkeypatch):
    calls = _patch_windows_kernel32(monkeypatch, handle=0x1234, exit_code_ok=0)
    assert is_process_running(4321) is False
    assert calls["close"] == [0x1234]


def test_windows_openprocess_access_denied_is_treated_as_running(monkeypatch):
    calls = _patch_windows_kernel32(monkeypatch, handle=0, last_error=5)
    assert is_process_running(4) is True
    assert calls["close"] == []


def test_windows_openprocess_invalid_parameter_returns_false(monkeypatch):
    calls = _patch_windows_kernel32(monkeypatch, handle=0, last_error=87)
    assert is_process_running(999999) is False
    assert calls["close"] == []


@pytest.mark.parametrize("bad_pid", [None, 0, -1, -999, True, False, 0x100000000])
def test_windows_invalid_pids_return_false_without_win32_call(monkeypatch, bad_pid):
    calls = _patch_windows_kernel32(monkeypatch, handle=0x1234, exit_code=259)
    assert is_process_running(bad_pid) is False
    assert calls["open"] == []


# ---------------------------------------------------------------------------
# Real-process regression tests (including live Windows no-CTRL_C_EVENT check)
# ---------------------------------------------------------------------------

def test_live_current_pid_is_running_without_triggering_sigint(monkeypatch, tmp_path):
    """Checking os.getpid() returns True without firing SIGINT / CTRL_C_EVENT."""
    from praisonai_bot.kanban.sqlite_store import SQLiteKanbanStore

    sigint_received = []
    previous_handler = signal.getsignal(signal.SIGINT)

    def _on_sigint(signum, frame):
        sigint_received.append(signum)

    if sys.platform == "win32":
        monkeypatch.setattr(
            os,
            "kill",
            lambda pid, sig: (_ for _ in ()).throw(
                AssertionError(f"os.kill({pid}, {sig}) must not be called on Windows")
            ),
        )

    signal.signal(signal.SIGINT, _on_sigint)
    try:
        pid = os.getpid()
        assert is_process_running(pid) is True
        assert _make_lock(tmp_path)._is_process_running(pid) is True
        assert SQLiteKanbanStore._pid_alive(pid) is True
    finally:
        signal.signal(signal.SIGINT, previous_handler)

    assert sigint_received == []


def test_exited_subprocess_pid_reports_not_running():
    """An exited process PID and invalid PIDs report False."""
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    pid = proc.pid
    proc.wait(timeout=10)
    # Exited with code 0 (handle may still be open on Windows until Popen is GC'd).
    assert is_process_running(pid) is False
    del proc
    gc.collect()
    assert is_process_running(pid) is False
    assert is_process_running(0) is False
    assert is_process_running(-1) is False


def test_kanban_reclaim_stale_claims_keeps_live_worker_without_os_kill(monkeypatch, tmp_path):
    """SQLiteKanbanStore.reclaim_stale_claims keeps a live worker without os.kill on Windows."""
    from praisonai_bot.kanban.sqlite_store import SQLiteKanbanStore

    monkeypatch.setenv("PRAISONAI_KANBAN_DB", str(tmp_path / "kanban.db"))
    store = SQLiteKanbanStore()
    store.create_task({"id": "t-live", "title": "live job", "status": "ready"})
    assert store.claim_task("t-live", "worker-1", ttl_seconds=0, worker_pid=os.getpid())

    if sys.platform == "win32":
        monkeypatch.setattr(
            os,
            "kill",
            lambda pid, sig: (_ for _ in ()).throw(
                AssertionError(f"os.kill({pid}, {sig}) must not be called on Windows")
            ),
        )

    assert store.reclaim_stale_claims(stale_timeout_seconds=1800) == []


def test_gateway_stop_polls_via_is_process_running_not_signal_zero(monkeypatch):
    """GatewayHandler stop/force-kill poll liveness via is_process_running, not os.kill(pid, 0)."""
    from praisonai_bot.cli.features.gateway import GatewayHandler

    kill_calls = []
    poll_calls = []

    def _fake_kill(pid, sig):
        assert sig != 0, "liveness polling must not call os.kill(pid, 0)"
        kill_calls.append((pid, sig))

    def _fake_running(pid):
        poll_calls.append(pid)
        return False

    monkeypatch.setattr(os, "kill", _fake_kill)
    monkeypatch.setattr(port_utils, "is_process_running", _fake_running)

    handler = GatewayHandler()
    assert handler._graceful_stop_process(54321, drain_timeout=1) is True
    assert handler._force_kill_process(54321) is True
    assert len(kill_calls) == 2
    assert poll_calls == [54321, 54321]


def test_a_recycled_pid_is_not_mistaken_for_the_gateway(tmp_path):
    """Same PID, wrong start-time fingerprint: the original gateway is gone."""
    lock = _make_lock(tmp_path)
    assert lock.acquire_lock("127.0.0.1", 18789) is True

    # Rewrite the lock keeping our PID but with a start time that cannot match.
    content = lock.lock_file.read_text().strip().split("\n")
    content[0] = str(os.getpid())
    content[4] = "0.0"  # wrong create_time
    lock.lock_file.write_text("\n".join(content) + "\n")

    assert lock._lock_is_ours() is False


def test_matching_fingerprint_keeps_the_lock_ours(tmp_path):
    """Our own live process with the recorded fingerprint stays 'ours'."""
    lock = _make_lock(tmp_path)
    assert lock.acquire_lock("127.0.0.1", 18789) is True
    assert lock._lock_is_ours() is True


def test_port_collision_message_survives_the_installed_psutil():
    """check_port_available must never raise on the installed psutil; a busy
    port returns (False, ...) so the friendly diagnostic can render."""
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        busy_port = srv.getsockname()[1]
        ok, _pid = check_port_available("127.0.0.1", busy_port)
        assert ok is False


def test_create_time_helper_returns_float_for_live_process():
    """The fingerprint helper works against the current process."""
    assert isinstance(_process_create_time(os.getpid()), float)
