#!/usr/bin/env python3
"""Regression tests for PID liveness checks on Windows and POSIX.

On Windows, ``os.kill(pid, 0)`` maps to ``GenerateConsoleCtrlEvent(CTRL_C_EVENT, pid)``
which broadcasts a real Ctrl+C interrupt (and can also raise ``SystemError``),
instead of performing a POSIX liveness probe.
"""

import ctypes
import os
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import praisonai_bot.gateway.port_utils as port_utils
from praisonai_bot.gateway.port_utils import (
    GatewayPIDLock,
    _process_create_time,
    check_port_available,
    is_process_running,
)


def _make_lock(tmp_path):
    return GatewayPIDLock(lock_dir=tmp_path, host="127.0.0.1", port=18789)


def _patch_windows_kernel32(monkeypatch, *, handle=0x1234, last_error=0, wait_result=258):
    kernel = SimpleNamespace(
        OpenProcess=Mock(return_value=handle),
        WaitForSingleObject=Mock(return_value=wait_result),
        CloseHandle=Mock(),
    )
    monkeypatch.setattr(port_utils, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(os, "kill", Mock(side_effect=AssertionError("unexpected os.kill")))
    monkeypatch.setattr(ctypes, "WinDLL", Mock(return_value=kernel), raising=False)
    monkeypatch.setattr(ctypes, "get_last_error", Mock(return_value=last_error), raising=False)
    return kernel


def test_is_process_running_systemerror(monkeypatch, tmp_path):
    """SystemError from os.kill must be treated as 'not running', not raised."""
    def bad_kill(pid, sig):
        raise SystemError("kill returned a result with an exception set")

    monkeypatch.setattr(port_utils, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(os, "kill", bad_kill)
    assert _make_lock(tmp_path)._is_process_running(12345) is False


def test_is_process_running_valueerror(monkeypatch, tmp_path):
    """ValueError from os.kill must be treated as 'not running', not raised."""
    def bad_kill(pid, sig):
        raise ValueError("invalid pid")

    monkeypatch.setattr(port_utils, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(os, "kill", bad_kill)
    assert _make_lock(tmp_path)._is_process_running(12345) is False
    assert _make_lock(tmp_path)._is_process_running(-1) is False


def test_is_process_running_dead_process(monkeypatch, tmp_path):
    """OSError still maps to 'not running' so stale locks are detected."""
    def dead_kill(pid, sig):
        raise ProcessLookupError()

    monkeypatch.setattr(port_utils, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(os, "kill", dead_kill)
    assert _make_lock(tmp_path)._is_process_running(99999) is False


def test_is_process_running_alive(monkeypatch, tmp_path):
    """A successful os.kill(pid, 0) reports the process as running."""
    monkeypatch.setattr(port_utils, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(os, "kill", lambda pid, sig: None)
    assert _make_lock(tmp_path)._is_process_running(4321) is True


def test_a_process_we_may_not_signal_is_treated_as_running(monkeypatch, tmp_path):
    """PermissionError means the process exists. Reporting it dead deletes a
    live gateway's lock and admits a second poller for the same bot token."""
    def denied_kill(pid, sig):
        raise PermissionError()

    monkeypatch.setattr(port_utils, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(os, "kill", denied_kill)
    assert _make_lock(tmp_path)._is_process_running(1) is True


@pytest.mark.parametrize(("wait_result", "running"), [(0, False), (258, True), (0xFFFFFFFF, True)])
def test_windows_process_handle_wait_result_closes_handle(monkeypatch, wait_result, running):
    kernel = _patch_windows_kernel32(monkeypatch, wait_result=wait_result)
    assert is_process_running(4321) is running
    kernel.OpenProcess.assert_called_once_with(0x100000, False, 4321)
    kernel.WaitForSingleObject.assert_called_once_with(0x1234, 0)
    kernel.CloseHandle.assert_called_once_with(0x1234)


@pytest.mark.parametrize(("error", "running"), [(5, True), (87, False)])
def test_windows_openprocess_error(monkeypatch, error, running):
    kernel = _patch_windows_kernel32(monkeypatch, handle=0, last_error=error)
    assert is_process_running(4321) is running
    kernel.WaitForSingleObject.assert_not_called()
    kernel.CloseHandle.assert_not_called()


@pytest.mark.parametrize("bad_pid", [None, 0, -1, True, 0x100000000])
def test_windows_invalid_pids_skip_win32_call(monkeypatch, bad_pid):
    kernel = _patch_windows_kernel32(monkeypatch)
    assert is_process_running(bad_pid) is False
    kernel.OpenProcess.assert_not_called()


def test_live_current_pid_keeps_lock(monkeypatch, tmp_path):
    if sys.platform == "win32":
        monkeypatch.setattr(os, "kill", Mock(side_effect=AssertionError("unexpected os.kill")))
    assert _make_lock(tmp_path)._is_process_running(os.getpid()) is True


@pytest.mark.parametrize("exit_status", [0, 259])
def test_exited_subprocess_pid_reports_not_running(exit_status):
    # Keep the Popen handle open to exercise the signaled-handle path on Windows.
    with subprocess.Popen([sys.executable, "-c", f"import sys; sys.exit({exit_status})"]) as proc:
        assert proc.wait(timeout=10) == (exit_status if sys.platform == "win32" else exit_status % 256)
        assert is_process_running(proc.pid) is False


def test_kanban_reclaim_stale_claims_keeps_live_worker_without_os_kill(monkeypatch, tmp_path):
    """SQLiteKanbanStore.reclaim_stale_claims keeps a live worker without os.kill on Windows."""
    from praisonai_bot.kanban.sqlite_store import SQLiteKanbanStore

    monkeypatch.setenv("PRAISONAI_KANBAN_DB", str(tmp_path / "kanban.db"))
    store = SQLiteKanbanStore()
    store.create_task({"id": "t-live", "title": "live job", "status": "ready"})
    assert store.claim_task("t-live", "worker-1", ttl_seconds=0, worker_pid=os.getpid())

    if sys.platform == "win32":
        monkeypatch.setattr(os, "kill", Mock(side_effect=AssertionError("unexpected os.kill")))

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
