"""A gateway's single-instance identity is its shared state, not its port (#6208)."""

import asyncio
import multiprocessing
import os
import sys
from pathlib import Path

import pytest

from praisonai_bot.gateway.port_utils import (
    format_collision_error,
    format_state_collision_error,
    resolve_state_dir,
    state_lock,
)


def _claim(d, start, done, results):
    start.wait()  # release every worker at once so the claims genuinely race
    results.put(state_lock(Path(d)).acquire_lock("127.0.0.1", 8765))
    done.wait()  # stay alive until all claimed, so no lock is seen as stale


def _seed_foreign_holder(lock, pid):
    lock.lock_file.write_text(f"{pid}\n127.0.0.1\n8765\n0\n\n")


def test_second_gateway_on_another_port_is_refused(tmp_path, monkeypatch):
    first = state_lock(tmp_path, port=8765)
    _seed_foreign_holder(first, os.getppid())  # a live process other than us
    second = state_lock(tmp_path, port=8766)
    assert second.lock_file == first.lock_file
    assert second.acquire_lock("127.0.0.1", 8766) is False
    msg = format_state_collision_error(tmp_path, second.get_lock_info())
    assert str(tmp_path) in msg and "PRAISONAI_HOME=" in msg


def test_distinct_state_dirs_are_independent(tmp_path):
    a = state_lock(tmp_path / "a")
    _seed_foreign_holder(a, os.getppid())
    assert state_lock(tmp_path / "b").acquire_lock("127.0.0.1", 8766) is True


def test_stale_state_lock_is_reclaimed(tmp_path, monkeypatch):
    lock = state_lock(tmp_path)
    _seed_foreign_holder(lock, 999999)
    monkeypatch.setattr(lock, "_is_process_running", lambda pid: False)
    assert lock.acquire_lock("127.0.0.1", 8765) is True


def test_state_dir_honours_praisonai_home(tmp_path, monkeypatch):
    # All gateway state (locks, queues, pairing, home channels) lives under
    # PRAISONAI_HOME when set, so PRAISONAI_HOME isolates each gateway.
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    assert resolve_state_dir() == tmp_path
    monkeypatch.delenv("PRAISONAI_HOME", raising=False)
    assert resolve_state_dir() == Path.home() / ".praisonai"


def test_concurrent_claims_have_exactly_one_winner(tmp_path):
    ctx = multiprocessing.get_context("spawn")
    n = 8
    start, done, results = ctx.Barrier(n), ctx.Barrier(n), ctx.Queue()
    procs = [ctx.Process(target=_claim, args=(str(tmp_path), start, done, results)) for _ in range(n)]
    for p in procs:
        p.start()
    outcomes = [results.get(timeout=60) for _ in range(n)]
    for p in procs:
        p.join(timeout=60)
    assert sum(outcomes) == 1


def _hold(d, acquired, finish, release):
    lock = state_lock(Path(d))
    acquired.put(lock.acquire_lock("127.0.0.1", 8765))
    finish.wait()
    if release:
        lock.release_lock()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file locks")
@pytest.mark.parametrize("release", [True, False])
def test_live_gateway_of_another_container_is_not_replaced(tmp_path, release):
    """Two containers on one volume: the lock's PID and start time say nothing here."""
    ctx = multiprocessing.get_context("spawn")
    acquired, finish = ctx.Queue(), ctx.Event()
    old = ctx.Process(target=_hold, args=(str(tmp_path), acquired, finish, release))
    old.start()
    assert acquired.get(timeout=60) is True
    lock = state_lock(tmp_path)
    # What a new container sees: its own PID, with the start time of another process.
    seen = f"{os.getpid()}\n0.0.0.0\n8765\n0\n1.0\n"
    lock.lock_file.write_text(seen)

    try:
        assert lock.acquire_lock("127.0.0.1", 8765) is False
        assert lock.lock_file.read_text() == seen
        finish.set()
        old.join(timeout=60)
        assert lock.acquire_lock("127.0.0.1", 8765) is True  # stopped, or just died
        assert state_lock(tmp_path).acquire_lock("127.0.0.1", 8765) is True  # same process
    finally:
        finish.set()
        lock.release_lock()


def test_claim_never_overwrites_existing_lock(tmp_path):
    lock = state_lock(tmp_path)
    _seed_foreign_holder(lock, os.getppid())
    assert lock.acquire_lock("127.0.0.1", 8766) is False
    assert lock.lock_file.read_text().startswith(str(os.getppid()))


def test_failed_startup_releases_both_locks(tmp_path, monkeypatch):
    from praisonai_bot.gateway import server as srv

    monkeypatch.setenv("HOME", str(tmp_path))  # isolate both lock files
    monkeypatch.delenv("PRAISONAI_HOME", raising=False)
    gw = srv.WebSocketGateway.__new__(srv.WebSocketGateway)
    gw._is_running, gw._host, gw._port = False, "127.0.0.1", 0
    gw._pid_lock = gw._state_lock = None

    async def boom():
        raise RuntimeError("bad config")

    gw._start_locked = boom
    monkeypatch.setattr("praisonai_bot.gateway.port_utils.check_port_available", lambda h, p: (True, None))
    with pytest.raises(RuntimeError, match="bad config"):
        asyncio.run(gw.start())
    assert gw._pid_lock is None and gw._state_lock is None
    assert not list((tmp_path / ".praisonai").glob("*.pid"))


def test_start_failure_keeps_state_lock_owned_by_start_with_config(tmp_path, monkeypatch):
    # start_with_config claims the state lock before channels start; if start()
    # then fails, channels are still polling, so start() must not drop it.
    from praisonai_bot.gateway import server as srv

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("PRAISONAI_HOME", raising=False)
    gw = srv.WebSocketGateway.__new__(srv.WebSocketGateway)
    gw._is_running, gw._host, gw._port = False, "127.0.0.1", 0
    gw._pid_lock = gw._state_lock = None
    gw._acquire_state_lock()
    held = gw._state_lock

    async def boom():
        raise RuntimeError("bind error")

    gw._start_locked = boom
    monkeypatch.setattr("praisonai_bot.gateway.port_utils.check_port_available", lambda h, p: (True, None))
    with pytest.raises(RuntimeError, match="bind error"):
        asyncio.run(gw.start())
    assert gw._pid_lock is None
    assert gw._state_lock is held and held.lock_file.exists()
    gw._release_locks()  # start_with_config's finally, after channels stop
    assert gw._state_lock is None and not held.lock_file.exists()


def test_collision_error_no_longer_suggests_bare_port_change():
    msg = format_collision_error("127.0.0.1", 8765, {"pid": 1, "is_running": True})
    assert "Or use a different port" not in msg
    assert "PRAISONAI_HOME=" in msg


def test_lock_of_a_killed_gateway_with_our_pid_is_replaced(tmp_path):
    # In a container the gateway is always PID 1, so a lock left on a volume by a
    # killed one has our PID. Kept as it is, it would report "not running".
    pytest.importorskip("psutil")
    lock = state_lock(tmp_path)
    lock.lock_file.write_text(f"{os.getpid()}\n0.0.0.0\n8765\n0\n1.0\n")
    assert lock.get_lock_info()["is_running"] is False
    assert lock.acquire_lock("127.0.0.1", 9000)
    info = lock.get_lock_info()
    assert info["is_running"] is True and info["port"] == 9000
    assert lock.acquire_lock("127.0.0.1", 9000)  # the same process may claim again


def test_custom_praisonai_home_discovers_live_legacy_pid_lock_and_ignores_stale(tmp_path, monkeypatch):
    """CodeRabbit #34: On read/stop/discovery paths under a custom PRAISONAI_HOME,
    fall back to a live PID lock in legacy ~/.praisonai when none exists in PRAISONAI_HOME."""
    from praisonai_bot.gateway.port_utils import GatewayPIDLock

    fake_home = tmp_path / "home"
    legacy_dir = fake_home / ".praisonai"
    legacy_dir.mkdir(parents=True)
    custom_home = tmp_path / "custom_praisonai"

    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.setenv("PRAISONAI_HOME", str(custom_home))

    # 1. Live PID lock in legacy ~/.praisonai is discovered
    legacy_lock_file = legacy_dir / "gateway-127_0_0_1-8765.pid"
    legacy_lock_file.write_text(f"{os.getppid()}\n127.0.0.1\n8765\n0\n\n")

    lock = GatewayPIDLock(host="127.0.0.1", port=8765)
    info = lock.get_lock_info()
    assert info is not None
    assert info["pid"] == os.getppid()
    assert info["is_running"] is True

    # A custom gateway can start once the legacy process exits. Preserve its
    # lock if the legacy stop command has not finished cleaning up yet.
    lock.lock_file.write_text("new gateway lock")
    lock.release_lock()
    assert not legacy_lock_file.exists()
    assert lock.lock_file.read_text() == "new gateway lock"
    lock.lock_file.unlink()

    # 2. Stale (dead) PID lock in legacy ~/.praisonai is NOT reported as running
    legacy_lock_file.write_text("999999\n127.0.0.1\n8765\n0\n\n")
    lock2 = GatewayPIDLock(host="127.0.0.1", port=8765)
    monkeypatch.setattr(lock2, "_is_process_running", lambda pid: False)
    assert lock2.get_lock_info() is None
    assert legacy_lock_file.exists()

    # 3. Explicit lock_dir never falls back to legacy
    legacy_lock_file.write_text(f"{os.getppid()}\n127.0.0.1\n8765\n0\n\n")
    explicit = GatewayPIDLock(lock_dir=tmp_path / "explicit", host="127.0.0.1", port=8765)
    assert explicit.get_lock_info() is None

