"""The kanban dispatcher must not run blocking git work on the event loop."""

import asyncio
import itertools
import os
import subprocess
import sys
import threading
import time
import types

import pytest

import praisonai_bot.gateway.kanban_dispatcher as kd
from praisonai_bot.kanban.sqlite_store import SQLiteKanbanStore

GIT_DELAY = 0.5


class _Stub(kd.KanbanDispatcher):
    def _build_execution_command(self, task):
        return ["true"]


@pytest.fixture
def slow_git(tmp_path, monkeypatch):
    """Patch ``run_guarded`` with a synchronous sleep, recording overlap."""
    monkeypatch.setenv("PRAISONAI_KANBAN_DB", str(tmp_path / "kanban.db"))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    state = {"active": 0, "max_active": 0, "calls": [], "threads": set(),
             "slow": lambda cmd: True}
    lock = threading.Lock()

    def fake(cmd, *, timeout=None, cwd=None, **kw):
        with lock:
            state["active"] += 1
            state["max_active"] = max(state["max_active"], state["active"])
            state["calls"].append(" ".join(cmd[:3]))
            state["threads"].add(threading.get_ident())
        try:
            if state["slow"](cmd):
                time.sleep(GIT_DELAY)
            if list(cmd[1:3]) == ["worktree", "add"]:
                os.makedirs(cmd[3], exist_ok=True)
            out = {"rev-parse": "main\n", "rev-list": "0\n"}.get(cmd[1], "")
            return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")
        finally:
            with lock:
                state["active"] -= 1

    monkeypatch.setattr(kd, "run_guarded", fake)
    return state


@pytest.mark.skipif(sys.platform == "win32", reason="uses the POSIX `true` worker")
async def test_dispatch_does_not_block_event_loop(slow_git):
    store = SQLiteKanbanStore()
    store.create_task({"id": "w1", "title": "isolated", "status": "ready",
                       "workspace_kind": "worktree"})
    d = _Stub(max_concurrent=1)
    slow_git["slow"] = lambda cmd: False         # only the threads matter here
    event_loop_thread = threading.get_ident()

    assert await d.dispatch_once() == 1          # spawn: rev-parse + worktree add
    await asyncio.to_thread(d.running_tasks["w1"].wait)
    await d.dispatch_once()                      # completion: commit/merge/cleanup

    assert "git worktree add" in slow_git["calls"]
    assert "git merge --no-ff" in slow_git["calls"]
    assert event_loop_thread not in slow_git["threads"]


async def test_blocking_work_is_serialised(slow_git):
    a, b = _Stub(), _Stub()
    await asyncio.gather(
        a._run_blocking(a._run_git, "status"),
        b._run_blocking(b._run_git, "status"),
    )
    assert slow_git["max_active"] == 1


async def test_cancel_during_worktree_prep_cleans_up(slow_git):
    store = SQLiteKanbanStore()
    store.create_task({"id": "w1", "title": "isolated", "status": "ready",
                       "workspace_kind": "worktree"})
    d = _Stub(max_concurrent=1)
    slow_git["slow"] = lambda cmd: cmd[1:3] == ["worktree", "add"]
    t = asyncio.create_task(d.dispatch_once())
    while "git worktree add" not in slow_git["calls"] and not t.done():
        await asyncio.sleep(0.01)
    assert slow_git["active"] == 1               # inside `git worktree add`
    t.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t

    assert "git worktree remove" in slow_git["calls"]
    assert "git branch -D" in slow_git["calls"]
    assert not d.running_tasks
    assert store.get_task("w1").status == "ready"
    assert all(r.ended_at for r in store.get_runs("w1"))


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups")
async def test_shutdown_terminates_worker_descendants(tmp_path, monkeypatch, is_gone):
    monkeypatch.setenv("PRAISONAI_KANBAN_DB", str(tmp_path / "kanban.db"))
    marker, pid_file = tmp_path / "survived", tmp_path / "pid"

    class _Spawner(kd.KanbanDispatcher):
        def _build_execution_command(self, task):
            # Worker exits on SIGTERM, but its child ignores SIGTERM and
            # would leave a marker if it outlived shutdown.
            return ["sh", "-c",
                    "(trap '' TERM; sleep 1; touch \"$1\") & echo $! > \"$2\"; wait",
                    "sh", str(marker), str(pid_file)]

    class _Task:
        id, board, title, body = "t1", "default", "t1", ""

    d = _Spawner()
    assert await d._spawn_worker(_Task(), store=None)
    deadline = time.monotonic() + 10
    while not (pid_file.exists() and pid_file.read_text().strip()):
        assert time.monotonic() < deadline, "the worker did not start"
        await asyncio.sleep(0.01)
    descendant = int(pid_file.read_text())
    await asyncio.sleep(0.2)                     # let it start ignoring SIGTERM

    # Skip the 30 s graceful window; go straight to force-terminate.
    ticks = itertools.count(step=1000)
    monkeypatch.setattr(kd, "time", types.SimpleNamespace(time=lambda: next(ticks)))
    await d._shutdown()

    # A descendant that no longer exists cannot leave the marker.
    deadline = time.monotonic() + 1.5
    while time.monotonic() < deadline and not is_gone(descendant):
        await asyncio.sleep(0.02)
    assert not marker.exists(), "worker's descendant survived shutdown"
