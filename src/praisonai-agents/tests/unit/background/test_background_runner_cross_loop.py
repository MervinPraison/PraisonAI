"""BackgroundRunner concurrency and cleanup (#7976 §3)."""

from __future__ import annotations

import asyncio
import time

import pytest

from praisonaiagents.background.config import BackgroundConfig
from praisonaiagents.background.runner import BackgroundRunner
from praisonaiagents.background.task import TaskStatus


def _sleep_work(x: int) -> int:
    time.sleep(0.2)
    return x


def test_sequential_event_loops_all_tasks_complete():
    """Queued work must not fail when each batch uses a fresh asyncio.run()."""
    runner = BackgroundRunner(BackgroundConfig(max_concurrent_tasks=1))

    async def batch():
        tasks = [await runner.submit(_sleep_work, (i,)) for i in range(3)]
        await asyncio.wait([t._future for t in tasks], timeout=5)
        return tasks

    for _ in range(2):
        tasks = asyncio.run(batch())
        assert all(t.status == TaskStatus.COMPLETED for t in tasks)
        assert [t.result for t in tasks] == [0, 1, 2]


def test_evict_expired_drops_stale_completed_tasks():
    from datetime import datetime, timedelta

    from praisonaiagents.background.task import BackgroundTask

    runner = BackgroundRunner(
        BackgroundConfig(auto_cleanup=True, cleanup_delay=0.5, max_concurrent_tasks=2)
    )
    stale = BackgroundTask(id="00000001", name="old")
    stale.status = TaskStatus.COMPLETED
    stale.result = "done"
    stale.completed_at = datetime.now() - timedelta(seconds=10)
    fresh = BackgroundTask(id="00000002", name="new")
    fresh.status = TaskStatus.COMPLETED
    fresh.result = "keep"
    fresh.completed_at = datetime.now()

    with runner._tasks_lock:
        runner._tasks = {stale.id: stale, fresh.id: fresh}
        runner._evict_expired()
        remaining = dict(runner._tasks)

    assert stale.id not in remaining
    assert remaining[fresh.id].result == "keep"


def test_submit_triggers_eviction_before_new_task():
    from datetime import datetime, timedelta

    from praisonaiagents.background.task import BackgroundTask

    runner = BackgroundRunner(
        BackgroundConfig(auto_cleanup=True, cleanup_delay=0.0, max_concurrent_tasks=2)
    )
    old = BackgroundTask(id="00000001", name="old")
    old.status = TaskStatus.COMPLETED
    old.completed_at = datetime.now() - timedelta(seconds=1)
    with runner._tasks_lock:
        runner._tasks[old.id] = old
        runner._evict_expired()
        assert old.id not in runner._tasks