"""BackgroundRunner concurrency and cleanup (#7976 §3)."""

from __future__ import annotations

import asyncio
import gc
import time
import weakref
from threading import Thread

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
        await runner.wait_all(timeout=5)
        return tasks

    for _ in range(2):
        tasks = asyncio.run(batch())
        assert all(t.status == TaskStatus.COMPLETED for t in tasks)
        assert [t.result for t in tasks] == [0, 1, 2]


@pytest.mark.asyncio
async def test_wait_all_joins_tasks_from_two_live_loops():
    runner = BackgroundRunner(BackgroundConfig(max_concurrent_tasks=2))
    owner = asyncio.get_running_loop()
    release = asyncio.Event()
    waiting = await runner.submit(release.wait)

    async def handoff():
        sender = await runner.submit(owner.call_soon_threadsafe, (release.set,))
        return sender, await runner.wait_all(timeout=5)

    try:
        sender, tasks = await asyncio.to_thread(asyncio.run, handoff())
        assert tasks == [waiting, sender]
        assert waiting.result is True
        assert sender.is_successful
    finally:
        release.set()
        await waiting.wait(timeout=5)


@pytest.mark.asyncio
async def test_wait_all_timeout_cancels_submit_sync_task():
    runner = BackgroundRunner()
    task = runner.submit_sync(asyncio.Event().wait)
    started = asyncio.Event()
    local = await runner.submit(started.set)
    try:
        await runner.wait_all(timeout=0)
        assert task.status == TaskStatus.CANCELLED
        assert local.status == TaskStatus.CANCELLED
        assert not started.is_set()
    finally:
        runner.cancel_task_sync(task.id)


@pytest.mark.asyncio
@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("timeout", [None, 60])
async def test_wait_all_bounds_cleanup_when_a_task_suppresses_cancellation(remote, timeout):
    runner = BackgroundRunner(BackgroundConfig(default_timeout=timeout))
    caller = asyncio.get_running_loop()
    started, cancelled, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def worker():
        caller.call_soon_threadsafe(started.set)
        try:
            await release.wait()
        except asyncio.CancelledError:
            caller.call_soon_threadsafe(cancelled.set)
            await release.wait()

    task = runner.submit_sync(worker) if remote else await runner.submit(worker)
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        tasks = await asyncio.wait_for(runner.wait_all(timeout=0.01), timeout=3)
        assert tasks == [task]
        assert cancelled.is_set()
        assert task.is_running
        await runner.wait_all(timeout=0)
        assert task.is_running
    finally:
        task._future.get_loop().call_soon_threadsafe(release.set)
        await runner.wait_all(timeout=5)


def test_timed_out_waiter_releases_its_loop_before_remote_task_finishes():
    runner = BackgroundRunner()
    release = asyncio.Event()

    async def worker():
        try:
            await release.wait()
        except asyncio.CancelledError:
            await release.wait()

    async def observe():
        await runner.wait_all(timeout=0)
        return weakref.ref(asyncio.get_running_loop())

    task = runner.submit_sync(worker)
    owner = task._future.get_loop()
    try:
        observer = asyncio.run(observe())
        asyncio.run_coroutine_threadsafe(asyncio.sleep(0), owner).result(timeout=5)
        gc.collect()
        assert task.is_running
        assert observer() is None
    finally:
        owner.call_soon_threadsafe(release.set)
        asyncio.run(runner.wait_all(timeout=5))


@pytest.mark.asyncio
async def test_zero_timeout_waiters_both_see_pre_start_cancellation():
    runner = BackgroundRunner()
    started = asyncio.Event()

    async def snapshot():
        task, = await runner.wait_all(timeout=0)
        return task.status

    first = asyncio.create_task(snapshot())
    await runner.submit(started.set)
    second = asyncio.create_task(snapshot())
    assert await asyncio.gather(first, second) == [TaskStatus.CANCELLED] * 2
    assert not started.is_set()


@pytest.mark.parametrize("cancel_waiter", [False, True])
def test_wait_all_drains_live_tasks_when_an_owner_stops(cancel_waiter):
    runner = BackgroundRunner()
    owner = asyncio.new_event_loop()
    thread = Thread(target=owner.run_forever)

    async def batch():
        live = await runner.submit(asyncio.Event().wait)
        waiter = asyncio.create_task(runner.wait_all())
        await asyncio.sleep(0)
        owner.call_soon_threadsafe(owner.stop)
        thread.join(timeout=5)
        assert not thread.is_alive()
        if cancel_waiter:
            waiter.cancel()
        with pytest.raises(asyncio.CancelledError if cancel_waiter else ValueError):
            await asyncio.wait_for(waiter, timeout=2)
        assert live.status == TaskStatus.CANCELLED

    thread.start()
    try:
        submit = runner.submit(asyncio.Event().wait)
        asyncio.run_coroutine_threadsafe(submit, owner).result(timeout=5)
        asyncio.run(batch())
    finally:
        if thread.is_alive():
            owner.call_soon_threadsafe(owner.stop)
            thread.join(timeout=5)
        owner.run_until_complete(runner.cancel_all())
        owner.close()


def test_stopped_owner_does_not_receive_unregistered_waiter_cleanup(monkeypatch):
    runner = BackgroundRunner()
    owner = asyncio.new_event_loop()
    posts = []

    async def submit():
        await runner.submit(asyncio.Event().wait)
        await asyncio.sleep(0)

    try:
        owner.run_until_complete(submit())
        with monkeypatch.context() as patch:
            post = owner.call_soon_threadsafe

            def record(callback, *args, **kwargs):
                posts.append(callback)
                return post(callback, *args, **kwargs)

            patch.setattr(owner, "call_soon_threadsafe", record)
            for _ in range(3):
                with pytest.raises(ValueError, match="event loop stopped"):
                    asyncio.run(runner.wait_all())
        assert posts == []
    finally:
        owner.run_until_complete(runner.cancel_all())
        owner.close()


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
