"""Local Jobs lifecycle coordination with deterministic ordering."""

import asyncio

import pytest

from praisonai.jobs.executor import JobExecutor
from praisonai.jobs.models import Job, JobStatus
from praisonai.jobs.store import InMemoryJobStore, SqliteJobStore


@pytest.fixture(params=["memory", "sqlite"])
def stores(request, tmp_path):
    if request.param == "memory":
        store = InMemoryJobStore()
        yield store, store
    else:
        first, second = (SqliteJobStore(str(tmp_path / "jobs.db")) for _ in range(2))
        try:
            yield first, second
        finally:
            first._conn.close()
            second._conn.close()


@pytest.mark.asyncio
async def test_terminal_winner_rejects_stale_cancellation_and_progress(stores, monkeypatch):
    first, second = stores
    running = Job(prompt="Synthetic job")
    running.start()
    await first.save(running)
    cancel = JobExecutor(second)
    finished = asyncio.Event()
    contender_read = asyncio.Event()
    get = second.get

    async def read(job_id):
        current = await get(job_id)
        contender_read.set()
        await finished.wait()
        return current

    monkeypatch.setattr(second, "get", read)
    contender = asyncio.create_task(cancel.cancel(running.id))
    await asyncio.wait_for(contender_read.wait(), timeout=5)
    outcome = running.model_copy()
    outcome.fail("Synthetic timeout")
    assert await first._save_from(outcome, JobStatus.RUNNING)
    finished.set()
    assert await contender is False
    assert not await first._save_from(running, JobStatus.RUNNING)
    assert (await get(running.id)).status == JobStatus.FAILED


@pytest.mark.asyncio
async def test_cancelled_job_cannot_start_after_waiting_for_capacity(stores, monkeypatch):
    first, second = stores
    executor = JobExecutor(first, max_concurrent=1)
    semaphore = executor._get_semaphore()
    await semaphore.acquire()
    queued = asyncio.Event()
    attempts = []
    save_from = first._save_from

    async def save(job, *states, create=False):
        saved = await save_from(job, *states, create=create)
        if create:
            queued.set()
        return saved

    async def run_agent(job):
        attempts.append(job.id)

    monkeypatch.setattr(first, "_save_from", save)
    monkeypatch.setattr(executor, "_run_agent", run_agent)
    job = await executor.submit(Job(prompt="Synthetic job"))
    task = executor._running_tasks[job.id]
    await asyncio.wait_for(queued.wait(), timeout=5)
    assert await JobExecutor(second).cancel(job.id)
    semaphore.release()
    await task
    assert attempts == []
    assert (await second.get(job.id)).status == JobStatus.CANCELLED


@pytest.mark.asyncio
async def test_cancel_winner_is_preserved_when_another_executor_finishes(stores, monkeypatch):
    first, second = stores
    executor = JobExecutor(first)
    started = asyncio.Event()
    completed = asyncio.Event()
    notifications = []

    async def run_agent(job):
        started.set()
        await completed.wait()
        await executor._publish_progress(job)
        return "Finished after cancellation"

    monkeypatch.setattr(executor, "_run_agent", run_agent)
    job = await executor.submit(Job(prompt="Synthetic job"))
    executor.register_progress_callback(job.id, lambda update: notifications.append(update.status))
    task = executor._running_tasks[job.id]
    await asyncio.wait_for(started.wait(), timeout=5)
    assert await JobExecutor(second).cancel(job.id)
    completed.set()
    await task
    assert notifications == [JobStatus.RUNNING]
    assert (await second.get(job.id)).status == JobStatus.CANCELLED


@pytest.mark.asyncio
async def test_custom_store_uses_its_public_get_and_save_contract(monkeypatch):
    class CustomStore(InMemoryJobStore):
        def __init__(self):
            super().__init__()
            self.saved = []

        async def save(self, job):
            self.saved.append(job.status)
            await super().save(job)

    store = CustomStore()
    executor = JobExecutor(store)

    async def run_agent(job):
        return "Success"

    monkeypatch.setattr(executor, "_run_agent", run_agent)
    job = await executor.submit(Job(prompt="Synthetic job"))
    await executor._running_tasks[job.id]
    assert store.saved == [JobStatus.QUEUED, JobStatus.RUNNING, JobStatus.SUCCEEDED]


@pytest.mark.asyncio
async def test_sqlite_moves_owner_only_when_execution_starts(tmp_path, monkeypatch):
    store = SqliteJobStore(str(tmp_path / "jobs.db"))
    job = Job(prompt="Synthetic job")

    def owner():
        return store._conn.execute("SELECT owner FROM jobs WHERE id = ?", (job.id,)).fetchone()[0]

    try:
        monkeypatch.setattr("praisonai.jobs.store._owner_id", lambda: "submitter")
        await store.save(job)
        assert owner() == "submitter"

        monkeypatch.setattr("praisonai.jobs.store._owner_id", lambda: "executor")
        job.start()
        assert await store._save_from(job, JobStatus.QUEUED)
        assert owner() == "executor"

        monkeypatch.setattr("praisonai.jobs.store._owner_id", lambda: "other-worker")
        job.update_progress(percentage=20)
        assert await store._save_from(job, JobStatus.RUNNING)
        assert owner() == "executor"
        job.cancel()
        assert await store._save_from(job, JobStatus.QUEUED, JobStatus.RUNNING)
        assert owner() == "executor"
    finally:
        store._conn.close()
