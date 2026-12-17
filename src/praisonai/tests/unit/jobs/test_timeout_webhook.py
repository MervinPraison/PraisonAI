import asyncio
from contextlib import contextmanager
from threading import Event
from unittest.mock import Mock

import pytest

from praisonai.jobs.executor import JobExecutor
from praisonai.jobs.models import Job, JobStatus
from praisonai.jobs.store import InMemoryJobStore, SqliteJobStore


@pytest.mark.asyncio
async def test_pending_webhook_does_not_hold_execution_slot(monkeypatch):
    delivery_started = asyncio.Event()
    finish_delivery = asyncio.Event()
    store = InMemoryJobStore()
    executor = JobExecutor(store, max_concurrent=1)

    async def run_agent(job):
        if job.webhook_url:
            raise asyncio.TimeoutError
        return "finished"

    async def send_webhook(job):
        delivery_started.set()
        await finish_delivery.wait()

    monkeypatch.setattr("praisonai.jobs.models.validate_webhook_url", lambda url: url)
    monkeypatch.setattr(executor, "_run_agent", run_agent)
    monkeypatch.setattr(executor, "_send_webhook", send_webhook)
    first = await executor.submit(Job(prompt="First", webhook_url="https://example.com/jobs"))
    first_task = executor._running_tasks[first.id]
    try:
        await asyncio.wait_for(delivery_started.wait(), timeout=5)
        second = await executor.submit(Job(prompt="Second"))
        await asyncio.wait_for(executor._running_tasks[second.id], timeout=2)
        assert (await store.get(second.id)).status == JobStatus.SUCCEEDED
    finally:
        finish_delivery.set()
        await first_task


@pytest.mark.asyncio
async def test_sqlite_pending_progress_uses_one_status_snapshot(tmp_path, monkeypatch):
    store = SqliteJobStore(str(tmp_path / "jobs.sqlite"))
    job = Job(prompt="Synthetic job")
    job.start()
    await store.save(job)
    serialized = Event()
    resume_write = Event()
    dump = Job.model_dump_json

    def pause_after_dump(snapshot, *args, **kwargs):
        data = dump(snapshot, *args, **kwargs)
        serialized.set()
        assert resume_write.wait(timeout=5)
        return data

    monkeypatch.setattr(Job, "model_dump_json", pause_after_dump)
    progress = asyncio.create_task(store._save_from(job, JobStatus.RUNNING))
    try:
        assert await asyncio.to_thread(serialized.wait, 5)
        job.fail("timed out")
    finally:
        resume_write.set()
        await progress
    try:
        assert await store._save_from(job, JobStatus.RUNNING)
        assert (await store.get(job.id)).status == JobStatus.FAILED
    finally:
        store._conn.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("job_timeout, default_timeout, expected_timeout", [(1, 2, 1), (0, 2, 2)])
async def test_timed_out_job_sends_failure_webhook(
    monkeypatch, job_timeout, default_timeout, expected_timeout
):
    async def run_agent(job):
        await asyncio.Event().wait()

    response = Mock(status_code=200, is_redirect=False)
    delivery = Mock()
    closed = Mock()

    @contextmanager
    def stream(url, **kwargs):
        delivery(url, **kwargs)
        try:
            yield response
        finally:
            closed()
    monkeypatch.setattr("praisonai.jobs.models.validate_webhook_url", lambda url: url)
    monkeypatch.setattr("praisonaiagents.tools.url_safety.safe_stream", stream)
    store = InMemoryJobStore()
    executor = JobExecutor(store, default_timeout=default_timeout)
    monkeypatch.setattr(executor, "_run_agent", run_agent)
    job = Job(prompt="Write a report", timeout=job_timeout, webhook_url="https://example.com/jobs")

    await executor.submit(job)
    await executor._running_tasks[job.id]

    stored = await store.get(job.id)
    assert stored.status == JobStatus.FAILED
    delivery.assert_called_once()
    response.read.assert_not_called()
    closed.assert_called_once()
    assert delivery.call_args.args == (job.webhook_url,)
    payload = delivery.call_args.kwargs["json"]
    assert payload["job_id"] == job.id
    assert payload["status"] == "failed"
    assert payload["error"] == f"Job timed out after {expected_timeout}s"


@pytest.mark.asyncio
@pytest.mark.parametrize("succeeds", [True, False])
async def test_ordinary_terminal_webhook_keeps_result_or_error(monkeypatch, succeeds):
    payloads = []

    async def run_agent(_job):
        if succeeds:
            return "Finished"
        raise RuntimeError("Execution failed")

    @contextmanager
    def stream(_url, **kwargs):
        payloads.append(kwargs["json"])
        yield Mock(status_code=200, is_redirect=False)

    monkeypatch.setattr("praisonai.jobs.models.validate_webhook_url", lambda url: url)
    monkeypatch.setattr("praisonaiagents.tools.url_safety.safe_stream", stream)
    executor = JobExecutor(InMemoryJobStore())
    monkeypatch.setattr(executor, "_run_agent", run_agent)
    job = await executor.submit(Job(prompt="Synthetic job", webhook_url="https://example.com/jobs"))
    await executor._running_tasks[job.id]

    assert len(payloads) == 1
    payload = payloads[0]
    assert payload["status"] == ("succeeded" if succeeds else "failed")
    assert payload["result"] == ("Finished" if succeeds else None)
    assert payload["error"] == (None if succeeds else "Execution failed")


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout_wins", [True, False])
async def test_sqlite_cancellation_and_timeout_publish_only_the_winner(
    tmp_path, monkeypatch, timeout_wins,
):
    fastapi = pytest.importorskip("fastapi")
    httpx = pytest.importorskip("httpx")
    from praisonai.jobs.router import create_router
    from praisonai.jobs.store import SqliteJobStore

    path = str(tmp_path / "jobs.sqlite")
    execution_store = SqliteJobStore(path)
    api_store = SqliteJobStore(path)
    executor = JobExecutor(execution_store, default_timeout=10)
    api_executor = JobExecutor(api_store)
    agent_started = asyncio.Event()
    fire_timeout = asyncio.Event()
    cancel_read = asyncio.Event()
    resume_cancel = asyncio.Event()
    payloads = []
    api_reads = 0

    async def run_agent(_job):
        agent_started.set()
        await fire_timeout.wait()
        raise asyncio.TimeoutError

    @contextmanager
    def stream(_url, **kwargs):
        payloads.append(kwargs["json"])
        yield Mock(status_code=200, is_redirect=False)

    async def read_for_cancel(job_id):
        nonlocal api_reads
        snapshot = await read(job_id)
        api_reads += 1
        # Let the route's existence check pass, then pause the executor while
        # it holds the actual RUNNING snapshot from its own SQLite connection.
        if timeout_wins and api_reads == 2:
            assert snapshot is not None and snapshot.status == JobStatus.RUNNING
            cancel_read.set()
            await resume_cancel.wait()
        return snapshot

    monkeypatch.setattr("praisonai.jobs.models.validate_webhook_url", lambda url: url)
    monkeypatch.setattr("praisonaiagents.tools.url_safety.safe_stream", stream)
    monkeypatch.setattr(executor, "_run_agent", run_agent)
    read = api_store.get
    monkeypatch.setattr(api_store, "get", read_for_cancel)
    app = fastapi.FastAPI()
    app.include_router(create_router(api_store, api_executor))
    try:
        job = Job(prompt="Synthetic job", timeout=0, webhook_url="https://example.com/jobs")
        await executor.submit(job)
        execution = executor._running_tasks[job.id]
        await asyncio.wait_for(agent_started.wait(), timeout=5)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            path = f"/api/v1/runs/{job.id}"
            if timeout_wins:
                pending = asyncio.create_task(client.post(f"{path}/cancel"))
                try:
                    await asyncio.wait_for(cancel_read.wait(), timeout=5)
                    fire_timeout.set()
                    await execution
                finally:
                    resume_cancel.set()
                response = await pending
                assert response.status_code == 409
                assert [payload["status"] for payload in payloads] == ["failed"]
                assert payloads[0]["error"] == "Job timed out after 10s"
            else:
                response = await client.post(f"{path}/cancel")
                assert response.status_code == 200
                fire_timeout.set()
                await execution
                assert payloads == []

            polled = await client.get(path)
            assert polled.status_code == 200
            assert polled.json()["status"] == ("failed" if timeout_wins else "cancelled")
    finally:
        execution_store._conn.close()
        api_store._conn.close()
