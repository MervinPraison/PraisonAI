import asyncio
from unittest.mock import Mock

import pytest

from praisonai.jobs.executor import JobExecutor
from praisonai.jobs.models import Job, JobStatus
from praisonai.jobs.store import InMemoryJobStore


@pytest.mark.asyncio
@pytest.mark.parametrize("job_timeout, default_timeout, expected_timeout", [(1, 2, 1), (0, 2, 2)])
async def test_timed_out_job_sends_failure_webhook(
    monkeypatch, job_timeout, default_timeout, expected_timeout
):
    async def run_agent(job):
        await asyncio.Event().wait()

    delivery = Mock(return_value=Mock(status_code=200, is_redirect=False))
    monkeypatch.setattr("praisonai.jobs.models.validate_webhook_url", lambda url: url)
    monkeypatch.setattr("praisonaiagents.tools.url_safety.safe_fetch", delivery)
    store = InMemoryJobStore()
    executor = JobExecutor(store, default_timeout=default_timeout)
    monkeypatch.setattr(executor, "_run_agent", run_agent)
    job = Job(prompt="Write a report", timeout=job_timeout, webhook_url="https://example.com/jobs")

    await executor.submit(job)
    await executor._running_tasks[job.id]

    stored = await store.get(job.id)
    assert stored.status == JobStatus.FAILED
    delivery.assert_called_once()
    assert delivery.call_args.args == (job.webhook_url,)
    payload = delivery.call_args.kwargs["json"]
    assert payload["job_id"] == job.id
    assert payload["status"] == "failed"
    assert payload["error"] == f"Job timed out after {expected_timeout}s"
