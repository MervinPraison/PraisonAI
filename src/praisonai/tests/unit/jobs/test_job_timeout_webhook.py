"""A job that times out is a failed job, so its webhook is sent too."""

import asyncio

from praisonai.jobs.executor import JobExecutor
from praisonai.jobs.models import Job, JobStatus
from praisonai.jobs.store import InMemoryJobStore


def test_timed_out_job_sends_its_webhook(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    sent = []

    async def run_agent(self, job):
        await asyncio.Event().wait()  # never finishes

    async def send_webhook(self, job):
        sent.append((job.status, job.error))

    monkeypatch.setattr(JobExecutor, "_run_agent", run_agent)
    monkeypatch.setattr(JobExecutor, "_send_webhook", send_webhook)
    job = Job(prompt="x", timeout=1)
    job.webhook_url = "https://example.com/hook"  # set after validation: no DNS lookup

    asyncio.run(JobExecutor(store=InMemoryJobStore())._execute_job(job))

    assert job.status == JobStatus.FAILED
    assert sent == [(JobStatus.FAILED, "Job timed out after 1s")]
