"""The tools of a job see the job's session id."""

import asyncio

import pytest

from praisonai.jobs.executor import JobExecutor
from praisonai.jobs.models import Job
from praisonai.jobs.store import InMemoryJobStore
from praisonaiagents.tools.injected import current_conversation_id


@pytest.mark.parametrize("fields", [{}, {"recipe_name": "r"}], ids=["agent", "recipe"])
def test_each_job_has_its_own_id(monkeypatch, fields):
    async def agent(self, job, *args):
        await asyncio.sleep(0.01)
        return await asyncio.to_thread(current_conversation_id)

    for name in ("_run_recipe", "_run_praisonai_agents", "_run_legacy_praisonai"):
        monkeypatch.setattr(JobExecutor, name, agent)

    async def main():
        executor = JobExecutor(store=InMemoryJobStore())
        jobs = [Job(prompt="x", **fields), Job(prompt="x", **fields), Job(prompt="x", session_id="mine", **fields)]
        for job in jobs:
            await executor.submit(job)
        await asyncio.gather(*list(executor._running_tasks.values()))
        return jobs, current_conversation_id()

    jobs, outside = asyncio.run(main())
    assert [job.result for job in jobs] == [jobs[0].id, jobs[1].id, "mine"]
    assert len({job.result for job in jobs}) == 3 and outside == ""
