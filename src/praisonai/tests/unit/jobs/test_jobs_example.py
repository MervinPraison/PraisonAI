from pathlib import Path
import runpy
from types import SimpleNamespace

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from praisonai.cli.features.jobs import JobsHandler
from praisonai.jobs.executor import JobExecutor
from praisonai.jobs.models import JobStatus
from praisonai.jobs.server import create_app
from praisonai.jobs.store import InMemoryJobStore


EXAMPLE = Path(__file__).resolve().parents[3] / "examples/python/recipes_jobs/example_jobs.py"


@pytest.mark.parametrize("complete", [True, False], ids=["falsey-result", "polling-limit"])
def test_jobs_example_reports_progress_and_requests_only_terminal_results(
    monkeypatch, capsys, complete
):
    store = InMemoryJobStore()
    executor = JobExecutor(store=store)

    async def submit(job):
        if complete:
            job.status = JobStatus.SUCCEEDED
            job.result = 0
            job.progress_percentage = 100.0
            await store.save(job)
        return job

    monkeypatch.setattr(executor, "submit", submit)
    main = runpy.run_path(str(EXAMPLE))["main"]
    main.__globals__["time"] = SimpleNamespace(sleep=lambda _: None)
    with TestClient(create_app(store=store, executor=executor)) as client:
        monkeypatch.setattr(JobsHandler, "_get_client", lambda _: client)
        main()

    output = capsys.readouterr().out
    percentage = 100.0 if complete else 0.0
    assert f"Progress: {percentage}%" in output
    assert "Error:" not in output
    if complete:
        assert "Result preview: 0" in output
    else:
        assert "Check its status later." in output
        assert "Getting result" not in output
