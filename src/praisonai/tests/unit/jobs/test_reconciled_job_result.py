"""A job failed by restart reconciliation must still report its result."""

import asyncio
import sqlite3
from datetime import datetime, timezone

import pytest

from praisonai.jobs.models import Job, JobStatus
from praisonai.jobs.store import SqliteJobStore


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


def _insert_orphaned_running_job(db: str) -> Job:
    job = Job(prompt="long task", status=JobStatus.RUNNING)
    job.started_at = datetime.now(timezone.utc)
    conn = sqlite3.connect(db)
    try:
        conn.execute(
            "INSERT INTO jobs (id, status, data, owner) VALUES (?, ?, ?, ?)",
            (job.id, job.status.value, job.model_dump_json(), None),
        )
        conn.commit()
    finally:
        conn.close()
    return job


def test_reconciled_running_job_has_a_result_after_restart(tmp_path):
    db = str(tmp_path / "jobs.db")
    SqliteJobStore(db)  # create the schema
    job = _insert_orphaned_running_job(db)

    store = SqliteJobStore(db)  # "restart": the running job is reconciled
    reconciled = asyncio.run(store.get(job.id))

    assert reconciled.status == JobStatus.FAILED
    assert reconciled.completed_at.tzinfo is not None
    response = reconciled.to_result_response()
    assert response.error == "Interrupted by service restart"
    assert response.duration_seconds >= 0


def test_result_endpoint_for_reconciled_job(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from praisonai.jobs.executor import JobExecutor
    from praisonai.jobs.server import create_app

    db = str(tmp_path / "jobs.db")
    SqliteJobStore(db)
    job = _insert_orphaned_running_job(db)

    store = SqliteJobStore(db)
    executor = JobExecutor(store=store, max_concurrent=1)
    app = create_app(store=store, executor=executor)
    with TestClient(app, base_url="http://127.0.0.1:8005") as client:
        response = client.get(f"/api/v1/runs/{job.id}/result")

    assert response.status_code == 200
    assert response.json()["status"] == "failed"
