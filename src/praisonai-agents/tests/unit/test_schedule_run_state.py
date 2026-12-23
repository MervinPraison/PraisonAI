"""A run must not undo a remove, pause or edit made while it was in flight."""

import time

import pytest

from praisonaiagents.scheduler.config_store import ConfigYamlScheduleStore
from praisonaiagents.scheduler.loop import ScheduleLoop
from praisonaiagents.scheduler.models import Schedule, ScheduleJob
from praisonaiagents.scheduler.runner import ScheduleRunner
from praisonaiagents.scheduler.store import FileScheduleStore


@pytest.fixture(params=["file", "yaml"])
def open_store(request, tmp_path):
    """Return a factory for store instances sharing one file (gateway + CLI)."""
    if request.param == "file":
        return lambda: FileScheduleStore(store_dir=str(tmp_path))
    return lambda: ConfigYamlScheduleStore(config_path=str(tmp_path / "config.yaml"))


def _job(**kw):
    kw.setdefault("message", "old")
    return ScheduleJob(name="watch", schedule=Schedule(kind="every", every_seconds=1), **kw)


def test_remove_during_run_is_not_undone(open_store):
    store = open_store()
    store.add(_job())
    runner = ScheduleRunner(store)
    job = runner.claim_due_jobs("gw")[0]
    # The running agent cancels its own schedule through the same store.
    assert store.remove_by_name("watch")
    runner.mark_run(job, status="succeeded", result="green")
    runner.complete_run(job.id, "gw")
    assert store.list() == []
    assert open_store().list() == []


def test_pause_and_edit_from_other_instance_survive(open_store):
    store = open_store()
    store.add(_job())
    runner = ScheduleRunner(store)
    job = runner.claim_due_jobs("gw")[0]
    other = open_store()  # e.g. the CLI while the gateway runs the job
    edited = other.get(job.id)
    edited.enabled = False
    edited.message = "new"
    other.update(edited)
    runner.mark_run(job, status="succeeded")
    runner.complete_run(job.id, "gw")
    current = open_store().get(job.id)
    assert current.enabled is False
    assert current.message == "new"
    assert current.run_count == 1
    assert current.last_run_at == job.last_run_at


def test_loop_does_not_resurrect_removed_job(open_store):
    store = open_store()
    store.add(_job())
    fired = []

    def on_trigger(job):
        fired.append(job.id)
        assert open_store().remove(job.id)

    loop = ScheduleLoop(on_trigger=on_trigger, store=store)
    for _ in range(3):
        loop.fire_due()
        time.sleep(1.05)
    assert len(fired) == 1
    assert open_store().list() == []


def test_loop_keeps_failed_one_shot_resumable(open_store):
    store = open_store()
    job = _job(max_runs=1)
    store.add(job)
    loop = ScheduleLoop(on_trigger=lambda j: loop._runner.mark_run(j, status="failed"), store=store)
    loop.fire_due()
    kept = open_store().get(job.id)
    assert kept is not None and kept.enabled is False
    # mark_run reset last_run_at so resuming runs it again; the loop keeps that.
    assert kept.last_run_at is None
    assert kept.run_count == 0


def test_store_without_record_run_state_falls_back_to_update():
    calls = []

    class MinimalStore:
        def list(self):
            return []

        def update(self, job):
            calls.append(job)

        def remove(self, job_id):
            return True

    job = _job()
    ScheduleRunner(MinimalStore()).mark_run(job)
    assert calls == [job]



def test_failed_one_shot_remains_retryable_on_custom_store():
    class CustomStore:
        def __init__(self, job):
            self.jobs = {job.id: job}

        def list(self):
            return list(self.jobs.values())

        def update(self, job):
            self.jobs[job.id] = job

        def remove(self, job_id):
            self.jobs.pop(job_id, None)

    job = ScheduleJob(
        name="once",
        schedule=Schedule(kind="at", at="2020-01-01T00:00:00+00:00"),
        delete_after_run=True,
    )
    store = CustomStore(job)
    runner = ScheduleRunner(store)
    loop = ScheduleLoop(
        store=store,
        on_trigger=lambda due: runner.mark_run(due, status="failed"),
    )
    loop.fire_due()

    current = store.jobs[job.id]
    assert not current.enabled
    assert current.last_run_at is None
