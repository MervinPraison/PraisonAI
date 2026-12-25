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


def test_loop_does_not_resurrect_removed_job(open_store, monkeypatch):
    clock = [time.time()]
    monkeypatch.setattr("praisonaiagents.scheduler.runner.time.time", lambda: clock[0])
    store = open_store()
    store.add(_job())
    fired = []

    def on_trigger(job):
        fired.append(job.id)
        assert open_store().remove(job.id)

    loop = ScheduleLoop(on_trigger=on_trigger, store=store)
    for _ in range(3):
        loop.fire_due()
        clock[0] += 1.05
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


def test_success_preserves_an_edited_run_limit(open_store):
    store = open_store()
    store.add(_job(max_runs=1))
    runner = ScheduleRunner(store)
    running = runner.claim_due_jobs("worker")[0]
    other = open_store()
    edited = other.get(running.id)
    edited.max_runs = 3
    other.update(edited)

    runner.mark_run(running)
    runner.complete_run(running.id, "worker")

    current = open_store().get(running.id)
    assert current.max_runs == 3
    assert current.run_count == 1
    assert not current._retiring


def test_same_store_retime_keeps_one_shot_waiting(open_store):
    store = open_store()
    store.add(_job(delete_after_run=True))
    runner = ScheduleRunner(store)
    running = runner.claim_due_jobs("worker")[0]
    edited = store.get_by_name(running.name)
    edited.schedule = Schedule(kind="at", at="2050-01-01T00:00:00+00:00")
    edited.last_run_at = None
    store.update(edited)

    runner.mark_run(running)
    runner.complete_run(running.id, "worker")
    assert runner.claim_due_jobs("worker") == []

    current = open_store().get(running.id)
    assert current.schedule == edited.schedule
    assert current.last_run_at is None
    assert current.run_count == 0


def test_older_retirement_preserves_a_reclaimed_run(open_store):
    first = open_store()
    first.add(_job(max_runs=1))
    now = time.time()
    original = first.claim_due(now, "first", lease_seconds=1)[0]
    second = open_store()
    newest = second.claim_due(now + 2, "second", lease_seconds=10)[0]

    runner = ScheduleRunner(first)
    runner.mark_run(original)
    runner.complete_run(original.id, "first")

    current = open_store().get(newest.id)
    assert current._lease_owner == "second"
    assert current._lease_until == newest._lease_until
    assert current.run_count == newest.run_count

    ScheduleRunner(second).mark_run(newest)
    assert open_store().get(newest.id) is None


def test_old_completion_does_not_release_a_new_claim_by_same_owner(open_store):
    first = open_store()
    first.add(_job())
    now = time.time()
    old = first.claim_due(now, "worker", lease_seconds=1)[0]
    second = open_store()
    new = second.claim_due(now + 2, "worker", lease_seconds=10)[0]

    runner = ScheduleRunner(first)
    runner.mark_run(old)
    runner.complete_claim(old, "worker")

    current = open_store().get(new.id)
    assert current._lease_until == new._lease_until
    assert current.run_count == 2

    ScheduleRunner(second).complete_claim(new, "worker")
    assert open_store().get(new.id)._lease_owner is None


def test_loop_accepts_slotted_jobs_from_custom_store():
    class Job:
        __slots__ = ("last_run_at",)
        id = "custom"
        name = "custom"

        def __init__(self):
            self.last_run_at = None

    class Store:
        def claim_due(self, now, owner, lease_seconds):
            return [job]

        def update(self, due):
            assert due is job

    job = Job()
    callbacks = []
    ScheduleLoop(on_trigger=callbacks.append, store=Store()).fire_due()

    assert callbacks == [job]
    assert job.last_run_at is not None



def test_editor_snapshot_cannot_restore_an_older_reservation(open_store):
    first = open_store()
    first.add(_job())
    now = time.time()
    old = first.claim_due(now, "first", lease_seconds=1)[0]
    editor = open_store()
    edited = editor.get(old.id)
    second = open_store()
    newest = second.claim_due(now + 2, "second", lease_seconds=10)[0]

    edited.message = "new reminder"
    editor.update(edited)
    ScheduleRunner(first).mark_run(old)

    current = open_store().get(old.id)
    assert current.message == "new reminder"
    assert current._lease_until == newest._lease_until
    assert current.run_count == newest.run_count


def test_completed_old_claim_does_not_block_recovery_of_a_newer_one(open_store):
    original_store = open_store()
    original_store.add(_job(max_runs=1))
    now = time.time()
    original = original_store.claim_due(now, "worker", lease_seconds=1)[0]
    retry_store = open_store()
    retry_store.claim_due(now + 2, "worker", lease_seconds=1)

    ScheduleRunner(original_store).complete_claim(original, "worker")
    assert original_store.claim_due(now + 4, "worker") == []

    assert open_store().get(original.id) is None


def test_run_limit_edit_preserves_quota_hold_with_same_timing(open_store):
    store = open_store()
    store.add(_job(max_runs=1))
    runner = ScheduleRunner(store)
    original = runner.claim_due_jobs("worker")[0]
    other = open_store()
    edited = other.get(original.id)
    edited.max_runs = 3
    other.update(edited)
    original.hold_until = time.time() + 60

    runner.mark_run(original, status="failed")
    runner.complete_claim(original, "worker")

    current = open_store().get(original.id)
    assert current.max_runs == 3
    assert current.enabled
    assert current.hold_until == original.hold_until
