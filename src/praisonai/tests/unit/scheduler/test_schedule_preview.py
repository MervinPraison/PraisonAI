import json
import pytest
from datetime import datetime, timezone

from typer.testing import CliRunner

from praisonaiagents.scheduler.due import preview_fire_times
from praisonaiagents.scheduler.models import Schedule, ScheduleJob


def test_naive_until_uses_config_zone_for_preview_claim_and_completion(tmp_path, monkeypatch):
    import yaml
    from praisonaiagents.scheduler.config_store import ConfigYamlScheduleStore
    from praisonaiagents.scheduler.runner import ScheduleRunner

    monkeypatch.setenv("PRAISONAI_SCHEDULE_TIMEZONE", "Asia/Singapore")
    start = datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp()
    now = start + 2 * 3600
    monkeypatch.setattr("time.time", lambda: now)
    job = ScheduleJob(id="hourly", name="hourly", last_run_at=start,
                      schedule=Schedule(kind="every", every_seconds=3600),
                      until="2026-01-01T10:00:00")
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"scheduler": {"timezone": "UTC"},
                                      "schedules": {job.id: job.to_dict()}}))
    store = ConfigYamlScheduleStore(config_path=str(config))
    assert preview_fire_times(job, now, 10, "UTC") == [start + hour * 3600 for hour in range(2, 10)]
    claimed, = store.claim_due(now, "worker")
    assert not claimed._retiring
    runner = ScheduleRunner(store)
    runner.mark_run(claimed)
    runner.complete_run(job.id, "worker")
    assert store.get(job.id) is not None
    assert store.claim_due(start + 10 * 3600, "worker") == []
    assert store.get(job.id) is None


@pytest.mark.parametrize("status", ["succeeded", "failed"])
def test_completion_preserves_edited_deadline_and_state_after_release(tmp_path, monkeypatch, status):
    import yaml
    from praisonaiagents.scheduler.config_store import ConfigYamlScheduleStore
    from praisonaiagents.scheduler.runner import ScheduleRunner

    start = datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp()
    monkeypatch.setenv("PRAISONAI_SCHEDULE_TIMEZONE", "UTC")
    job = ScheduleJob(name="hourly", schedule=Schedule(kind="every", every_seconds=3600),
                      last_run_at=start, until="2026-01-01T10:00:00")
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"scheduler": {"timezone": "Asia/Singapore"},
                                      "schedules": {job.id: job.to_dict()}}))
    store = ConfigYamlScheduleStore(config_path=str(config))
    claimed, = store.claim_due(start + 3600, "worker")
    editor = ConfigYamlScheduleStore(config_path=str(config))
    edited = editor.get(job.id)
    edited.schedule.tz = "UTC"
    editor.update(edited)
    editor.set_state(job.id, {"cursor": 17})

    # BotOS releases the lease before marking the run.
    runner = ScheduleRunner(store)
    runner.complete_run(job.id, "worker")
    claimed._lease_owner = None
    claimed._lease_until = 0.0
    monkeypatch.setattr("time.time", lambda: start + 7200)
    runner.mark_run(claimed, status=status)
    current = ConfigYamlScheduleStore(config_path=str(config))
    assert current.get(job.id).schedule.tz == "UTC"
    assert current.get(job.id).enabled
    assert current.get(job.id).run_count == 1
    assert current.get_state(job.id) == {"cursor": 17}


def test_late_completion_cannot_delete_a_reclaimed_final_run(tmp_path):
    from praisonaiagents.scheduler.config_store import ConfigYamlScheduleStore
    from praisonaiagents.scheduler.runner import ScheduleRunner

    path = str(tmp_path / "config.yaml")
    first = ConfigYamlScheduleStore(config_path=path)
    job = ScheduleJob(name="once", schedule=Schedule(kind="every", every_seconds=60),
                      max_runs=1, last_run_at=100)
    first.add(job)
    original, = first.claim_due(160, "first", lease_seconds=1)
    second = ConfigYamlScheduleStore(config_path=path)
    retry, = second.claim_due(165, "second")
    second.set_state(job.id, {"cursor": 2})
    ScheduleRunner(first).mark_run(original)
    current = ConfigYamlScheduleStore(config_path=path)
    assert current.get(job.id)._lease_owner == "second"
    assert current.get(job.id).to_dict() == retry.to_dict()
    assert current.get_state(job.id) == {"cursor": 2}
    ScheduleRunner(second).mark_run(retry)
    current = ConfigYamlScheduleStore(config_path=path)
    assert current.get(job.id) is None
    assert current.get_state(job.id) == {}


@pytest.mark.parametrize("status", ["succeeded", "failed", "callback_only"])
def test_loop_completion_preserves_successor_claim(tmp_path, monkeypatch, status):
    from praisonaiagents.scheduler.config_store import ConfigYamlScheduleStore
    from praisonaiagents.scheduler.loop import ScheduleLoop
    from praisonaiagents.scheduler.runner import ScheduleRunner

    path = str(tmp_path / "config.yaml")
    first = ConfigYamlScheduleStore(config_path=path)
    job = ScheduleJob(name="repeat", schedule=Schedule(kind="every", every_seconds=3600, tz="UTC"),
                      last_run_at=0, until="1970-01-01T03:00:00")
    first.add(job)
    second = ConfigYamlScheduleStore(config_path=path)
    monkeypatch.setattr("time.time", lambda: 3600)

    def trigger(original):
        second.claim_due(7200, "next", lease_seconds=7200)
        second.set_state(job.id, {"cursor": 2})
        monkeypatch.setattr("time.time", lambda: 10800)
        if status != "callback_only":
            ScheduleRunner(first).mark_run(original, status=status)

    ScheduleLoop(trigger, store=first).fire_due()
    current = ConfigYamlScheduleStore(config_path=path)
    assert current.claim_due(10801, "third") == []
    saved = current.get(job.id)
    assert saved._lease_owner == "next"
    assert saved.enabled and saved.run_count == 2 and saved.last_run_at == 7200
    assert current.get_state(job.id) == {"cursor": 2}


def test_message_edit_during_final_claim_does_not_reopen_it(tmp_path):
    from praisonaiagents.scheduler.config_store import ConfigYamlScheduleStore
    from praisonaiagents.scheduler.runner import ScheduleRunner

    path = str(tmp_path / "config.yaml")
    store = ConfigYamlScheduleStore(path)
    job = ScheduleJob(name="final", schedule=Schedule(kind="every", every_seconds=60),
                      last_run_at=100, max_runs=1)
    store.add(job)
    editor = ConfigYamlScheduleStore(path)
    stale = editor.get(job.id)
    claimed, = store.claim_due(160, "worker")
    stale.message = "edited"
    editor.update(stale)
    ScheduleRunner(store).mark_run(claimed)
    store.complete(job.id, "worker")
    assert ConfigYamlScheduleStore(path).get(job.id) is None


def test_cadence_edit_resets_clock_during_claim(tmp_path):
    from praisonaiagents.scheduler.config_store import ConfigYamlScheduleStore
    from praisonaiagents.scheduler.runner import ScheduleRunner

    path = str(tmp_path / "config.yaml")
    store = ConfigYamlScheduleStore(path)
    job = ScheduleJob(name="hourly", schedule=Schedule(kind="every", every_seconds=60),
                      last_run_at=100)
    store.add(job)
    editor = ConfigYamlScheduleStore(path)
    stale = editor.get(job.id)
    claimed, = store.claim_due(160, "worker")
    stale.schedule = Schedule(kind="every", every_seconds=3600)
    stale.last_run_at = None
    editor.update(stale)
    ScheduleRunner(store).mark_run(claimed)
    store.complete(job.id, "worker")
    current = ConfigYamlScheduleStore(path).get(job.id)
    assert current.schedule.every_seconds == 3600
    assert current.last_run_at is None and current.run_count == 1


@pytest.mark.parametrize("bounds", [
    {"delete_after_run": True},
    {"max_runs": 3, "run_count": 2},
])
def test_rescheduling_a_final_claim_preserves_the_replacement(tmp_path, bounds):
    from praisonaiagents.scheduler.config_store import ConfigYamlScheduleStore
    from praisonaiagents.scheduler.runner import ScheduleRunner

    path = str(tmp_path / "config.yaml")
    store = ConfigYamlScheduleStore(path)
    job = ScheduleJob(name="report", schedule=Schedule(kind="every", every_seconds=60),
                      last_run_at=100, **bounds)
    store.add(job)
    store.set_state(job.id, {"cursor": 42})
    editor = ConfigYamlScheduleStore(path)
    stale = editor.get(job.id)
    claimed, = store.claim_due(160, "worker")
    stale.schedule = Schedule(kind="at", at="1970-01-01T00:10:00+00:00")
    stale.last_run_at = None
    editor.update(stale)
    ScheduleRunner(store).mark_run(claimed)
    store.complete(job.id, "worker")

    poller = ConfigYamlScheduleStore(path)
    assert poller.claim_due(599, "next") == []
    assert poller.get_state(job.id) == {"cursor": 42}
    replacement, = poller.claim_due(600, "next")
    assert replacement.id == job.id
    assert replacement.run_count == claimed.run_count
    ScheduleRunner(poller).mark_run(replacement)
    assert ConfigYamlScheduleStore(path).get(job.id) is None


def test_callback_changes_merge_with_concurrent_edit(tmp_path, monkeypatch):
    from praisonaiagents.scheduler.config_store import ConfigYamlScheduleStore
    from praisonaiagents.scheduler.loop import ScheduleLoop

    path = str(tmp_path / "config.yaml")
    store = ConfigYamlScheduleStore(path)
    job = ScheduleJob(name="active", schedule=Schedule(kind="every", every_seconds=60), last_run_at=100)
    store.add(job)
    monkeypatch.setattr("time.time", lambda: 160)

    def trigger(claimed):
        editor = ConfigYamlScheduleStore(path)
        edited = editor.get(job.id)
        edited.message = "new message"
        editor.update(edited)
        claimed.enabled = False
        claimed.run_count = 42
        claimed.name = "paused"
        claimed.message = "callback message"

    ScheduleLoop(trigger, store=store).fire_due()
    saved = ConfigYamlScheduleStore(path).get(job.id)
    assert not saved.enabled and saved.name == "paused"
    assert saved.run_count == 1
    assert saved.message == "new message"
    assert store.claim_due(220, "next") == []


def test_failed_final_run_survives_transient_completion_write_error(tmp_path, monkeypatch):
    from praisonaiagents.scheduler.config_store import ConfigYamlScheduleStore
    from praisonaiagents.scheduler.loop import ScheduleLoop
    from praisonaiagents.scheduler.runner import ScheduleRunner

    path = str(tmp_path / "config.yaml")
    store = ConfigYamlScheduleStore(path)
    job = ScheduleJob(name="once", schedule=Schedule(kind="every", every_seconds=60),
                      last_run_at=100, max_runs=1)
    store.add(job)
    store.set_state(job.id, {"cursor": 42})
    monkeypatch.setattr("time.time", lambda: 160)

    def trigger(claimed):
        with monkeypatch.context() as m:
            m.setattr(store, "_save", lambda: False)
            ScheduleRunner(store).mark_run(claimed, status="failed")

    ScheduleLoop(trigger, store=store).fire_due()
    current = ConfigYamlScheduleStore(path)
    assert current.claim_due(220, "next") == []
    saved = current.get(job.id)
    assert saved is not None and not saved.enabled and saved.run_count == 0
    assert saved._lease_owner is None
    assert current.get_state(job.id) == {"cursor": 42}


def test_persistent_completion_error_leaves_lease_for_recovery(tmp_path, monkeypatch):
    from praisonaiagents.scheduler.config_store import ConfigYamlScheduleStore
    from praisonaiagents.scheduler.runner import ScheduleRunner

    path = str(tmp_path / "config.yaml")
    store = ConfigYamlScheduleStore(path)
    job = ScheduleJob(name="once", schedule=Schedule(kind="every", every_seconds=60),
                      last_run_at=100, max_runs=1)
    store.add(job)
    claimed, = store.claim_due(160, "worker", lease_seconds=300)
    monkeypatch.setattr(store, "_save", lambda: False)
    ScheduleRunner(store).mark_run(claimed, status="failed")
    with pytest.raises(OSError, match="save completion"):
        store.complete(job.id, "worker")
    current = ConfigYamlScheduleStore(path)
    assert current.claim_due(220, "next") == []
    assert current.get(job.id)._lease_owner == "worker"
    retry, = current.claim_due(461, "next")
    assert retry.id == job.id


def test_timezone_edit_preserves_final_interval(tmp_path):
    from praisonaiagents.scheduler.config_store import ConfigYamlScheduleStore

    path = str(tmp_path / "config.yaml")
    store = ConfigYamlScheduleStore(path)
    job = ScheduleJob(name="final", schedule=Schedule(kind="every", every_seconds=60),
                      max_runs=1, last_run_at=100)
    store.add(job)
    store.claim_due(160, "worker")
    job.schedule.tz = "Asia/Singapore"
    job.last_run_at = None
    store.update(job)
    store.complete(job.id, "worker")
    assert store.claim_due(220, "next") == []
    assert store.get(job.id) is None


@pytest.mark.parametrize("retry", ["poll", "complete"])
def test_completion_survives_two_write_failures(tmp_path, monkeypatch, retry):
    from praisonaiagents.scheduler.config_store import ConfigYamlScheduleStore
    from praisonaiagents.scheduler.runner import ScheduleRunner

    path = str(tmp_path / "config.yaml")
    store = ConfigYamlScheduleStore(path)
    job = ScheduleJob(name="final", schedule=Schedule(kind="every", every_seconds=60),
                      max_runs=1, last_run_at=100)
    store.add(job)
    claimed, = store.claim_due(160, "worker")
    with monkeypatch.context() as m:
        m.setattr(store, "_save", lambda: False)
        ScheduleRunner(store).mark_run(claimed, status="failed")
        with pytest.raises(OSError):
            store.complete(job.id, "worker")
    if retry == "complete":
        store.complete(job.id, "worker")
    assert store.claim_due(220, "worker") == []
    saved = ConfigYamlScheduleStore(path).get(job.id)
    assert not saved.enabled and saved.run_count == 0 and saved._lease_owner is None


def test_reload_preserves_inflight_cooldown(tmp_path):
    from praisonaiagents.scheduler.config_store import ConfigYamlScheduleStore
    from praisonaiagents.scheduler.runner import ScheduleRunner

    path = str(tmp_path / "config.yaml")
    store = ConfigYamlScheduleStore(path)
    job = ScheduleJob(name="active", schedule=Schedule(kind="every", every_seconds=60),
                      last_run_at=100, created_at=1)
    store.add(job)
    claimed, = store.claim_due(160, "worker")
    store.update(ScheduleJob(id=job.id, name=job.name, schedule=job.schedule, created_at=200))
    claimed.hold_until = 999
    ScheduleRunner(store).mark_run(claimed, status="failed")
    assert ConfigYamlScheduleStore(path).get(job.id).hold_until == 999


def test_json_late_run_preserves_successor(tmp_path):
    from praisonaiagents.scheduler.store import FileScheduleStore
    from praisonaiagents.scheduler.runner import ScheduleRunner

    store = FileScheduleStore(str(tmp_path))
    job = ScheduleJob(name="active", schedule=Schedule(kind="every", every_seconds=60),
                      last_run_at=100)
    store.add(job)
    claimed, = store.claim_due(160, "a", lease_seconds=30)
    other = FileScheduleStore(str(tmp_path))
    other.claim_due(220, "b")
    runner = ScheduleRunner(store)
    runner.mark_run(claimed)
    runner.complete_run(job.id, "a")
    saved = FileScheduleStore(str(tmp_path)).get(job.id)
    assert saved._lease_owner == "b" and saved.last_run_at == 220 and saved.run_count == 2


@pytest.mark.parametrize("backend", ["json", "yaml"])
def test_poll_isolates_failed_completion_until_storage_recovers(tmp_path, monkeypatch, backend):
    from praisonaiagents.scheduler.config_store import ConfigYamlScheduleStore
    from praisonaiagents.scheduler.runner import ScheduleRunner
    from praisonaiagents.scheduler.store import FileScheduleStore

    store = (FileScheduleStore(str(tmp_path)) if backend == "json"
             else ConfigYamlScheduleStore(str(tmp_path / "config.yaml")))
    schedule = Schedule(kind="every", every_seconds=60)
    store.add(ScheduleJob(id="final", name="final", schedule=schedule, last_run_at=100, max_runs=1))
    store.add(ScheduleJob(id="other", name="other", schedule=schedule, last_run_at=160))
    claimed, = store.claim_due(160, "worker", lease_seconds=30)
    save = store._save
    with monkeypatch.context() as m:
        # Only the completion write fails. Other reservations can still persist.
        m.setattr(store, "_save", lambda: store.get("final").enabled and save())
        ScheduleRunner(store).mark_run(claimed, status="failed")
        with pytest.raises(OSError):
            store.complete("final", "worker")
        other, = store.claim_due(220, "next")
        assert other.id == "other"
        assert store.get("final")._lease_owner == "worker"
    assert store.claim_due(221, "next") == []
    saved = store.get("final")
    assert not saved.enabled and saved.run_count == 0 and saved._lease_owner is None


def test_json_edit_keeps_failed_final_run_paused(tmp_path):
    from praisonaiagents.scheduler.runner import ScheduleRunner
    from praisonaiagents.scheduler.store import FileScheduleStore

    store = FileScheduleStore(str(tmp_path))
    store.add(ScheduleJob(id="final", name="final", schedule=Schedule(kind="every", every_seconds=60),
                          last_run_at=100, max_runs=1))
    editor = FileScheduleStore(str(tmp_path))
    stale = editor.get("final")
    claimed, = store.claim_due(160, "worker")
    stale.message = "edited"
    editor.update(stale)
    ScheduleRunner(store).mark_run(claimed, status="failed")
    store.complete("final", "worker")
    saved = FileScheduleStore(str(tmp_path)).get("final")
    assert saved.message == "edited" and not saved.enabled
    assert saved.run_count == 0 and saved.last_run_at is None
    assert store.claim_due(220, "next") == []


def test_preview_respects_bounds_and_does_not_mutate():
    job = ScheduleJob(schedule=Schedule(kind="every", every_seconds=60),
                      last_run_at=100, max_runs=3, run_count=1, hold_until=180)
    before = job.to_dict()
    assert preview_fire_times(job, 150, 5) == [180, 240]
    assert job.to_dict() == before


def test_cron_and_one_shot_preview():
    start = datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp()
    cron = ScheduleJob(schedule=Schedule(kind="cron", cron_expr="0 9 * * *", tz="UTC"), created_at=start)
    assert preview_fire_times(cron, start, 2) == [start + 9 * 3600, start + 33 * 3600]
    once = ScheduleJob(schedule=Schedule(kind="at", at="2026-01-01T10:00:00+00:00"))
    assert preview_fire_times(once, start, 5) == [start + 10 * 3600]

    local = ScheduleJob(schedule=Schedule(kind="at", at="2026-01-01T10:00:00"))
    assert preview_fire_times(local, start, 5, "Asia/Singapore") == [start + 2 * 3600]


def test_cli_preview_paused_job_is_read_only(monkeypatch):
    from praisonai.cli.commands import schedule

    monkeypatch.delenv("PRAISONAI_SCHEDULE_TIMEZONE", raising=False)
    job = ScheduleJob(name="example", enabled=False,
                      schedule=Schedule(kind="every", every_seconds=60), last_run_at=100)
    before = job.to_dict()
    class Store:
        _default_timezone = None
        def get(self, _):
            return job
        def get_by_name(self, _):
            return None
    monkeypatch.setattr("praisonaiagents.scheduler.config_store.ConfigYamlScheduleStore", Store)
    monkeypatch.setattr("time.time", lambda: 120)
    result = CliRunner().invoke(schedule.app, ["preview", "example", "--count", "2", "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["enabled"] is False
    assert payload["timezone"] == "UTC"
    assert payload["estimated_runs"] == ["1970-01-01T00:02:40+00:00", "1970-01-01T00:03:40+00:00"]
    assert job.to_dict() == before


def test_cli_reads_config_timezone_without_writing(tmp_path, monkeypatch):
    from praisonai.cli.commands.schedule import app
    import yaml

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.delenv("PRAISONAI_SCHEDULE_TIMEZONE", raising=False)
    monkeypatch.setattr("time.time", lambda: 1767225600)
    job = ScheduleJob(id="sample", name="sample", enabled=False,
                      schedule=Schedule(kind="at", at="2026-01-01T10:00:00"))
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"scheduler": {"timezone": "Asia/Singapore"},
                                      "schedules": {job.id: job.to_dict()}}))
    before = config.read_bytes()
    result = CliRunner().invoke(app, ["preview", "sample", "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["timezone"] == "Asia/Singapore"
    assert payload["estimated_runs"] == ["2026-01-01T10:00:00+08:00"]
    assert config.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["config.yaml"]
