import json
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
