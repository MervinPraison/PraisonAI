import asyncio
import json

import pytest
from typer.testing import CliRunner

from praisonaiagents.scheduler import FileScheduleStore, Schedule, ScheduleJob, ScheduleRunner
from praisonaiagents.scheduler.config_store import ConfigYamlScheduleStore
from praisonaiagents.scheduler.models import DeliveryTarget
from praisonaiagents.tools import schedule_tools
from praisonai_bot.gateway import port_utils
from praisonai_bot.scheduler._delivery_handoff import ScheduledDeliveryHandoff
from praisonai_bot.scheduler.executor import ScheduledAgentExecutor
from praisonai.cli.commands.schedule import app


@pytest.mark.parametrize("store_kind", ["file", "config"])
def test_run_history_tracks_gateway_delivery(monkeypatch, tmp_path, store_kind):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setattr(port_utils, "resolve_state_dir", lambda: tmp_path)
    monkeypatch.setattr("praisonai_bot.scheduler._standalone_sender.resolve_standalone_sender", lambda _: None)

    def open_store():
        if store_kind == "config":
            return ConfigYamlScheduleStore(str(tmp_path / "config.yaml"))
        return FileScheduleStore(str(tmp_path / "jobs"))

    store = open_store()
    monkeypatch.setattr(schedule_tools, "_get_store", open_store)
    job = ScheduleJob(
        name="report", schedule=Schedule(kind="every", every_seconds=60),
        message="report", delivery=DeliveryTarget(channel="relay", channel_id="room"),
    )
    store.add(job)

    class Agent:
        def chat(self, message):
            return message

    executor = ScheduledAgentExecutor(ScheduleRunner(store), lambda _: Agent())
    assert asyncio.run(executor.tick_all())[0].delivery_queued

    def record():
        result = CliRunner().invoke(app, ["runs", job.id, "--json"])
        assert result.exit_code == 0, result.output
        return json.loads(result.output)[0]

    queued = record()
    assert queued["delivery_status"] == "queued"
    assert queued["delivered"] is False
    human = CliRunner().invoke(app, ["runs", job.id])
    assert human.exit_code == 0, human.output
    assert "queued" in human.output
    handoff = ScheduledDeliveryHandoff(tmp_path)
    entry = handoff.claim_next(("relay",))
    handoff.settle(entry.key, "delivered")
    delivered = record()
    assert delivered["delivery_status"] == "delivered"
    assert delivered["delivered"] is True
    human = CliRunner().invoke(app, ["runs", job.id])
    assert human.exit_code == 0, human.output
    assert " delivered" in human.output
    store.log_run(
        job.id, "failed", delivered=True, delivery_handoff_id="confirmed-before-db-loss",
    )
    confirmed = record()
    assert confirmed["delivery_handoff_id"] == "confirmed-before-db-loss"
    assert confirmed["delivery_status"] == "delivered"
    assert confirmed["delivered"] is True


def test_config_history_preserves_other_writers_handoff(tmp_path):
    path = str(tmp_path / "config.yaml")
    older = ConfigYamlScheduleStore(path)
    newer = ConfigYamlScheduleStore(path)
    newer.log_run("job", "succeeded", delivery_handoff_id="pending")
    older.log_run("job", "failed")

    history = ConfigYamlScheduleStore(path).get_history("job")
    assert [(r.status, r.delivery_handoff_id) for r in history] == [
        ("failed", None), ("succeeded", "pending"),
    ]


def test_config_history_retries_unavailable_lock(tmp_path, monkeypatch):
    path = str(tmp_path / "config.yaml")
    store = ConfigYamlScheduleStore(path)

    def unavailable():
        raise PermissionError("lock unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(store, "_file_lock", unavailable)
        store.log_run("job", "succeeded", delivery_handoff_id="queued")
    assert store.get_history("job")[0].delivery_handoff_id == "queued"
    store.log_run("job", "failed")
    history = ConfigYamlScheduleStore(path).get_history("job")
    assert [run.delivery_handoff_id for run in history] == [None, "queued"]


def test_config_history_skips_non_mapping_items(tmp_path):
    path = str(tmp_path / "config.yaml")
    store = ConfigYamlScheduleStore(path)
    store.log_run("job", "succeeded")
    history_file = tmp_path / "run_history.yaml"
    with history_file.open("a", encoding="utf-8") as stream:
        stream.write("- null\n")
    store = ConfigYamlScheduleStore(path)
    store.log_run("job", "failed")
    assert [run.status for run in store.get_history("job")] == ["failed", "succeeded"]


def test_invalid_history_timestamp_does_not_block_retirement(tmp_path):
    path = str(tmp_path / "config.yaml")
    (tmp_path / "run_history.yaml").write_text(
        "- {job_id: old, timestamp: legacy}\n- {job_id: valid, timestamp: '123'}\n"
    )
    store = ConfigYamlScheduleStore(path)
    job = ScheduleJob(name="report", message="test", schedule=Schedule(kind="every", every_seconds=60), max_runs=1)
    store.add(job)
    ScheduleRunner(store).mark_run(job, status="succeeded")
    saved = ConfigYamlScheduleStore(path)
    assert saved.get(job.id) is None
    assert [r.job_id for r in saved.get_history()] == [job.id, "valid", "old"]


@pytest.mark.parametrize("kind", ["file", "config"])
def test_refused_os_lock_defers_history_write(tmp_path, monkeypatch, kind):
    import os

    def open_store():
        if kind == "file":
            return FileScheduleStore(str(tmp_path / "jobs"))
        return ConfigYamlScheduleStore(str(tmp_path / "config.yaml"))

    def refused(*args):
        raise OSError("lock denied")

    store = open_store()
    with monkeypatch.context() as patch:
        patch.setattr("msvcrt.locking" if os.name == "nt" else "fcntl.flock", refused)
        store.log_run("job", "succeeded", delivery_handoff_id="pending")
    assert open_store().get_history("job") == []
    open_store().log_run("job", "failed")
    store.log_run("job", "succeeded")
    rows = open_store().get_history("job")
    assert len(rows) == 3
    assert sum(row.delivery_handoff_id == "pending" for row in rows) == 1
