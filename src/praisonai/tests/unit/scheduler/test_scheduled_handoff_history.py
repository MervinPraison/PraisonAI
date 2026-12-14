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


@pytest.mark.parametrize("held_until", [None, 10.0])
def test_failed_run_records_queued_operational_notice(monkeypatch, tmp_path, held_until):
    from praisonai.scheduler.run_policy import RunPolicy

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setattr(port_utils, "resolve_state_dir", lambda: tmp_path)
    store = ConfigYamlScheduleStore(str(tmp_path / "config.yaml"))
    monkeypatch.setattr(schedule_tools, "_get_store", lambda: store)
    job = ScheduleJob(
        name="report", schedule=Schedule(kind="every", every_seconds=60),
        message="report", delivery=DeliveryTarget(channel="relay", channel_id="room"),
    )
    store.add(job)

    class Agent:
        tools = []

        def chat(self, message):
            raise RuntimeError("provider unavailable")

    executor = ScheduledAgentExecutor(
        ScheduleRunner(store), lambda _: Agent(), run_policy=RunPolicy(deliver_on_failure=True),
    )
    monkeypatch.setattr(executor, "_maybe_hold_on_rate_limit", lambda *_: held_until)
    result = asyncio.run(executor.tick_all())[0]
    assert result.delivery_queued
    records = store.get_history(job.id)
    assert len(records) == 1
    assert records[0].status == "failed"
    assert records[0].delivery_handoff_id == result.delivery_handoff_id
