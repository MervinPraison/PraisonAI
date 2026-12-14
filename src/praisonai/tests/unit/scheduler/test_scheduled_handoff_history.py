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


@pytest.mark.asyncio
@pytest.mark.parametrize("committed", [True, False])
async def test_cancelled_notice_records_handoff_if_enqueue_committed(
    monkeypatch, tmp_path, committed,
):
    import threading
    from praisonai.scheduler.run_policy import RunPolicy

    monkeypatch.setattr(port_utils, "resolve_state_dir", lambda: tmp_path)
    store = ConfigYamlScheduleStore(str(tmp_path / "config.yaml"))
    job = ScheduleJob(
        name="report", schedule=Schedule(kind="every", every_seconds=60),
        delivery=DeliveryTarget(channel="relay", channel_id="room"),
    )
    store.add(job)
    executor = ScheduledAgentExecutor(
        ScheduleRunner(store), lambda _: None, run_policy=RunPolicy(deliver_on_failure=True),
    )
    release = threading.Event()
    ready = threading.Event()
    enqueue = ScheduledDeliveryHandoff.enqueue

    def finish_enqueue(self, *args):
        if committed:
            status = enqueue(self, *args)
        ready.set()
        assert release.wait(5)
        if not committed:
            raise OSError("write failed")
        return status

    monkeypatch.setattr(ScheduledDeliveryHandoff, "enqueue", finish_enqueue)
    task = asyncio.create_task(executor._finish_failed_run(job, "provider unavailable", 0.1))
    try:
        assert await asyncio.to_thread(ready.wait, 5)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    record, = store.get_history(job.id)
    assert record.status == "failed"
    if committed:
        handoff = ScheduledDeliveryHandoff(tmp_path)
        assert handoff.claim_next(("relay",)).key == record.delivery_handoff_id
    else:
        assert record.delivery_handoff_id is None


@pytest.mark.asyncio
async def test_idle_tick_replays_recovery_for_paused_job(monkeypatch, tmp_path):
    from praisonai.scheduler.run_policy import RunPolicy
    from praisonai_bot.scheduler.executor import JobResult

    monkeypatch.setattr(port_utils, "resolve_state_dir", lambda: tmp_path)
    store = ConfigYamlScheduleStore(str(tmp_path / "config.yaml"))
    job = ScheduleJob(
        name="report", enabled=False, schedule=Schedule(kind="every", every_seconds=60),
        delivery=DeliveryTarget(channel="relay", channel_id="room"),
    )
    store.add(job)
    executor = ScheduledAgentExecutor(
        ScheduleRunner(store), lambda _: pytest.fail("paused job executed"),
        run_policy=RunPolicy(deliver_on_failure=True),
    )
    await executor._maybe_deliver_failure(job, JobResult(job=job, status="failed", error="offline"))
    handoff = ScheduledDeliveryHandoff(tmp_path)
    failed = handoff.claim_next(("relay",))
    await executor._maybe_deliver_recovery(job, JobResult(job=job))
    assert store.get_state(job.id)["incident_observations"]
    handoff.settle(failed.key, "delivered")

    assert await executor.tick_all() == []
    recovered = handoff.claim_next(("relay",))
    assert "recovered" in recovered.text
    handoff.settle(recovered.key, "delivered")
    assert await executor.tick_all() == []
    assert store.get_state(job.id) == {"consecutive": 0}
    assert handoff.claim_next(("relay",)) is None


@pytest.mark.asyncio
async def test_reconciliation_cannot_clear_another_writers_handoff(monkeypatch, tmp_path):
    from praisonai.scheduler.run_policy import RunPolicy

    monkeypatch.setattr(port_utils, "resolve_state_dir", lambda: tmp_path)
    path = str(tmp_path / "config.yaml")
    observer = ConfigYamlScheduleStore(path)
    writer = ConfigYamlScheduleStore(path)
    job = ScheduleJob(name="report", schedule=Schedule(kind="every", every_seconds=60))
    observer.add(job)
    observer.set_state(job.id, {"incident_handoff": {
        "key": "old", "transition": {"consecutive": 1},
    }})
    replacement = {"incident_handoff": {"key": "new", "transition": {"consecutive": 2}}}

    def status(_self, key):
        assert key == "old"
        writer.set_state(job.id, replacement)
        return "delivered"

    monkeypatch.setattr(ScheduledDeliveryHandoff, "status", status)
    executor = ScheduledAgentExecutor(
        ScheduleRunner(observer), lambda _: None, run_policy=RunPolicy(deliver_on_failure=True),
    )
    assert not await executor._reconcile_incident_handoff(job)
    assert ConfigYamlScheduleStore(path).get_state(job.id) == replacement
