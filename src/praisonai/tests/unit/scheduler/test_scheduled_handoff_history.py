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
    store.log_run(
        job.id, "failed", delivered=True, delivery_handoff_id="confirmed-before-db-loss",
    )
    confirmed = record()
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


@pytest.mark.parametrize("held_until", [None, 10.0])
@pytest.mark.parametrize("error", ["provider unavailable", "provider unavailable " + "x" * 20000])
def test_failed_run_records_queued_operational_notice(monkeypatch, tmp_path, held_until, error):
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
            raise RuntimeError(error)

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
    notice = ScheduledDeliveryHandoff(tmp_path).claim_next(("relay",))
    assert "provider unavailable" in notice.text
    assert len(notice.text) < 1200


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
@pytest.mark.parametrize("first_outcome", ["failed", "unknown"])
async def test_idle_tick_replays_recovery_for_paused_job(monkeypatch, tmp_path, first_outcome):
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
    handoff.settle(recovered.key, first_outcome)
    assert await executor.tick_all() == []
    if first_outcome == "failed":
        assert await executor.tick_all() == []
        retry = handoff.claim_next(("relay",))
        assert retry.key != recovered.key
        assert retry.text == recovered.text
        handoff.settle(retry.key, "delivered")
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


@pytest.mark.asyncio
async def test_held_notice_survives_failed_enqueue(monkeypatch, tmp_path):
    from praisonai.scheduler.run_policy import RunPolicy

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
    enqueue = ScheduledDeliveryHandoff.enqueue

    def unavailable(*args, **kwargs):
        raise OSError("temporarily unavailable")

    monkeypatch.setattr(ScheduledDeliveryHandoff, "enqueue", unavailable)
    await executor._finish_failed_run(job, "provider rate limit", 0.1, held_until=10.0)
    pending_key = store.get_state(job.id)["incident_handoff"]["key"]

    monkeypatch.setattr(ScheduledDeliveryHandoff, "enqueue", enqueue)
    assert await executor.tick_all() == []
    handoff = ScheduledDeliveryHandoff(tmp_path)
    notice = handoff.claim_next(("relay",))
    assert notice.key == pending_key
    assert "held until" in notice.text


@pytest.mark.asyncio
async def test_deferred_failure_keeps_history_link_after_a_concurrent_append(monkeypatch, tmp_path):
    from praisonai.scheduler.run_policy import RunPolicy
    from praisonai_bot.scheduler.executor import JobResult

    monkeypatch.setattr(port_utils, "resolve_state_dir", lambda: tmp_path)
    path = str(tmp_path / "config.yaml")
    store = ConfigYamlScheduleStore(path)
    job = ScheduleJob(
        name="report", enabled=False, schedule=Schedule(kind="every", every_seconds=60),
        delivery=DeliveryTarget(channel="relay", channel_id="room"),
    )
    store.add(job)
    executor = ScheduledAgentExecutor(
        ScheduleRunner(store), lambda _: None, run_policy=RunPolicy(deliver_on_failure=True),
    )
    first = JobResult(job=job, status="failed", error="first outage")
    await executor._maybe_deliver_failure(job, first)
    handoff = ScheduledDeliveryHandoff(tmp_path)
    assert handoff.claim_next(("relay",)).key == first.delivery_handoff_id
    compare = store.compare_and_set_state
    conflicts = []

    def competing_append(job_id, expected, state):
        if not conflicts:
            conflicts.append(job_id)
            writer = ConfigYamlScheduleStore(path)
            updated = writer.get_state(job.id)
            updated["incident_observations"] = [
                {"lane": "recovery", "held_until": None, "error": None, "key": "recovery"},
            ]
            writer.set_state(job.id, updated)
        return compare(job_id, expected, state)

    monkeypatch.setattr(store, "compare_and_set_state", competing_append)
    await executor._finish_failed_run(job, "second outage", 0.1)
    record, = store.get_history(job.id)
    assert record.delivery_handoff_id
    assert [event["key"] for event in store.get_state(job.id)["incident_observations"]] == [
        "recovery", record.delivery_handoff_id,
    ]

    handoff.settle(first.delivery_handoff_id, "delivered")
    assert await executor.tick_all() == []
    assert handoff.claim_next(("relay",)).key == "recovery"
    handoff.settle("recovery", "delivered")
    assert await executor.tick_all() == []
    assert handoff.claim_next(("relay",)).key == record.delivery_handoff_id


@pytest.mark.asyncio
async def test_deferred_recovery_can_use_a_durable_standalone_claim(monkeypatch, tmp_path):
    from praisonai.scheduler.run_policy import RunPolicy
    from praisonai_bot.scheduler import _standalone_sender
    from praisonai_bot.scheduler.executor import JobResult

    monkeypatch.setattr(port_utils, "resolve_state_dir", lambda: tmp_path)
    store = ConfigYamlScheduleStore(str(tmp_path / "config.yaml"))
    job = ScheduleJob(
        name="report", enabled=False, schedule=Schedule(kind="every", every_seconds=60),
        delivery=DeliveryTarget(channel="relay", channel_id="room"),
    )
    store.add(job)
    executor = ScheduledAgentExecutor(
        ScheduleRunner(store), lambda _: None, run_policy=RunPolicy(deliver_on_failure=True),
    )
    await executor._maybe_deliver_failure(job, JobResult(job=job, status="failed", error="offline"))
    handoff = ScheduledDeliveryHandoff(tmp_path)
    failed = handoff.claim_next(("relay",))
    await executor._maybe_deliver_recovery(job, JobResult(job=job))
    handoff.settle(failed.key, "delivered")

    started = asyncio.Event()
    release = asyncio.Event()
    sent = []

    async def standalone(target, text):
        started.set()
        await release.wait()
        sent.append((target.channel_id, text))

    monkeypatch.setattr(_standalone_sender, "resolve_standalone_sender", lambda _: standalone)
    tick = asyncio.create_task(executor.tick_all())
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        staged = store.get_state(job.id)["incident_handoff"]["key"]
        assert handoff.status(staged) == "claimed"
        assert handoff.recover_claims() == 0  # A starting gateway respects the standalone claim.
        assert handoff.claim_next(("relay",)) is None
        assert handoff.claim_standalone(staged) is None
    finally:
        release.set()
        assert await tick == []
    assert handoff.status(staged) == "delivered"
    assert sent == [("room", "✅ Scheduled job 'report' recovered.")]


@pytest.mark.asyncio
async def test_standalone_claim_is_retryable_when_configuration_is_missing(monkeypatch, tmp_path):
    from praisonai_bot.scheduler import _standalone_sender

    handoff = ScheduledDeliveryHandoff(tmp_path)
    target = DeliveryTarget(channel="telegram", channel_id="room")
    handoff.enqueue("recovery", target, "recovered", "external")
    executor = ScheduledAgentExecutor(None, lambda _: None)
    requests = []

    def post_json(url, payload):
        requests.append(payload)

    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.setattr(_standalone_sender, "_post_json", post_json)
    assert await executor._send_deferred_standalone(handoff, "recovery", "telegram") == "pending"
    assert not requests

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "test-token")
    assert await executor._send_deferred_standalone(handoff, "recovery", "telegram") == "delivered"
    assert handoff.status("recovery") == "delivered"
    assert requests == [{"chat_id": "room", "text": "recovered"}]
