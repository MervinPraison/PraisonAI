"""A scheduled job announces every new failure, also one with the same text as before."""

import asyncio
import time
from types import SimpleNamespace

import pytest

from praisonaiagents.scheduler import ConfigYamlScheduleStore, ScheduleRunner
from praisonaiagents.scheduler.models import DeliveryTarget, Schedule, ScheduleJob
from praisonai_bot.bots import OutboundQueue
from praisonai_bot.bots._resilience import BackoffPolicy
from praisonai_bot.gateway.server import WebSocketGateway
from praisonai_bot.scheduler import _handoff
from praisonai_bot.scheduler.executor import ScheduledAgentExecutor

RunPolicy = pytest.importorskip("praisonai.scheduler.run_policy").RunPolicy

EXPIRED = "401 token expired"
FAILED = f"⚠️ Scheduled job 'brief' failed: {EXPIRED}"
RECOVERED = "✅ Scheduled job 'brief' recovered."


class _Bot:
    platform, is_running, offline = "telegram", True, False

    def __init__(self):
        self.sent = []

    async def send_message(self, channel_id, text, thread_id=None):
        if self.offline:
            raise ConnectionError("network is unreachable")
        self.sent.append(text)
        return SimpleNamespace(message_id="1")


class _Agent:
    """Answers with ``outcome``, or raises it."""

    def __init__(self):
        self.outcome, self.prompts = "ok", []

    def chat(self, message, **_):
        self.prompts.append(message)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


class _Daily:
    """A gateway with one daily job. ``run()`` lets the next day pass."""

    def __init__(self, home):
        self.store = ConfigYamlScheduleStore(str(home / "config.yaml"))
        self.bot, self.agent, self.clock = _Bot(), _Agent(), time.time()
        self.resolve = lambda _id: self.agent
        self.gateway = WebSocketGateway()
        self.gateway._channel_bots["telegram"] = self.bot
        self.gateway._scheduled_outbox = OutboundQueue(
            _handoff.outbox_path(), backoff=BackoffPolicy(initial_ms=0),
        )

    def add(self, **fields):
        self.store.add(ScheduleJob(
            name="brief", schedule=Schedule(kind="every", every_seconds=1),
            failure_delivery=DeliveryTarget.parse("telegram:7"), **{"message": "hi", **fields},
        ))

    def run(self, outcome="ok", **options):
        self.agent.outcome = outcome
        self.clock += 86400
        executor = ScheduledAgentExecutor(
            runner=ScheduleRunner(self.store), agent_resolver=self.resolve,
            delivery_handler=self.gateway._deliver_scheduled_result,
            **{"run_policy": RunPolicy(), **options},
        )
        (job,) = self.store.claim_due(self.clock, f"tick-{self.clock}", lease_seconds=1)
        return asyncio.run(executor._execute_one(job))


@pytest.fixture
def daily(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / ".praisonai"))
    return _Daily(tmp_path)


def test_same_failure_after_a_recovery_is_announced_again(daily):
    daily.add()
    for outcome in (RuntimeError(EXPIRED), "ok", RuntimeError(EXPIRED), "ok"):
        daily.run(outcome)
    assert daily.bot.sent == [FAILED, RECOVERED, FAILED, RECOVERED]


def test_model_does_not_read_the_failure_record(daily):
    daily.add()
    daily.run(RuntimeError(EXPIRED))
    daily.run()
    assert daily.agent.prompts == ["hi", "hi"]


def test_lasting_failure_is_announced_once(daily):
    daily.add()
    for _ in range(10):
        daily.run(RuntimeError(EXPIRED))
    assert daily.bot.sent == [FAILED]


def test_failure_too_long_for_the_state_store_is_announced_once(daily):
    daily.add()
    daily.run(RuntimeError(EXPIRED))
    daily.bot.sent.clear()
    for _ in range(3):
        daily.run(RuntimeError("x " * 10_000))
    assert len({text[:40] for text in daily.bot.sent}) == 1
    assert sum(map(len, daily.bot.sent)) < 25_000


def test_failure_of_a_one_time_job_is_announced_once_after_a_crash(daily, monkeypatch):
    monkeypatch.setattr(ScheduleRunner, "mark_run", lambda *a, **k: None)
    daily.add(delete_after_run=True)
    daily.run(RuntimeError(EXPIRED))
    daily.run(RuntimeError(EXPIRED))
    assert daily.bot.sent == [FAILED]


def test_alert_sent_just_before_a_crash_is_not_sent_again(daily, monkeypatch):
    daily.add()
    commit = ScheduledAgentExecutor._commit_incident

    def crash(self, job, state):
        if state["incident"]["state"] == "alerted":
            raise SystemExit
        commit(self, job, state)

    with monkeypatch.context() as patch, pytest.raises(SystemExit):
        patch.setattr(ScheduledAgentExecutor, "_commit_incident", crash)
        daily.run(RuntimeError(EXPIRED))
    daily.run(RuntimeError(EXPIRED))
    assert daily.bot.sent == [FAILED]


def test_corrected_chat_gets_the_alert_and_the_recovery(daily):
    daily.add()
    send = daily.bot.send_message

    async def only_chat_8(channel_id, text, thread_id=None):
        if channel_id != "8":
            raise RuntimeError("chat not found")
        return await send(channel_id, text)

    daily.bot.send_message = only_chat_8
    assert daily.run(RuntimeError(EXPIRED)).delivery_error
    (job,) = daily.store.list()
    job.failure_delivery = DeliveryTarget.parse("telegram:8")
    daily.store.update(job)
    for outcome in (RuntimeError(EXPIRED), RuntimeError(EXPIRED), "ok"):
        daily.run(outcome)
    assert daily.bot.sent == [FAILED, RECOVERED]


def test_recovery_is_announced_although_a_second_error_waited(daily):
    daily.add()
    daily.run(RuntimeError(EXPIRED))
    daily.bot.offline = True
    daily.run(RuntimeError("500 server error"))
    daily.bot.offline = False
    asyncio.run(daily.gateway._drain_scheduled_outbox())
    daily.run()
    assert daily.bot.sent == [FAILED, "⚠️ Scheduled job 'brief' failed: 500 server error", RECOVERED]


def test_retry_after_the_network_is_back_delivers_the_alert(daily):
    daily.add()
    daily.bot.offline = True
    daily.run(RuntimeError(EXPIRED))
    daily.bot.offline = False
    assert daily.run(RuntimeError(EXPIRED)).delivered is True
    assert daily.bot.sent == [FAILED]


def test_alert_that_waited_for_the_network_arrives_once(daily):
    daily.add()
    daily.bot.offline = True
    assert daily.run(RuntimeError(EXPIRED)).delivery_error
    daily.bot.offline = False
    for _ in range(3):
        asyncio.run(daily.gateway._drain_scheduled_outbox())
        daily.run(RuntimeError(EXPIRED))
    assert daily.bot.sent == [FAILED]


@pytest.mark.parametrize("raises", [False, True], ids=["no-agent", "resolver-raises"])
def test_job_that_cannot_start_is_announced_once(daily, raises):
    def resolve(agent_id):
        if raises:
            raise RuntimeError("agents.yaml is broken")

    daily.resolve = resolve
    daily.add(agent_id="writer")
    for _ in range(2):
        assert daily.run().status == "failed"
    reason = "Agent resolution failed: agents.yaml is broken" if raises else "No agent found for agent_id='writer'"
    assert daily.bot.sent == [f"⚠️ Scheduled job 'brief' failed: {reason}"]


def test_job_that_cannot_start_is_recorded(daily, tmp_path):
    daily.resolve = lambda _id: None
    daily.add(agent_id="writer")
    reported = []
    result = daily.run(
        on_failure=lambda job, error: reported.append(error),
        run_policy=RunPolicy(audit_dir=str(tmp_path / "audit")),
    )
    (record,) = daily.store.get_history(result.job.id)
    assert (record.status, reported) == ("failed", [result.error])
    with open(result.audit_path, encoding="utf-8") as audit:
        assert "No agent found" in audit.read()


def test_command_that_cannot_be_launched_is_announced(daily, monkeypatch):
    def refuse(*_):
        raise OSError("argument list too long")

    monkeypatch.setattr(ScheduledAgentExecutor, "_run_command", staticmethod(refuse))
    daily.add(message="", command="df -h")
    assert daily.run().status == "failed"
    assert daily.bot.sent == [
        "⚠️ Scheduled job 'brief' failed: command failed to launch: argument list too long",
    ]
