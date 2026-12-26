"""``praisonai schedule start`` sends with the platform's credentials alone, no running bot."""

import asyncio
import io
import json
import sys
import time
from types import SimpleNamespace
from urllib.error import HTTPError

import pytest

pytest.importorskip("praisonai_bot.scheduler._standalone_sender")

from praisonaiagents.scheduler import DeliveryTarget
from praisonai.scheduler._delivery import SchedulerDelivery
from praisonai.scheduler.agent_scheduler import AgentScheduler
from praisonai.scheduler.async_agent_scheduler import AsyncAgentScheduler
from praisonai.scheduler.daemon_manager import DaemonManager
from praisonai_bot.bots import _idempotency, _registry
from praisonai_bot.scheduler import _handoff, _standalone_sender

CREDENTIALS = {
    "telegram": ("TELEGRAM_BOT_TOKEN",),
    "slack": ("SLACK_BOT_TOKEN",),
    "discord": ("DISCORD_BOT_TOKEN",),
    "whatsapp": ("WHATSAPP_ACCESS_TOKEN", "WHATSAPP_PHONE_NUMBER_ID"),
    "signal": ("SIGNAL_ACCOUNT",),
}


class _Web:
    """Stands in for every platform's API and keeps what it was sent."""

    def __init__(self):
        self.sent, self.failures = [], []

    def __call__(self, request, timeout=None):
        if self.failures:
            code = self.failures.pop(0)
            raise HTTPError(request.full_url, code, "no", {}, io.BytesIO(b"no"))
        self.sent.append(json.loads(request.data))
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    status = 200

    def read(self):
        return b'{"ok": true}'


@pytest.fixture(autouse=True)
def web(monkeypatch, tmp_path):
    fake = _Web()
    monkeypatch.setattr(_standalone_sender.urllib.request, "urlopen", fake)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    for platform, names in CREDENTIALS.items():
        monkeypatch.delenv(f"{platform.upper()}_HOME_CHANNEL", raising=False)
        for name in names:
            monkeypatch.setenv(name, "test")
    return fake


@pytest.mark.parametrize("platform", CREDENTIALS)
def test_credentials_are_enough(web, platform):
    assert SchedulerDelivery(f"{platform}:7").deliver("report") is True
    assert len(web.sent) == 1 and "report" in json.dumps(web.sent[0])


def test_a_scheduled_run_reaches_the_chat(web):
    scheduler = AgentScheduler(SimpleNamespace(start=lambda task: "report"), "go", deliver="telegram:7")
    assert scheduler.execute_once() == "report"
    assert web.sent == [{"chat_id": "7", "text": "report"}]
    assert scheduler.get_stats()["delivered_deliveries"] == 1


def test_thread_and_long_text(web):
    assert SchedulerDelivery("slack:C1:42.5").deliver("report") is True
    assert web.sent.pop() == {"channel": "C1", "text": "report", "thread_ts": "42.5"}
    assert SchedulerDelivery("telegram:7:42").deliver("word " * 1500) is True
    assert len(web.sent) == 2
    assert all(m["message_thread_id"] == "42" and len(m["text"]) <= 4096 for m in web.sent)


@pytest.mark.parametrize("source", ["env", "gateway state"])
def test_bare_platform_goes_to_its_home_chat(web, monkeypatch, tmp_path, source):
    if source == "env":
        monkeypatch.setenv("TELEGRAM_HOME_CHANNEL", "99")
    else:
        state = tmp_path / ".praisonai" / "state"
        state.mkdir(parents=True)
        (state / "home_channels.json").write_text('{"telegram": {"chat_id": "99"}}')
    assert SchedulerDelivery("telegram").deliver("report") is True
    assert web.sent == [{"chat_id": "99", "text": "report"}]


def test_the_saved_topic_of_a_home_chat_is_used(web, tmp_path):
    state = tmp_path / ".praisonai" / "state"
    state.mkdir(parents=True)
    (state / "home_channels.json").write_text('{"telegram": {"chat_id": "99", "thread_id": "5"}}')
    assert SchedulerDelivery("telegram").deliver("report") is True
    assert web.sent == [{"chat_id": "99", "text": "report", "message_thread_id": "5"}]


def test_a_failed_send_is_not_reported_as_sent_and_can_be_repeated(web, monkeypatch):
    async def hand_over(*args):
        raise AssertionError("the gateway is only for what this process cannot send")

    monkeypatch.setattr(_handoff, "hand_over", hand_over)
    delivery = SchedulerDelivery("telegram:7")
    web.failures = [403]
    assert delivery.deliver("report") is False
    assert web.sent == []
    assert delivery.deliver("report") is True
    assert len(web.sent) == 1


def test_a_restart_does_not_repeat_a_result_but_a_later_run_does(web):
    first = SchedulerDelivery("telegram:7", job_id="j")
    assert first.deliver("all good") and first.deliver("all good")
    assert len(web.sent) == 2  # two runs with the same answer
    restarted = SchedulerDelivery("telegram:7", job_id="j")
    assert restarted.deliver("all good") is True
    assert len(web.sent) == 2
    assert restarted.deliver("all good") is True
    assert len(web.sent) == 3


def _run_job(scheduler_class, agent="Checker", task="Check the disks", **config):
    """What one new scheduler process does: a run that answers "all good"."""
    async def astart(task):
        return "all good"

    agent = SimpleNamespace(name=agent, start=lambda task: "all good", astart=astart)
    scheduler = scheduler_class(agent, task, config=config, deliver="telegram:7")
    ran = scheduler._execute_with_retry(1)
    if scheduler_class is AsyncAgentScheduler:
        asyncio.run(ran)
    assert scheduler.get_stats_sync()["delivered_deliveries"] == 1


@pytest.mark.parametrize("scheduler_class", [AgentScheduler, AsyncAgentScheduler])
def test_two_jobs_with_the_same_answer_are_two_messages(web, monkeypatch, scheduler_class):
    for name in ("one", "two"):  # as `schedule start one ...` and `schedule start two ...`
        monkeypatch.setenv("PRAISONAI_SCHEDULER_NAME", name)
        _run_job(scheduler_class)
    assert len(web.sent) == 2
    _run_job(scheduler_class)  # "two" again, after a restart
    assert len(web.sent) == 2

    monkeypatch.delenv("PRAISONAI_SCHEDULER_NAME")
    jobs = [{}, {"agent": "Other"}, {"task": "Check the mail"}, {"agent_id": "a"}]
    for job in jobs + jobs:  # each one is restarted once
        _run_job(scheduler_class, **job)
    assert len(web.sent) == 2 + len(jobs)


def test_a_daemon_knows_the_name_of_its_job(tmp_path):
    code = "import os; print(os.environ['PRAISONAI_SCHEDULER_NAME'])"
    manager = DaemonManager(log_dir=tmp_path)
    manager.start_daemon("disks", "Check the disks", "hourly", [sys.executable, "-c", code])
    log, deadline = tmp_path / "disks.log", time.monotonic() + 30
    while not log.read_text() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert log.read_text().strip() == "disks"


def test_a_restart_knows_the_latest_of_many_equal_results(web, monkeypatch):
    first = SchedulerDelivery("telegram:7", job_id="j")
    assert first.deliver("all good")
    now = _idempotency.time.time()
    monkeypatch.setattr(_idempotency, "time", SimpleNamespace(time=lambda: now + 90_000))
    assert first.deliver("all good")
    assert SchedulerDelivery("telegram:7", job_id="j").deliver("all good") is True
    assert len(web.sent) == 2


def test_a_receipt_that_cannot_be_written_does_not_undo_a_send(web, monkeypatch):
    delivery = SchedulerDelivery("telegram:7", job_id="j")
    assert delivery.deliver("all good")

    def fail(key):
        raise OSError("read-only")

    monkeypatch.setattr(delivery._store, "record", fail)
    assert delivery.deliver("all good") is True
    assert len(web.sent) == 2


def test_an_older_bot_package_still_sends_to_a_named_chat(web, monkeypatch):
    monkeypatch.delattr(_standalone_sender, "can_send_directly")
    monkeypatch.delattr(_standalone_sender, "_with_home")
    monkeypatch.setitem(
        _standalone_sender._STANDALONE_SENDERS, "telegram",
        lambda target, text: web.sent.append((target.channel_id, text)),
    )
    assert SchedulerDelivery("telegram:7").deliver("report") is True
    assert web.sent == [("7", "report")]


def test_missing_credentials_without_a_gateway_are_named(web, monkeypatch, caplog):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN")
    assert SchedulerDelivery("telegram:7").deliver("report") is False
    assert web.sent == [] and "TELEGRAM_BOT_TOKEN not set" in caplog.text


@pytest.mark.parametrize("answer", [None, False])
@pytest.mark.parametrize("account", [None, "work"])
def test_plugin_sender_gets_the_whole_target(monkeypatch, account, answer):
    got = []

    def send(target, text):
        got.append((target.channel_id, target.thread_id, target.account, text))
        return answer

    monkeypatch.setattr(
        _registry, "get_platform_descriptor", lambda name: SimpleNamespace(standalone_sender=send)
    )
    origin = DeliveryTarget(channel="matrix", channel_id="!room:example.org", thread_id="t", account=account)
    delivery = SchedulerDelivery("origin", origin=origin)
    assert delivery.validate().ok
    assert delivery.deliver("report") is (answer is None)
    assert got == [("!room:example.org", "t", account, "report")]


def test_plugin_home_chat_stays_whole_and_accounts_do_not_hide_each_other(monkeypatch):
    got = []

    def send(target, text):
        got.append((target.channel_id, target.account))

    monkeypatch.setattr(
        _registry, "get_platform_descriptor", lambda name: SimpleNamespace(standalone_sender=send)
    )
    monkeypatch.setenv("MATRIX_HOME_CHANNEL", "!room:example.org")
    for account in ("work", "home"):
        origin = DeliveryTarget(channel="matrix", account=account)
        assert SchedulerDelivery("origin", origin=origin).deliver("report") is True
    assert got == [("!room:example.org", "work"), ("!room:example.org", "home")]


def test_without_the_bot_package_nothing_is_raised(monkeypatch, caplog):
    for name in [name for name in sys.modules if name.split(".")[0] == "praisonai_bot"]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "praisonai_bot", None)
    assert SchedulerDelivery("telegram:7").deliver("report") is False
    assert "is not installed" in caplog.text
