"""A process outside the gateway gives results it cannot send to the running gateway.

If it can send but the send fails for a temporary reason, it keeps them for a later run.
"""

import asyncio
import logging
import os
import sqlite3
import threading
import time
from contextlib import closing
from types import SimpleNamespace

import pytest

from praisonaiagents.scheduler import FileScheduleStore, ScheduleRunner
from praisonaiagents.scheduler.models import DeliveryTarget, Schedule, ScheduleJob
from praisonai_bot.bots import OutboundQueue
from praisonai_bot.bots._resilience import BackoffPolicy
from praisonai_bot.cli.commands import gateway as gateway_cli
from praisonai_bot.gateway.port_utils import state_lock
from praisonai_bot.gateway.server import WebSocketGateway
from praisonai_bot.scheduler import _handoff
from praisonai_bot.scheduler import _standalone_sender as standalone
from praisonai_bot.scheduler import executor as executor_module
from praisonai_bot.scheduler.executor import ScheduledAgentExecutor


class _Bot:
    def __init__(self, platform, running=True, fail_times=0):
        self.platform, self.is_running, self.fail_times = platform, running, fail_times
        self.sent = []

    async def send_message(self, channel_id, text, thread_id=None):
        if not self.is_running:
            raise RuntimeError("Bot not started")
        if self.fail_times:
            self.fail_times -= 1
            raise RuntimeError("not connected")
        self.sent.append((channel_id, text))
        return SimpleNamespace(message_id="1")


class _Runner:
    def mark_run(self, job, **kwargs):
        self.run = kwargs


def _gateway(**bots):
    """A gateway process: it owns the outbox and answers ``/health``."""
    gw = WebSocketGateway()
    gw._channel_bots.update(bots)
    gw._scheduled_outbox = OutboundQueue(_handoff.outbox_path(), backoff=BackoffPolicy(initial_ms=0))
    gw._scheduler_task = SimpleNamespace(done=lambda: False)
    return gw


def _job(deliver="whatsapp:15550100", **kwargs):
    return ScheduleJob(
        name="j", schedule=Schedule(kind="every", every_seconds=1), message="hi",
        delivery=DeliveryTarget.parse(deliver), **kwargs,
    )


def _executor(**kwargs):
    agent = SimpleNamespace(chat=lambda message, **_: f"echo:{message}")
    return ScheduledAgentExecutor(runner=_Runner(), agent_resolver=lambda _id: agent, **kwargs)


async def _run_with(gw, job, executor=None):
    """Run ``job`` in another process's executor while the gateway keeps ticking."""
    task = asyncio.ensure_future((executor or _executor())._execute_one(job))
    while not task.done():
        await gw._drain_scheduled_outbox()
        await asyncio.sleep(0.01)
    return task.result()


def _rows():
    path = _handoff.outbox_path()
    return OutboundQueue(path, read_only=True).list() if path.exists() else []


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / ".praisonai"))
    for names in standalone._REQUIRED_ENV.values():
        for name in names:
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(_handoff, "_POLL_SECONDS", 0.01)


@pytest.fixture
def live(monkeypatch):
    """Make a gateway the live one: it holds the state lock and answers its probe."""
    def _live(gw):
        assert state_lock().acquire_lock("127.0.0.1", 8765)
        monkeypatch.setattr(
            gateway_cli, "_fetch_gateway", lambda host, port, path: (200, gw.health()),
        )
        return gw
    return _live


def test_gateway_only_channel_is_sent_once_by_the_gateway(live):
    bot = _Bot("whatsapp")
    gw = live(_gateway(whatsapp=bot))

    result = asyncio.run(_run_with(gw, _job()))

    assert result.delivered is True and result.delivery_error is None
    assert bot.sent == [("15550100", "echo:hi")]
    asyncio.run(gw._drain_scheduled_outbox())
    assert len(bot.sent) == 1


@pytest.mark.parametrize("queued", [True, False], ids=["queued-before-the-update", "handed-over"])
def test_jid_field_dump_reaches_its_chat(live, queued):
    """Older versions stored a WhatsApp address with colons and newlines in it."""
    from praisonai_bot.bots.whatsapp import WhatsAppBot

    class _WhatsApp(_Bot):
        read_stored_channel_id = WhatsAppBot.read_stored_channel_id

    dump = 'User: "15550100"\nRawAgent: 0\nDevice: 0\nServer: "s.whatsapp.net"\nIsEmpty: false\n'
    bot = _WhatsApp("whatsapp")
    gw = live(_gateway(whatsapp=bot))
    if queued:
        asyncio.run(gw._scheduled_outbox.enqueue("k", f"whatsapp:{dump}", {"text": "echo:hi"}))
        asyncio.run(gw._drain_scheduled_outbox())
    else:
        job = _job()
        job.delivery.channel_id = dump
        assert asyncio.run(_run_with(gw, job)).delivered is True
    assert bot.sent == [("15550100@s.whatsapp.net", "echo:hi")]


def test_same_text_from_two_runs_arrives_twice(live):
    bot = _Bot("whatsapp")
    gw = live(_gateway(whatsapp=bot))
    asyncio.run(_run_with(gw, _job()))
    asyncio.run(_run_with(gw, _job()))
    assert len(bot.sent) == 2


def _tick(gw, store, now, reply):
    """One scheduler tick of the gateway itself, at ``now``."""
    agent = SimpleNamespace(chat=lambda message, **_: reply)
    executor = ScheduledAgentExecutor(
        runner=ScheduleRunner(store), agent_resolver=lambda _id: agent,
        delivery_handler=gw._deliver_scheduled_result,
    )
    (job,) = store.claim_due(now, f"tick-{now}", lease_seconds=1)
    return job, asyncio.run(executor._execute_one(job))


def test_gateway_sends_the_same_text_of_every_run(tmp_path):
    """A daily "disk ok" arrives every day."""
    store = FileScheduleStore(str(tmp_path / "jobs.json"))
    store.add(_job())
    bot = _Bot("whatsapp")
    gw = _gateway(whatsapp=bot)
    for day in range(1, 4):
        now = time.time() + day * 86400
        _, result = _tick(gw, store, now, "disk ok")
        assert result.delivered is True
    assert bot.sent == [("15550100", "disk ok")] * 3


@pytest.mark.parametrize("second", ["done", "worded differently"])
def test_run_repeated_after_a_crash_is_sent_once(tmp_path, monkeypatch, second):
    store = FileScheduleStore(str(tmp_path / "jobs.json"))
    store.add(_job(delete_after_run=True))
    bot = _Bot("whatsapp")
    # The first gateway dies after the send, before the run is recorded.
    monkeypatch.setattr(ScheduleRunner, "mark_run", lambda *a, **k: None)
    now = time.time() + 10
    first, _ = _tick(_gateway(whatsapp=bot), store, now, "done")
    store = FileScheduleStore(str(tmp_path / "jobs.json"))
    again, result = _tick(_gateway(whatsapp=bot), store, now + 10, second)
    assert again.id == first.id and again._retiring == 2
    assert result.delivered is True
    assert bot.sent == [("15550100", "done")]


def test_run_sent_by_a_crashed_gateway_is_not_handed_over_again(tmp_path, monkeypatch, live):
    """Another process may claim the one-shot that the dead gateway had already sent."""
    store = FileScheduleStore(str(tmp_path / "jobs.json"))
    store.add(_job(delete_after_run=True))
    bot = _Bot("whatsapp")
    monkeypatch.setattr(ScheduleRunner, "mark_run", lambda *a, **k: None)
    now = time.time() + 10
    _tick(_gateway(whatsapp=bot), store, now, "done")
    store = FileScheduleStore(str(tmp_path / "jobs.json"))
    (job,) = store.claim_due(now + 10, "cron", lease_seconds=1)
    result = asyncio.run(_run_with(live(_gateway(whatsapp=bot)), job))
    assert result.delivered is True
    assert bot.sent == [("15550100", "done")]


def test_send_that_times_out_is_not_repeated_on_every_tick(monkeypatch):
    """The timed-out message may have arrived, so six hours must not bring hundreds of copies."""
    sent, clock = [], [time.time()]

    class _TimesOut(_Bot):
        async def send_message(self, channel_id, text, thread_id=None):
            sent.append(text)
            raise TimeoutError("read timed out")

    monkeypatch.setattr(time, "time", lambda: clock[0])
    gw = _gateway(whatsapp=_TimesOut("whatsapp"))
    gw._scheduled_outbox = None  # the gateway's own settings

    async def scenario():
        await gw._deliver_scheduled_result(DeliveryTarget.parse("whatsapp:1"), "x", run_key="r")
        for _ in range(7 * 60):
            clock[0] += 60
            await gw._drain_scheduled_outbox()

    asyncio.run(scenario())
    assert 10 < len(sent) < 60
    assert [row.status for row in _rows()] == ["permanent_failure"]


@pytest.mark.parametrize("bots", [
    {}, {"telegram": _Bot("telegram")}, {"telegram": _Bot("telegram", running=False)},
])
def test_process_with_credentials_sends_itself(live, monkeypatch, bots):
    """No gateway state may hold back a result that this process can send."""
    sent = []

    async def send(target, text):
        sent.append((target.channel_id, text))

    monkeypatch.setitem(standalone._STANDALONE_SENDERS, "telegram", send)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "test")
    live(_gateway(**bots))

    result = asyncio.run(_executor()._execute_one(_job("telegram:7")))

    assert result.delivered is True
    assert sent == [("7", "echo:hi")]
    assert _rows() == []


@pytest.mark.parametrize("bots, health", [
    ({}, {}),
    ({"whatsapp": _Bot("whatsapp", running=False)}, {}),
    ({"whatsapp": _Bot("whatsapp")}, {"accepts_scheduled_results": None}),
], ids=["no-channel", "channel-stopped", "older-gateway"])
def test_nothing_is_queued_unless_the_gateway_can_send(live, monkeypatch, caplog, bots, health):
    gw = live(_gateway(**bots))
    answer = {**gw.health(), **health}
    monkeypatch.setattr(gateway_cli, "_fetch_gateway", lambda host, port, path: (200, answer))

    with caplog.at_level(logging.WARNING):
        result = asyncio.run(_executor()._execute_one(_job()))

    assert result.delivered is False
    assert "WHATSAPP_ACCESS_TOKEN" in result.delivery_error
    assert "not given to the gateway" in caplog.text and "Delivery failed for job" in caplog.text
    assert _rows() == []


def test_no_gateway_reports_the_usual_error(caplog):
    result = asyncio.run(_executor()._execute_one(_job("irc:#room")))
    assert result.delivered is False
    assert "no standalone sender" in result.delivery_error
    assert "no gateway is running" in caplog.text
    assert _rows() == []


def test_handoff_ignores_a_legacy_gateway_outside_its_outbox(tmp_path, monkeypatch):
    legacy = tmp_path / ".praisonai"
    legacy.mkdir()
    (legacy / "gateway.state.pid").write_text(f"{os.getpid()}\n127.0.0.1\n8765\n0\n")
    custom = tmp_path / "custom-praison-home"
    custom.mkdir()
    monkeypatch.setenv("PRAISONAI_HOME", str(custom))
    probes = []

    def gateway_health(*args):
        probes.append(args)
        return 200, {
            "accepts_scheduled_results": True,
            "channels": {"whatsapp": {"platform": "whatsapp", "running": True}},
        }

    monkeypatch.setattr(gateway_cli, "_fetch_gateway", gateway_health)
    assert _handoff._route(_job().delivery) == (None, "no gateway is running")
    assert probes == []


def test_gateway_without_a_scheduler_tick_takes_nothing():
    gw = _gateway(whatsapp=_Bot("whatsapp"))
    assert gw.health()["accepts_scheduled_results"] is True
    gw._draining = True
    assert gw.health()["accepts_scheduled_results"] is False
    gw._draining, gw._scheduler_task = False, None
    assert gw.health()["accepts_scheduled_results"] is False


def test_named_account_uses_only_its_own_channel(live):
    work, home_bot = _Bot("telegram"), _Bot("telegram")
    gw = live(_gateway(work=work, telegram=home_bot))
    result = asyncio.run(_run_with(gw, _job("telegram/work:7")))
    assert result.delivered is True
    assert work.sent == [("7", "echo:hi")] and home_bot.sent == []

    result = asyncio.run(_executor()._execute_one(_job("telegram/wrok:7")))
    assert result.delivered is False and home_bot.sent == []


def _one_shot(attempt):
    job = _job(delete_after_run=True)
    job.id, job.last_run_at, job._retiring = "one", 1700000000.25, attempt
    return job


def test_crash_between_hand_over_and_send_loses_and_doubles_nothing(live, monkeypatch):
    """The gateway dies with the row unsent; its successor sends it exactly once."""
    monkeypatch.setattr(_handoff, "_CONFIRM_SECONDS", 0)
    live(_gateway(whatsapp=_Bot("whatsapp")))
    first = asyncio.run(_executor()._execute_one(_one_shot(1)))
    assert first.delivered is False and "has not sent it yet" in first.delivery_error
    assert [row.status for row in _rows()] == ["pending"]

    bot = _Bot("whatsapp")
    successor = _gateway(whatsapp=bot)
    # The one-shot itself is claimed again too, by the gateway or by another process.
    for executor in (_executor(delivery_handler=successor._deliver_scheduled_result), _executor()):
        again = asyncio.run(executor._execute_one(_one_shot(2)))
        assert "already left this result" in again.delivery_error
    assert bot.sent == []

    asyncio.run(successor._drain_scheduled_outbox())
    asyncio.run(successor._drain_scheduled_outbox())
    assert bot.sent == [("15550100", "echo:hi")]
    done = asyncio.run(_executor()._execute_one(_one_shot(2)))
    assert done.delivered is True and len(bot.sent) == 1


def test_recurring_run_repeated_after_a_crash_is_queued_once(live, monkeypatch):
    """A store without atomic claims offers the same run again until it is recorded."""
    monkeypatch.setattr(_handoff, "_CONFIRM_SECONDS", 0)
    live(_gateway(whatsapp=_Bot("whatsapp")))
    job = _job(last_run_at=1700000000.25)
    for _ in range(2):
        asyncio.run(_executor()._execute_one(job))
    assert len(_rows()) == 1
    job.last_run_at += 1  # the next run
    asyncio.run(_executor()._execute_one(job))
    assert len(_rows()) == 2


@pytest.mark.parametrize("step", ["_route", "_open_outbox"])
def test_any_error_before_the_row_exists_leaves_the_send_to_the_caller(live, monkeypatch, step):
    live(_gateway(whatsapp=_Bot("whatsapp")))

    def fail(*args):
        raise KeyError("is_running")

    monkeypatch.setattr(_handoff, step, fail)
    result = asyncio.run(_executor()._execute_one(_job()))
    assert "WHATSAPP_ACCESS_TOKEN" in result.delivery_error  # it went on to its own sender
    assert _rows() == []


def test_slow_channel_delays_no_job_and_no_other_channel(monkeypatch, tmp_path):
    import praisonaiagents.scheduler as scheduler_pkg

    clock = [0.0]
    real_time = time.time
    monkeypatch.setattr(time, "time", lambda: real_time() + clock[0])

    class _Hangs(_Bot):
        async def send_message(self, channel_id, text, thread_id=None):
            self.sent.append((channel_id, text))
            await release.wait()

    store = FileScheduleStore(str(tmp_path / "jobs.json"))
    store.add(_job("telegram:7", command="echo job", last_run_at=1.0))
    monkeypatch.setattr(scheduler_pkg, "get_default_store", lambda: store)
    slow, fast = _Hangs("whatsapp"), _Bot("telegram")
    gw = _gateway(whatsapp=slow, telegram=fast)

    async def until(condition):
        while not condition():
            await asyncio.sleep(0.01)

    async def scenario():
        nonlocal release
        release = asyncio.Event()
        before = asyncio.all_tasks()  # Python 3.11 runs wait_for() in a second task
        await gw._scheduled_outbox.enqueue("a", "whatsapp:1", {"text": "stuck"})
        await gw._scheduled_outbox.enqueue("b", "telegram:8", {"text": "queued"})
        gw._start_scheduler_tick(interval=0.05)
        try:
            await until(lambda: len(fast.sent) >= 2)
            # An outbox claim lapses after five minutes, but this send still runs.
            clock[0] = 400
            await asyncio.sleep(0.3)
            assert slow.sent == [("1", "stuck")]
            release.set()
            await until(lambda: gw._scheduled_outbox.status_for("a") == "sent")
        finally:
            gw._scheduler_task.cancel()
        await until(lambda: asyncio.all_tasks() <= before)  # the drains stop with the tick

    release = None
    asyncio.run(asyncio.wait_for(scenario(), 20))
    assert fast.sent.count(("8", "queued")) == 1 and ("7", "job") in fast.sent
    assert slow.sent == [("1", "stuck")]


def test_a_delivery_and_the_background_drain_never_send_the_same_row():
    class _Slow(_Bot):
        async def send_message(self, channel_id, text, thread_id=None):
            await asyncio.sleep(0.01)
            return await super().send_message(channel_id, text)

    bot = _Slow("whatsapp")
    gw = _gateway(whatsapp=bot)
    target = DeliveryTarget.parse("whatsapp:1")

    async def scenario():
        results = []

        async def deliver():
            for n in range(20):
                results.append(await gw._deliver_scheduled_result(target, str(n), run_key=str(n)))

        task = asyncio.ensure_future(deliver())
        while not task.done():
            await gw._drain_scheduled_outbox()
            await asyncio.sleep(0)
        await task
        return results

    assert asyncio.run(scenario()) == [True] * 20
    assert sorted(bot.sent) == sorted(("1", str(n)) for n in range(20))


@pytest.mark.parametrize("text", ["report", "report " * 40], ids=["short", "split"])
def test_a_send_cut_off_by_a_crash_says_it_may_be_a_duplicate(text):
    async def cut_off(self, channel_id, text, thread_id=None):
        raise asyncio.CancelledError

    # The first gateway dies while the platform has the message.
    bot = _Bot("whatsapp")
    bot.platform_capabilities = SimpleNamespace(max_message_length=200, length_unit="codepoints")
    bot.send_message = cut_off.__get__(bot)
    gw = _gateway(whatsapp=bot)
    payload = {"text": text, "idempotency_key": "k1"}
    asyncio.run(gw._scheduled_outbox.enqueue("k1", "whatsapp:1", payload))
    asyncio.run(gw._scheduled_outbox.enqueue("k2", "whatsapp:1", {**payload, "text": "new", "idempotency_key": "k2"}))
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(gw._drain_outbox(gw._scheduled_outbox, gw.delivery_router, lambda row: True))

    bot = _Bot("whatsapp", fail_times=1)
    bot.platform_capabilities = SimpleNamespace(max_message_length=200, length_unit="codepoints")
    gw = _gateway(whatsapp=bot)
    asyncio.run(gw._drain_scheduled_outbox())
    asyncio.run(gw._drain_scheduled_outbox())

    sent = [text for _, text in bot.sent]
    assert sum("may be a duplicate" in part for part in sent) == (1 if text == "report" else 0)
    assert "new" in sent
    assert "".join(sent).count("report") == text.count("report")


@pytest.mark.parametrize("message", ["429 too many requests", "Flood control exceeded. Retry in 600 seconds"])
def test_long_flood_wait_is_kept_by_the_outbox(monkeypatch, message):
    """The drain must not sleep ten minutes, and must not try again before they are over."""
    from praisonai_bot.bots._outbound_resilience import OutboundResilienceMixin

    clock, tries = [time.time()], []
    monkeypatch.setattr(time, "time", lambda: clock[0])

    class _Flood(RuntimeError):
        retry_after = 600

    class _Flooded(OutboundResilienceMixin, _Bot):
        async def send_message(self, channel_id, text, thread_id=None):
            async def send():
                tries.append(clock[0])
                if len(tries) == 1:
                    raise _Flood(message)
                return SimpleNamespace(message_id="1")

            return await self.deliver_outbound(send, channel_id=channel_id, reply_text=text)

    gw = _gateway(whatsapp=_Flooded("whatsapp"))
    started = clock[0]

    async def scenario():
        await gw._scheduled_outbox.enqueue("k", "whatsapp:1", {"text": "report", "idempotency_key": "k"})
        await asyncio.wait_for(gw._drain_scheduled_outbox(), 5)
        clock[0] += 300
        await asyncio.wait_for(gw._drain_scheduled_outbox(), 5)
        assert len(tries) == 1
        clock[0] += 301

    asyncio.run(scenario())
    # The router's own limiter counts real time, so a later process sends it here.
    asyncio.run(_gateway(whatsapp=gw._channel_bots["whatsapp"])._drain_scheduled_outbox())
    assert [round(t - started) for t in tries] == [0, 601]
    assert [row.status for row in _rows()] == ["sent"]


def test_failed_send_is_logged_and_retried(live, caplog):
    bot = _Bot("whatsapp", fail_times=1)
    gw = live(_gateway(whatsapp=bot))

    result = asyncio.run(_run_with(gw, _job()))
    asyncio.run(gw._drain_scheduled_outbox())

    assert "not connected" in caplog.text
    assert bot.sent == [("15550100", "echo:hi")]
    # The process either saw the failed attempt or the retry that followed it.
    assert result.delivered or "has not sent it yet" in result.delivery_error


def test_hand_over_leaves_a_send_in_progress_alone(live, monkeypatch):
    """Opening the outbox from outside must not mark live sends as crashed."""
    monkeypatch.setattr(_handoff, "_CONFIRM_SECONDS", 0)
    gw = live(_gateway(whatsapp=_Bot("whatsapp")))
    asyncio.run(gw._scheduled_outbox._enqueue_for_send("busy", "whatsapp:1", {"text": "x"}, None))
    asyncio.run(_executor()._execute_one(_job()))
    assert gw._scheduled_outbox.status_for("busy") == "sending"


def test_unusable_outbox_reports_the_usual_error(live, caplog):
    live(_gateway(whatsapp=_Bot("whatsapp")))
    _handoff.outbox_path().write_bytes(b"not a database" * 100)
    result = asyncio.run(_executor()._execute_one(_job()))
    assert "WHATSAPP_ACCESS_TOKEN" in result.delivery_error
    assert "not given to the gateway" in caplog.text


_KEPT_TEXT = f"{_handoff._KEPT_NOTE}\n\necho:hi"


def _busy():
    return standalone._HttpSendError(503, "busy")


@pytest.fixture
def telegram(monkeypatch):
    """This process can send to Telegram itself; each error in ``fail`` makes one send fail."""
    channel = SimpleNamespace(sent=[], fail=[])

    async def send(target, text):
        if channel.fail:
            raise channel.fail.pop(0)
        channel.sent.append((target.channel_id, target.thread_id, text))

    monkeypatch.setitem(standalone._STANDALONE_SENDERS, "telegram", send)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "test")
    return channel


def _run_job(deliver=None, chat=None, thread=None):
    """One run in a process without a gateway; without ``deliver`` it has nothing of its own to send."""
    job = _job(deliver)
    if chat:
        job.delivery.channel_id, job.delivery.thread_id = chat, thread
    return asyncio.run(_executor()._execute_one(job))


def test_temporary_failure_is_kept(telegram):
    telegram.fail = [_busy()]
    executor = _executor()
    result = asyncio.run(executor._execute_one(_job("telegram:7")))
    assert result.status == "succeeded" and result.delivered is False
    assert "HTTP 503: busy" in result.delivery_error and "is kept" in result.delivery_error
    assert executor._runner.run["delivered"] is False
    assert [(row.target, row.status, row.attempts) for row in _rows()] == [("telegram:7", "pending", 0)]


@pytest.mark.parametrize("chat, thread", [("7", None), ("7", "9"), ("!room:example.org", None)])
def test_next_run_sends_a_kept_result_once(telegram, chat, thread):
    telegram.fail = [_busy()]
    _run_job("telegram:7", chat, thread)
    _run_job("telegram:8")
    _run_job()
    assert telegram.sent == [(chat, thread, _KEPT_TEXT), ("8", None, "echo:hi")]
    assert [row.status for row in _rows()] == ["sent"]


def test_kept_result_goes_to_the_account_it_was_for(monkeypatch):
    from praisonai_bot.bots import _registry

    fail, sent = [_busy()], []

    def send(target, text):
        if fail:
            raise fail.pop()
        sent.append((target.channel_id, target.account))

    descriptor = SimpleNamespace(standalone_sender=send)
    monkeypatch.setattr(_registry, "get_platform_descriptor", lambda name: descriptor)
    job = _job("matrix:room")
    job.delivery.account = "work"
    asyncio.run(_executor()._execute_one(job))
    _run_job()
    assert sent == [("room", "work")]


@pytest.mark.parametrize("home_chat, account, targets", [
    ("55", None, ["telegram:55"]), ("55", "Telegram", ["telegram/Telegram:55"]), ("", None, []),
])
def test_result_for_the_home_chat_is_kept_with_its_id(telegram, monkeypatch, home_chat, account, targets):
    monkeypatch.setenv("TELEGRAM_HOME_CHANNEL", home_chat)
    telegram.fail = [_busy()]
    job = _job("telegram")
    job.delivery.account = account
    result = asyncio.run(_executor()._execute_one(job))
    assert [row.target for row in _rows()] == targets
    assert ("is kept" in result.delivery_error) is bool(targets)


def test_home_chat_is_not_used_for_another_account(monkeypatch):
    monkeypatch.setenv("TELEGRAM_HOME_CHANNEL", "55")
    delivery = DeliveryTarget(channel="telegram", account="work")
    assert _handoff._with_target(delivery, "telegram/work")[1] == ""


def test_permanent_failure_keeps_nothing(telegram):
    telegram.fail = [standalone._HttpSendError(403, "forbidden")]
    assert _run_job("telegram:7").delivery_error == "HTTP 403: forbidden"
    assert _rows() == []


def test_failed_notice_is_not_kept(telegram):
    telegram.fail = [_busy()]
    with pytest.raises(standalone._HttpSendError):
        asyncio.run(_executor()._dispatch_delivery(DeliveryTarget.parse("telegram:7"), "notice"))
    assert _rows() == []


def test_handed_over_result_is_left_to_the_gateway(live, monkeypatch):
    monkeypatch.setattr(_handoff, "_CONFIRM_SECONDS", 0)
    live(_gateway(whatsapp=_Bot("whatsapp")))
    asyncio.run(_executor()._execute_one(_job()))
    sent = []
    monkeypatch.setitem(standalone._STANDALONE_SENDERS, "whatsapp", lambda *args: sent.append(args))
    for name in standalone._REQUIRED_ENV["whatsapp"]:
        monkeypatch.setenv(name, "test")
    asyncio.run(_handoff.send_kept())
    assert sent == []
    assert [(row.status, row.attempts) for row in _rows()] == [("pending", 0)]


def test_kept_result_waits_for_a_process_with_credentials(telegram, monkeypatch):
    telegram.fail = [_busy()]
    _run_job("telegram:7")
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN")
    _run_job()
    assert [(row.status, row.attempts) for row in _rows()] == [("pending", 0)]
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "test")
    _run_job()
    assert telegram.sent == [("7", None, _KEPT_TEXT)]


def test_running_gateway_sends_a_kept_result_once(telegram):
    telegram.fail = [_busy()]
    _run_job("telegram:7")
    bot = _Bot("telegram")
    gw = _gateway(telegram=bot)
    asyncio.run(gw._drain_scheduled_outbox())
    asyncio.run(gw._drain_scheduled_outbox())
    _run_job()
    assert bot.sent == [("7", _KEPT_TEXT)]
    assert telegram.sent == []


@pytest.mark.parametrize("thread", [None, "$event:example.org"])
def test_gateway_keeps_a_chat_id_with_colons_whole(telegram, thread):
    telegram.fail = [_busy()]
    _run_job("telegram:7", "!room:example.org", thread)
    sent = []

    class _Rooms(_Bot):
        async def send_message(self, channel_id, text, thread_id=None):
            sent.append((channel_id, thread_id, text))

    asyncio.run(_gateway(telegram=_Rooms("telegram"))._drain_scheduled_outbox())
    assert sent == [("!room:example.org", thread, _KEPT_TEXT)]
    assert [row.status for row in _rows()] == ["sent"]


@pytest.mark.parametrize("bots", [
    {"whatsapp": _Bot("whatsapp")}, {"telegram": _Bot("telegram", running=False)},
], ids=["no-channel", "not-started"])
def test_gateway_that_cannot_send_leaves_a_kept_result_alone(telegram, bots):
    """Its attempts would use up those of the process that can send it."""
    telegram.fail = [_busy()]
    _run_job("telegram:7")
    asyncio.run(_gateway(**bots)._drain_scheduled_outbox())
    assert [(row.status, row.attempts) for row in _rows()] == [("pending", 0)]
    _run_job()
    assert telegram.sent == [("7", None, _KEPT_TEXT)]


def test_kept_result_that_fails_again_waits_before_the_next_try(telegram, monkeypatch):
    clock = [time.time()]
    monkeypatch.setattr(time, "time", lambda: clock[0])
    telegram.fail = [_busy(), _busy()]
    _run_job("telegram:7")
    _run_job()
    _run_job()
    assert telegram.sent == [] and [row.attempts for row in _rows()] == [1]
    clock[0] += 3600
    _run_job()
    assert telegram.sent == [("7", None, _KEPT_TEXT)]


def test_kept_result_waits_as_long_as_the_platform_asked(telegram, monkeypatch):
    clock = [time.time()]
    monkeypatch.setattr(time, "time", lambda: clock[0])
    telegram.fail = [standalone._HttpSendError(429, "slow down", "600")]
    _run_job("telegram:7")
    clock[0] += 590
    _run_job()
    assert telegram.sent == []
    clock[0] += 20
    _run_job()
    assert telegram.sent == [("7", None, _KEPT_TEXT)]


def test_wait_of_a_kept_result_counts_from_the_moment_it_is_stored(telegram, monkeypatch):
    """Another process may look at the outbox as soon as the row is there."""
    telegram.fail = [standalone._HttpSendError(429, "slow down", "600")]
    enqueue = OutboundQueue._sync_enqueue

    def then_drain(self, *args, **kwargs):
        entry = enqueue(self, *args, **kwargs)
        asyncio.run(_handoff.send_kept())
        return entry

    monkeypatch.setattr(OutboundQueue, "_sync_enqueue", then_drain)
    _run_job("telegram:7")
    assert telegram.sent == []
    assert [(row.status, row.attempts) for row in _rows()] == [("failed", 1)]


def test_long_platform_wait_for_a_kept_result_is_left_to_the_outbox(monkeypatch):
    """Sleeping through it would end at the cut-off, and the wait would be lost."""
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "test")
    monkeypatch.setattr(_handoff, "_KEPT_SEND_SECONDS", 2)
    asyncio.run(_handoff.keep_for_later(DeliveryTarget.parse("telegram:7"), "x", _job("telegram:7")))

    def throttled(url, payload):
        raise standalone._HttpSendError(429, "slow down", "600")

    monkeypatch.setattr(standalone, "_post_json", throttled)
    asyncio.run(_handoff.send_kept())
    (row,) = _rows()
    assert row.status == "failed" and "[retry_after: 600]" in row.error


@pytest.mark.parametrize("payload", [
    "[]", "{bad", '{"deliver_to": 5}', '{"deliver_to": {}}',
    '{"deliver_to": {"channel": 5, "channel_id": "9"}}',
    '{"deliver_to": {"channel": "telegram", "channel_id": 9}}',
    '{"deliver_to": {"channel": "telegram", "channel_id": "9", "account": 5}}',
])
@pytest.mark.parametrize("by_gateway", [False, True])
def test_unreadable_row_does_not_block_the_others(telegram, payload, by_gateway):
    telegram.fail = [_busy()]
    _run_job("telegram:7")
    with closing(sqlite3.connect(_handoff.outbox_path())) as conn:
        conn.execute(
            "INSERT INTO outbound_queue(ts, idempotency_key, target, payload) VALUES (1, 'bad', 'telegram:9', ?)",
            (payload,),
        )
        conn.commit()
    bot = _Bot("telegram")
    if by_gateway:
        asyncio.run(_gateway(telegram=bot)._drain_scheduled_outbox())
    else:
        _run_job()
    assert ("7", _KEPT_TEXT) in (bot.sent if by_gateway else [(c, t) for c, _, t in telegram.sent])


def test_one_shot_repeated_after_a_crash_sends_its_kept_result_once(telegram):
    telegram.fail = [_busy()]
    for attempt in (1, 2):
        job = _one_shot(attempt)
        job.delivery = DeliveryTarget.parse("telegram:7")
        result = asyncio.run(_executor()._execute_one(job))
        assert result.delivered is (attempt == 2)
    assert telegram.sent == [("7", None, _KEPT_TEXT)]


def test_kept_results_do_not_hold_up_the_job(telegram, monkeypatch):
    telegram.fail = [_busy()]
    _run_job("telegram:7")
    monkeypatch.setattr(_handoff, "_KEPT_START_SECONDS", 0)
    assert _run_job().status == "succeeded"
    assert [(row.status, row.attempts) for row in _rows()] == [("pending", 0)]

    async def hang(target, text):
        await asyncio.Event().wait()

    monkeypatch.setitem(standalone._STANDALONE_SENDERS, "telegram", hang)
    monkeypatch.setattr(_handoff, "_KEPT_START_SECONDS", 60)
    monkeypatch.setattr(_handoff, "_KEPT_SEND_SECONDS", 0.01)
    assert _run_job().status == "succeeded"
    assert [(row.status, row.attempts) for row in _rows()] == [("failed", 1)]


def test_blocking_plugin_sender_is_cut_off_too(telegram, monkeypatch):
    telegram.fail = [_busy()]
    _run_job("telegram:7")
    release = threading.Event()
    monkeypatch.setitem(standalone._STANDALONE_SENDERS, "telegram", lambda *args: release.wait(10))
    monkeypatch.setattr(_handoff, "_KEPT_SEND_SECONDS", 0.01)

    async def scenario():
        try:
            await _handoff.send_kept()
            return release.is_set(), [(row.status, row.attempts) for row in _rows()]
        finally:
            release.set()

    started = time.monotonic()
    assert asyncio.run(scenario()) == (False, [("failed", 1)])
    assert time.monotonic() - started < 5


def test_slow_kept_results_hold_up_only_one_of_the_due_jobs(monkeypatch):
    clock, calls = [1000.0], []
    monkeypatch.setattr(executor_module, "time", SimpleNamespace(time=time.time, monotonic=lambda: clock[0]))

    async def slow():
        calls.append(clock[0])
        clock[0] += 150

    monkeypatch.setattr(_handoff, "send_kept", slow)
    executor = _executor(lease_seconds=300)

    async def scenario():
        for _ in range(3):
            await executor._execute_one(_job(None))
        clock[0] += 300
        await executor._execute_one(_job(None))

    asyncio.run(scenario())
    assert calls == [1000.0, 1450.0]


@pytest.mark.parametrize("fails", [False, True])
def test_damaged_outbox_does_not_stop_the_job(telegram, caplog, fails):
    path = _handoff.outbox_path()
    path.parent.mkdir(parents=True)
    path.write_bytes(b"not a database" * 100)
    telegram.fail = [_busy()] if fails else []
    result = _run_job("telegram:7")
    assert result.status == "succeeded" and result.delivered is not fails
    assert result.delivery_error == ("HTTP 503: busy" if fails else None)
    assert "Could not send kept scheduled results" in caplog.text


def test_giving_up_is_logged(tmp_path, caplog):
    outbox = OutboundQueue(
        tmp_path / "o.sqlite", max_attempts=1, dead_letter_min_age=0,
        backoff=BackoffPolicy(initial_ms=0),
    )

    async def refuse(target, payload):
        return False

    async def scenario():
        await outbox.enqueue("k", "whatsapp:1", {"text": "x"})
        await outbox.drain(refuse)
        await outbox.drain(refuse)

    asyncio.run(scenario())
    assert outbox.status_for("k") == "permanent_failure"
    assert "Gave up on queued message to whatsapp:1" in caplog.text


def test_scheduler_tick_drains_the_outbox(monkeypatch):
    gw = WebSocketGateway()
    drained = []

    async def drain():
        drained.append(True)

    monkeypatch.setattr(gw, "_drain_scheduled_outbox", drain)

    async def scenario():
        gw._start_scheduler_tick(interval=0.01)
        while not drained:
            await asyncio.sleep(0.01)
        gw._scheduler_task.cancel()

    asyncio.run(asyncio.wait_for(scenario(), 20))


# ── the user can reply to a result that was sent from the queue ──


def _session_of(bot):
    """Give ``bot`` a session manager and return the conversation of a chat."""
    from praisonai_bot.bots._session import BotSessionManager

    bot._session = BotSessionManager(platform=bot.platform)
    return lambda chat: [
        (turn["role"], turn["content"]) for turn in bot._session._histories.get(chat, [])
    ]


async def _drain_until_sent(gw):
    for _ in range(200):
        await gw._drain_scheduled_outbox()
        if all(row.status == "sent" for row in _rows()):
            return
        await asyncio.sleep(0.01)
    raise AssertionError([(row.status, row.error) for row in _rows()])


@pytest.mark.parametrize("fail_times", [0, 1], ids=["sent-at-once", "sent-from-the-queue"])
@pytest.mark.parametrize("continuable", [True, False])
@pytest.mark.parametrize("author, turn", [
    ("agent", ("assistant", "report")), ("external", ("user", "[cron] report")),
])
def test_a_sent_result_joins_its_conversation_once(fail_times, continuable, author, turn):
    bot = _Bot("whatsapp", fail_times=fail_times)
    gw, history = _gateway(whatsapp=bot), _session_of(bot)
    target = DeliveryTarget(channel="whatsapp", channel_id="15550100", continuable=continuable)

    expected = [turn] if continuable else []

    async def deliver():
        first = await gw._deliver_scheduled_result(target, "report", author, run_key="j:1")
        assert first is (fail_times == 0)
        await _drain_until_sent(gw)
        await asyncio.sleep(0.05)  # the gateway adds the turn on its own loop
        assert history("15550100") == expected
        # The same run again, as after a crash: it was sent, so nothing changes.
        assert await gw._deliver_scheduled_result(target, "report", author, run_key="j:1") is True
        await asyncio.sleep(0.05)

    asyncio.run(deliver())
    assert bot.sent == [("15550100", "report")]
    assert history("15550100") == expected


@pytest.mark.parametrize("target", ["whatsapp:15550100", "whatsapp"], ids=["chat", "home-chat"])
def test_a_result_from_another_process_joins_its_conversation(live, monkeypatch, target):
    monkeypatch.setenv("WHATSAPP_HOME_CHANNEL", "15550100")
    bot = _Bot("whatsapp")
    gw = live(_gateway(whatsapp=bot))
    history = _session_of(bot)

    async def run():
        await _run_with(gw, _job(target))
        await asyncio.sleep(0.05)

    asyncio.run(run())
    assert history("15550100") == [("assistant", "echo:hi")]


def test_a_kept_result_that_the_gateway_sends_joins_its_conversation(telegram):
    telegram.fail = [_busy()]
    _run_job("telegram:7")
    bot = _Bot("telegram")
    gw, history = _gateway(telegram=bot), _session_of(bot)

    async def send():
        await _drain_until_sent(gw)
        await asyncio.sleep(0.05)

    asyncio.run(send())
    assert history("7") == [("assistant", _KEPT_TEXT)]


@pytest.mark.parametrize("conversation", [None, {"channel": "whatsapp"}, "broken"])
def test_a_row_without_a_usable_conversation_is_sent_once(conversation):
    """Rows of notices and of older versions have none; an error must not repeat the send."""
    bot = _Bot("whatsapp")
    gw, history = _gateway(whatsapp=bot), _session_of(bot)
    payload = {"text": "report", "idempotency_key": "k"}
    if conversation is not None:
        payload["conversation"] = conversation

    async def send():
        await gw.scheduled_outbox.enqueue("k", "whatsapp:15550100", payload)
        await _drain_until_sent(gw)
        await gw._drain_scheduled_outbox()
        await asyncio.sleep(0.05)

    asyncio.run(send())
    assert bot.sent == [("15550100", "report")]
    assert history("15550100") == []
