"""A scheduled result reaches the chat that its ``deliver`` token names."""

import asyncio
from types import SimpleNamespace

import pytest

from praisonaiagents.scheduler import FileScheduleStore, ScheduleRunner
from praisonaiagents.scheduler.models import DeliveryTarget, Schedule, ScheduleJob
from praisonaiagents.tools import schedule_tools
from praisonai_bot.gateway.server import WebSocketGateway
from praisonai_bot.scheduler import _standalone_sender as standalone
from praisonai_bot.scheduler.executor import ScheduledAgentExecutor

HOMES = {"telegram": {"home_channel": "10", "aliases": {"ops-alerts": "11"}}, "slack": {"home_channel": "C1"}}


class _Bot:
    def __init__(self, platform, sent):
        self.platform, self.sent = platform, sent

    async def send_message(self, chat, text, thread_id=None):
        self.sent.append((self.platform, chat, thread_id))
        return SimpleNamespace(message_id="1")


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / ".praisonai"))
    for name in standalone._STANDALONE_SENDERS:
        monkeypatch.delenv(f"{name.upper()}_HOME_CHANNEL", raising=False)
    for names in standalone._REQUIRED_ENV.values():
        for name in names:
            monkeypatch.delenv(name, raising=False)


def _gateway(sent, channels=None):
    gw = WebSocketGateway()
    gw._channel_bots.update(telegram=_Bot("telegram", sent), slack=_Bot("slack", sent))
    gw._loaded_config = {"channels": HOMES if channels is None else channels}
    return gw


def _run(delivery, handler=None, reply="the report", policy=None, **job):
    class _Runner:
        def mark_run(self, *a, **k):
            pass

    def chat(message):
        if reply is None:
            raise RuntimeError("boom")
        return reply

    executor = ScheduledAgentExecutor(
        runner=_Runner(), agent_resolver=lambda _id: SimpleNamespace(chat=chat),
        delivery_handler=handler, run_policy=policy,
    )
    job = ScheduleJob(
        name="j", schedule=Schedule(kind="every", every_seconds=1), message="hi",
        delivery=delivery, last_run_at=5.0, **job,
    )
    return asyncio.run(executor._execute_one(job))


@pytest.mark.parametrize("token, expected", [
    ("telegram:123", [("telegram", "123", None)]),
    ("telegram:123:7", [("telegram", "123", "7")]),
    ("origin", [("slack", "C9", None)]),
    ("telegram", [("telegram", "10", None)]),
    ("ops-alerts", [("telegram", "11", None)]),
    ("all", [("telegram", "10", None), ("slack", "C1", None)]),
])
@pytest.mark.parametrize("stored", ["old", "parsed"])
def test_gateway_sends_to_the_named_chat(token, expected, stored):
    # Jobs saved before this fix hold only the token, with no channel.
    delivery = DeliveryTarget(deliver=token) if stored == "old" else DeliveryTarget.parse(token)
    sent = []
    result = _run(
        delivery, _gateway(sent)._deliver_scheduled_result,
        origin=DeliveryTarget(channel="slack", channel_id="C9"),
    )
    assert (result.delivered, result.delivery_error, sent) == (True, None, expected)


@pytest.mark.parametrize("token", ["nobody", "all", "origin"])
def test_a_token_without_a_chat_is_a_delivery_error(token):
    sent = []
    result = _run(DeliveryTarget.parse(token), _gateway(sent, channels={})._deliver_scheduled_result)
    assert result.status == "succeeded" and result.delivered is False
    assert token in result.delivery_error
    assert sent == []


def test_home_chat_can_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("TELEGRAM_HOME_CHANNEL", "77")
    sent = []
    gw = _gateway(sent, channels={})
    gw._channel_bots["mybot"] = gw._channel_bots.pop("telegram")  # a channel with its own name
    assert _run(DeliveryTarget.parse("telegram"), gw._deliver_scheduled_result).delivered
    assert sent == [("telegram", "77", None)]


def test_one_working_chat_is_enough_for_all():
    sent = []
    gw = _gateway(sent)

    async def fail(chat, text, thread_id=None):
        return False

    gw._channel_bots["telegram"].send_message = fail
    result = _run(DeliveryTarget.parse("all"), gw._deliver_scheduled_result)
    assert result.delivered is True and sent == [("slack", "C1", None)]


def test_failure_notice_follows_a_token():
    policy = pytest.importorskip("praisonai.scheduler.run_policy").RunPolicy()
    sent = []
    result = _run(
        DeliveryTarget.parse("slack:C5"), _gateway(sent)._deliver_scheduled_result, reply=None,
        policy=policy, failure_delivery=DeliveryTarget(deliver="telegram:9"),
    )
    assert result.status == "failed" and sent == [("telegram", "9", None)]


def test_session_and_opt_out_survive():
    seen = []

    async def handler(delivery, text):
        seen.append(delivery)

    delivery = DeliveryTarget(deliver="telegram:1", session_id="s", continuable=False)
    _run(delivery, handler)
    assert (seen[0].channel_id, seen[0].session_id, seen[0].continuable) == ("1", "s", False)
    assert delivery.channel == ""  # the saved job is not changed


def test_all_without_a_gateway(monkeypatch):
    sent = []
    for name in ("telegram", "slack"):
        monkeypatch.setenv(f"{name.upper()}_HOME_CHANNEL", f"home-{name}")
        monkeypatch.setenv(standalone._REQUIRED_ENV[name][0], "t")

        async def send(target, text):
            sent.append((target.channel, target.channel_id))

        monkeypatch.setitem(standalone._STANDALONE_SENDERS, name, send)
    assert _run(DeliveryTarget(deliver="all")).delivered is True
    assert sent == [("telegram", "home-telegram"), ("slack", "home-slack")]


def test_schedule_add_saves_the_parts_of_the_token(tmp_path):
    store = FileScheduleStore(str(tmp_path / "jobs.json"))
    schedule_tools.set_store(store)
    try:
        schedule_tools.schedule_add(
            "brief", "daily", message="hi", deliver="telegram:123:7", session_id="s", continuable=False,
        )
    finally:
        schedule_tools.set_store(None)
    assert store.list()[0].delivery == DeliveryTarget(
        channel="telegram", channel_id="123", thread_id="7", session_id="s",
        deliver="telegram:123:7", continuable=False,
    )


def test_all_keeps_a_result_for_each_chat_that_could_not_be_reached(monkeypatch):
    from praisonai_bot.scheduler import _handoff

    for name in ("telegram", "slack"):
        monkeypatch.setenv(f"{name.upper()}_HOME_CHANNEL", f"home-{name}")
        monkeypatch.setenv(standalone._REQUIRED_ENV[name][0], "t")

        async def send(target, text):
            raise ConnectionError("connection reset")

        monkeypatch.setitem(standalone._STANDALONE_SENDERS, name, send)
    _handoff.outbox_path().parent.mkdir(parents=True, exist_ok=True)

    result = _run(DeliveryTarget(deliver="all"))

    assert result.delivered is False and result.delivery_error.count("is kept") == 2
    rows = _handoff._open_outbox().list()
    assert sorted(row.target for row in rows) == ["slack:home-slack", "telegram:home-telegram"]
