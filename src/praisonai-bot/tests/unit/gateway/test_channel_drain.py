"""A planned stop lets a channel's running turns answer (Refs #7956)."""

import asyncio
import json
import threading
import time
from types import SimpleNamespace

import pytest

from praisonai_bot.bots._session import RESTART_NOTICE, BotSessionManager
from praisonai_bot.bots.botos import BotOS
from praisonai_bot.gateway.server import WebSocketGateway


class _Agent:
    name = "a"

    def __init__(self):
        self.chat_history = []
        self.prompts = []
        self.started = threading.Event()
        self.finish = threading.Event()

    def chat(self, prompt, **kwargs):
        self.prompts.append(prompt)
        self.started.set()
        self.finish.wait(10)
        return "the answer"


class _Channel:
    """Sends the reply after ``chat()`` returns, as the adapters do."""

    platform = "discord"

    def __init__(self, attr):
        self.agent, self.sent = _Agent(), []
        self.session = BotSessionManager(platform="discord", ingress_journal=None)
        setattr(self, attr, self.session)

    async def receive(self, text, message_id):
        reply = await self.session.chat(self.agent, "u1", text, message_id=message_id)
        await asyncio.sleep(0.2)
        self.sent.append(reply)

    async def stop(self):
        pass


async def _stop_gateway(channel):
    gateway = WebSocketGateway()
    gateway._channel_bots = {"chat": channel}
    await gateway.stop_channels(drain_timeout=8)


async def _restart_channel(channel):
    gateway = WebSocketGateway()
    gateway._channel_bots = {"chat": channel}
    await gateway._restart_channel("chat", {}, drain_timeout=8)


async def _stop_botos(channel):
    botos = BotOS()
    botos._bots = {"chat": channel}
    botos._is_running = True
    await botos.stop(drain_timeout=8)


@pytest.mark.parametrize("attr", ["_session", "_session_mgr"])
@pytest.mark.parametrize("stop", [_stop_gateway, _restart_channel, _stop_botos])
def test_running_turn_answers_and_new_message_is_told(stop, attr, monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))

    async def run():
        channel = _Channel(attr)
        turn = asyncio.create_task(channel.receive("question", "1"))
        await asyncio.to_thread(channel.agent.started.wait, 5)
        stopping = asyncio.create_task(stop(channel))
        await asyncio.sleep(0.3)
        assert not stopping.done()
        await channel.receive("another", "2")
        channel.agent.finish.set()
        await stopping
        # What was sent by now is all that leaves: the process ends here.
        sent = list(channel.sent)
        turn.cancel()
        return sent, channel.agent.prompts

    sent, prompts = asyncio.run(run())
    assert sent == [RESTART_NOTICE, "the answer"]
    assert len(prompts) == 1


def test_idle_and_stuck_channels(skip_waits):
    async def run(in_flight):
        session = BotSessionManager()
        session._in_flight.update(in_flight)
        loop = asyncio.get_running_loop()
        start = loop.time()
        return await session.drain(3), loop.time() - start

    running, took = asyncio.run(run({}))
    assert running == 0 and took < 0.5
    running, took = asyncio.run(run({"u1": 1}))
    assert running == 1 and 2.9 < took < 3.5


def test_turn_that_waits_for_a_run_slot_still_answers(monkeypatch, tmp_path):
    from praisonai_bot.bots._admission import build_admission_gate

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))

    async def run():
        gate = build_admission_gate(max_concurrent_runs=1, queue_depth=5)
        channels = {"a": _Channel("_session"), "b": _Channel("_session")}
        gateway = WebSocketGateway()
        gateway._channel_bots = dict(channels)
        for channel in channels.values():
            channel.session._admission_gate = gate
        tasks = [asyncio.create_task(channels["a"].receive("first", "1"))]
        await asyncio.to_thread(channels["a"].agent.started.wait, 5)
        tasks.append(asyncio.create_task(channels["b"].receive("second", "2")))
        await asyncio.sleep(0.2)
        assert gateway._probe_idle_facts()[0] == 2  # not idle in the middle of a turn
        stopping = asyncio.create_task(gateway.stop_channels(drain_timeout=8))
        await asyncio.sleep(1.5)
        channels["a"].agent.finish.set()
        channels["b"].agent.finish.set()
        await stopping
        assert gateway._probe_idle_facts()[0] == 0
        sent = [list(channel.sent) for channel in channels.values()]
        await asyncio.gather(*tasks)
        return sent

    assert asyncio.run(run()) == [["the answer"], ["the answer"]]


@pytest.mark.parametrize("drain_timeout", [None, 5])
def test_telegram_stops_fetching_before_it_waits_for_its_turns(drain_timeout):
    """A message fetched after that would be marked as read and never answered."""
    pytest.importorskip("telegram")
    from praisonai_bot.bots.telegram import TelegramBot

    calls = []

    class _Part:
        def __init__(self, name):
            self.name, self.running = name, True

        async def stop(self):
            calls.append(self.name)
            self.running = False

        async def shutdown(self):
            calls.append("shutdown")

    bot = TelegramBot(token="123:abc")
    bot._application = _Part("turns")
    bot._application.updater = _Part("fetching")
    bot._is_running = True
    gateway = WebSocketGateway()
    gateway._channel_bots = {"tg": bot}

    asyncio.run(gateway.stop_channels(drain_timeout=drain_timeout))
    assert calls == ["fetching", "turns", "shutdown"]
    assert not bot._session._draining


@pytest.fixture
def telegram_channel(monkeypatch, tmp_path):
    """A gateway with a running Telegram channel, real dispatch over a fake request."""
    pytest.importorskip("telegram")
    from praisonaiagents.bots import BotConfig
    from praisonai_bot.bots.telegram import TelegramBot
    from telegram.ext import Application
    from telegram.request import BaseRequest

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    api = SimpleNamespace(updates=[], sent=[], threads=[])

    class _Request(BaseRequest):
        read_timeout = 5

        async def initialize(self):
            pass

        async def shutdown(self):
            pass

        async def do_request(self, url, method, request_data=None, **kwargs):
            name, result = url.rsplit("/", 1)[1], True
            if name == "getMe":
                result = {"id": 1, "is_bot": True, "first_name": "B", "username": "b_bot"}
            elif name == "getUpdates":
                await asyncio.sleep(0.01)
                result, api.updates = api.updates, []
            elif name == "sendMessage":
                api.sent.append(request_data.parameters["text"])
                api.threads.append(request_data.parameters.get("message_thread_id"))
                result = {"message_id": 9, "date": 1, "chat": {"id": 5, "type": "private"}}
            return 200, json.dumps({"ok": True, "result": result}).encode()

    builder = Application.builder
    monkeypatch.setattr(Application, "builder", staticmethod(
        lambda: builder().request(_Request()).get_updates_request(_Request())))

    async def start():
        agent = _Agent()
        bot = TelegramBot(token="1:x", agent=agent, config=BotConfig(
            token="1:x", allowed_users=["5"], polling_interval=0.01, typing_indicator=False))
        gateway = WebSocketGateway()
        gateway._agents = {"default": agent}
        gateway._routing_rules = {"tg": {"default": "default"}}
        gateway._channel_bots = {"tg": bot}
        gateway._channel_tasks = {
            "tg": asyncio.create_task(gateway._start_telegram_bot_polling("tg", bot))}
        api.updates.append({"update_id": 1, "message": {
            "message_id": 1, "date": int(time.time()), "text": "question",
            "chat": {"id": 5, "type": "private"},
            "from": {"id": 5, "is_bot": False, "first_name": "A"},
        }})
        assert await asyncio.to_thread(agent.started.wait, 5)
        return gateway, agent, api

    return start


def test_telegram_reload_gives_a_running_turn_its_drain_time(telegram_channel, monkeypatch):
    # A channel that is torn down gets five seconds. Make that short here.
    wait_for = asyncio.wait_for
    monkeypatch.setattr(asyncio, "wait_for", lambda task, timeout: wait_for(
        task, 0.2 if timeout == 5.0 else timeout))

    async def run():
        gateway, agent, api = await telegram_channel()
        restart = asyncio.create_task(gateway._restart_channel("tg", {}, drain_timeout=8))
        await asyncio.sleep(1)
        agent.finish.set()
        await restart
        return api.sent

    assert asyncio.run(run()) == ["the answer"]


@pytest.mark.parametrize("how", ["stop", "reload"])
def test_telegram_turn_is_cut_when_the_drain_time_is_over(telegram_channel, how):
    async def run():
        gateway, agent, api = await telegram_channel()
        start = time.monotonic()
        if how == "stop":
            await gateway.stop_channels(drain_timeout=0.5)
        else:
            await gateway._restart_channel("tg", {}, drain_timeout=0.5)
        took = time.monotonic() - start
        agent.finish.set()
        await asyncio.sleep(0.2)
        return took, api.sent

    took, sent = asyncio.run(run())
    assert took < 3 and sent == [RESTART_NOTICE]


def test_every_waiting_telegram_chat_and_topic_is_told_once(telegram_channel):
    """Two messages of one chat wait behind the running turn: a reply and one in a topic."""
    async def run():
        gateway, agent, api = await telegram_channel()
        for number, topic in ((2, {"message_thread_id": 1}), (3, {"message_thread_id": 7, "is_topic_message": True})):
            api.updates.append({"update_id": number, "message": {
                "message_id": number, "date": int(time.time()), "text": f"stop {number}",
                "chat": {"id": 5, "type": "private"}, **topic,
                "from": {"id": 5, "is_bot": False, "first_name": "A"},
            }})
        bot = gateway._channel_bots["tg"]
        while len(bot._unanswered) < 3:
            await asyncio.sleep(0.01)
        await gateway.stop_channels(drain_timeout=0.3)
        agent.finish.set()
        await asyncio.sleep(0.2)
        return api, bot._unanswered

    api, unanswered = asyncio.run(run())
    assert api.sent == [RESTART_NOTICE] * 2
    assert sorted(api.threads, key=str) == [7, None]
    assert unanswered == {}
