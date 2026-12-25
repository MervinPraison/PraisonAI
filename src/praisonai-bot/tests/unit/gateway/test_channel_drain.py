"""A planned stop lets a channel's running turns answer (Refs #7956)."""

import asyncio
import threading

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
