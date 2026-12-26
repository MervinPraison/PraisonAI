"""A message hook that takes its time holds up no event loop, and no message is lost or reordered."""

import asyncio
import threading
import time
from types import SimpleNamespace

import pytest

from praisonai_bot.bots.signal import SignalBot
from praisonaiagents.bots import BotConfig
from praisonaiagents.hooks import HookEvent, HookRegistry, HookResult, HookRunner

EVENTS = [HookEvent.MESSAGE_RECEIVED, HookEvent.MESSAGE_SENDING, HookEvent.MESSAGE_SENT]


class _Session:
    def __init__(self):
        self.prompts = []

    async def chat(self, agent, user_id, text, **kwargs):
        self.prompts.append(text)
        return f"answer to {text}"


def _bot(event, hook, timeout=None, cls=SignalBot):
    registry = HookRegistry()
    registry.register_function(event, hook, name="hook", **({"timeout": timeout} if timeout else {}))
    agent = SimpleNamespace(_hook_runner=HookRunner(registry))
    bot = cls(account="+1999", agent=agent, config=BotConfig(allowed_users=[f"+{i}" for i in range(20)]))
    bot._session = _Session()
    bot.sent = []

    async def send_message(chat_id, content, **kwargs):
        bot.sent.append((chat_id, content))

    bot.send_message = send_message
    return bot


def _receive(bot, text, source="+1"):
    return bot._handle_envelope({"source": source, "dataMessage": {"message": text}})


@pytest.mark.parametrize("event", EVENTS)
def test_the_loop_goes_on_while_a_hook_waits(event):
    entered, release = threading.Event(), threading.Event()

    def hook(data):
        entered.set()
        assert release.wait(5)

    async def run():
        bot = _bot(event, hook)
        turn = asyncio.create_task(_receive(bot, "hi"))
        while not entered.is_set() and not turn.done():
            await asyncio.sleep(0.01)
        waiting = not turn.done()
        release.set()
        await turn
        return waiting, bot.sent

    assert asyncio.run(run()) == (True, [("+1", "answer to hi")])


@pytest.mark.parametrize("event", EVENTS)
def test_many_chats_at_once_lose_nothing(event):
    running = []

    def hook(data):
        running.append(1)
        assert len(running) == 1  # hooks never ran side by side
        time.sleep(0.02)
        running.pop()

    async def run():
        bot = _bot(event, hook, timeout=0.2)
        await asyncio.gather(*(_receive(bot, "hi", f"+{i}") for i in range(20)))
        return len(bot.sent)

    assert asyncio.run(run()) == 20


def test_a_burst_goes_on_together_and_in_order():
    async def run():
        bot, times = _bot(HookEvent.MESSAGE_RECEIVED, lambda data: time.sleep(0.1)), []

        async def chat(agent, user_id, text, **kwargs):
            times.append((time.monotonic(), text))

        bot._session.chat = chat
        await asyncio.gather(*(_receive(bot, text) for text in ("one", "two", "three")))
        return times, bot._inbound_hooks

    times, left = asyncio.run(run())
    assert [text for _, text in times] == ["one", "two", "three"] and not left
    assert times[-1][0] - times[0][0] < 0.09


def test_a_hook_can_use_the_loop_of_the_bot():
    async def run():
        loop = asyncio.get_running_loop()

        async def allowed():
            return True

        def hook(data):
            if not asyncio.run_coroutine_threadsafe(allowed(), loop).result(1):
                return HookResult.deny("no")

        bot = _bot(HookEvent.MESSAGE_RECEIVED, hook)
        await _receive(bot, "hello")
        return bot._session.prompts

    assert asyncio.run(run()) == ["hello"]


def test_a_hook_can_send_a_message_itself():
    async def run():
        async def hook(data):
            if data.content != "note":
                await bot.afire_message_sending("+1", "note")

        bot = _bot(HookEvent.MESSAGE_SENDING, hook, timeout=1)
        await _receive(bot, "hi")
        return bot.sent

    assert asyncio.run(run()) == [("+1", "answer to hi")]


def test_hooks_still_block_and_rewrite():
    async def hook(data):
        if data.content.endswith("bad"):
            return HookResult.deny("no")
        return HookResult(decision="allow", modified_input={"content": "[clean]"})

    async def run(event):
        bot = _bot(event, hook)
        await _receive(bot, "bad")
        await _receive(bot, "secret")
        return bot

    assert asyncio.run(run(HookEvent.MESSAGE_RECEIVED))._session.prompts == ["[clean]"]
    assert asyncio.run(run(HookEvent.MESSAGE_SENDING)).sent == [("+1", "[clean]")]


def test_an_adapter_with_its_own_gate_keeps_it():
    class Own(SignalBot):
        def fire_message_received(self, message):
            return {"content": message.content, "drop": message.content == "spam"}

    async def run():
        bot = _bot(HookEvent.MESSAGE_RECEIVED, lambda data: None, cls=Own)
        await _receive(bot, "spam")
        await _receive(bot, "hi")
        return bot._session.prompts

    assert asyncio.run(run()) == ["hi"]
