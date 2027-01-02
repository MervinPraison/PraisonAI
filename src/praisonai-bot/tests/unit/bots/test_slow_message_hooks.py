"""A message hook that takes its time holds up no event loop, and no message is lost or reordered."""

import asyncio
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

import praisonai_bot
from praisonai_bot.bots._session import RESTART_NOTICE
from praisonai_bot.bots.signal import SignalBot
from praisonaiagents.bots import BotChannel, BotConfig, BotMessage, BotUser
from praisonaiagents.hooks import HookEvent, HookRegistry, HookResult, HookRunner

EVENTS = [HookEvent.MESSAGE_RECEIVED, HookEvent.MESSAGE_SENDING, HookEvent.MESSAGE_SENT]


class _Session:
    def __init__(self):
        self.prompts = []

    async def chat(self, agent, user_id, text, **kwargs):
        self.prompts.append(text)
        return f"answer to {text}"


class _Agent:
    chat_history = ()

    def chat(self, prompt):
        return f"answer to {prompt}"


def _agent(event, hook, **options):
    registry = HookRegistry()
    registry.register_function(event, hook, name="hook", **options)
    agent = _Agent()
    agent._hook_runner = HookRunner(registry, default_timeout=1)
    return agent


def _bot(event, hook, cls=SignalBot, **options):
    agent = _agent(event, hook, **options)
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
def test_many_chats_of_two_agents_lose_nothing(event):
    running, side_by_side = [], []

    def hook(data):
        running.append(1)
        side_by_side.append(len(running))
        time.sleep(0.01)
        running.pop()

    async def run():
        first, second = _bot(event, hook), _bot(event, hook)
        second._agent._hook_runner = HookRunner(first._agent._hook_runner.registry)  # as the default registry
        await asyncio.gather(*(_receive(bot, "hi", f"+{i}") for i in range(10) for bot in (first, second)))
        return len(first.sent), len(second.sent)

    assert asyncio.run(run()) == (10, 10)
    assert side_by_side == [1] * 20


def _whatsapp(hook, debounce_ms, event=HookEvent.MESSAGE_RECEIVED):
    from praisonai_bot.bots.whatsapp import WhatsAppBot

    bot = WhatsAppBot(token="t", phone_number_id="1", agent=_agent(event, hook, timeout=10),
                      config=BotConfig(debounce_ms=debounce_ms))
    bot._session_mgr = _Session()

    async def send_message(chat_id, content, **kwargs):
        bot.sent.append(content)
        bot.answered.set()

    bot.send_message, bot.sent, bot.answered = send_message, [], threading.Event()
    return bot


async def _webhook(bot, *messages):
    await bot._process_webhook_data({"entry": [{"changes": [{"value": {"messages": [
        {"type": "text", "from": sender, "id": text, "text": {"body": text}} for sender, text in messages]}}]}]})


async def _write(bot, *messages):
    """Each message comes in a webhook of its own, one right after the other."""
    await asyncio.gather(*(_webhook(bot, message) for message in messages))


def test_debounce_joins_messages_that_waited_for_their_hooks():
    async def run():
        bot = _whatsapp(lambda data: time.sleep(0.1), debounce_ms=50)
        await _write(bot, ("1", "one"), ("1", "two"), ("1", "three"))
        return bot

    bot = asyncio.run(run())
    assert bot._session_mgr.prompts == ["one\ntwo\nthree"] and not bot._inbound_hooks


def test_debounce_joins_a_message_that_comes_during_the_hook_of_an_earlier_one():
    async def run():
        loop, third = asyncio.get_running_loop(), []

        def hook(data):
            if data.content == "two":
                third.append(asyncio.run_coroutine_threadsafe(_write(bot, ("1", "three")), loop))
            time.sleep(0.2)  # longer than the window

        bot = _whatsapp(hook, debounce_ms=100)
        await _write(bot, ("1", "one"), ("1", "two"))
        await asyncio.wrap_future(third[0])
        return bot._session_mgr.prompts

    assert asyncio.run(run()) == ["one\ntwo\nthree"]


@pytest.mark.parametrize("album_only", [False, True])
@pytest.mark.asyncio
async def test_a_late_hook_does_not_extend_an_earlier_burst(monkeypatch, album_only):
    from types import SimpleNamespace

    bot = _whatsapp(lambda data: None, debounce_ms=0 if album_only else 5)
    if album_only:
        bot._album = SimpleNamespace(_window_s=0.025)
    first_started, late_started = asyncio.Event(), asyncio.Event()
    finish_first, finish_late = asyncio.Event(), asyncio.Event()

    async def hook(_event, message):
        if message.content == "first":
            first_started.set()
            await finish_first.wait()
        else:
            late_started.set()
            await finish_late.wait()
        return {}

    async def receive(text):
        message = BotMessage(
            message_id=text, content=text, sender=BotUser(user_id="1"),
            channel=BotChannel(channel_id="group"),
        )
        if album_only:
            message._inbound_media_group_id = "album"
        return await bot.afire_message_received(message)

    monkeypatch.setattr(bot, "_fire_off_loop", hook)
    first = asyncio.create_task(receive("first"))
    await first_started.wait()
    await asyncio.sleep(0.05)
    late = asyncio.create_task(receive("late"))
    await late_started.wait()
    try:
        finish_first.set()
        await asyncio.wait_for(asyncio.shield(first), timeout=1)
        assert not late.done()
    finally:
        finish_late.set()
        await asyncio.gather(first, late)


@pytest.mark.asyncio
async def test_album_hook_enrollment_has_a_total_deadline(monkeypatch):
    from types import SimpleNamespace
    from praisonai_bot.bots import _protocol_mixin

    now = 0.0
    monkeypatch.setattr(_protocol_mixin, "asyncio", SimpleNamespace(
        get_running_loop=lambda: SimpleNamespace(time=lambda: now),
        Event=asyncio.Event, sleep=asyncio.sleep,
    ))
    bot = _whatsapp(lambda data: None, debounce_ms=0)
    bot._album = SimpleNamespace(_window_s=1.0, _max_items=2)
    entered = [asyncio.Event() for _ in range(4)]
    release_first, release_last = asyncio.Event(), asyncio.Event()

    async def hook(_event, message):
        index = int(message.content)
        entered[index].set()
        await (release_last if index == 3 else release_first).wait()
        return {}

    monkeypatch.setattr(bot, "_fire_off_loop", hook)
    tasks = []
    try:
        for index in range(4):
            now = index * 0.75
            message = BotMessage(
                message_id=str(index), content=str(index), sender=BotUser(user_id="1"),
                channel=BotChannel(channel_id="group"),
            )
            message._inbound_media_group_id = "album"
            tasks.append(asyncio.create_task(bot.afire_message_received(message)))
            await asyncio.wait_for(entered[index].wait(), timeout=1)

        release_first.set()
        await asyncio.wait_for(asyncio.shield(asyncio.gather(*tasks[:3])), timeout=1)
        assert not tasks[-1].done()
    finally:
        release_first.set()
        release_last.set()
        await asyncio.gather(*tasks)
    assert not bot._inbound_hooks


@pytest.mark.parametrize("debounce_ms, first, sender", [(0, "one", "1"), (50, "one", "2"), (50, "stop", "1")])
def test_an_answer_does_not_wait_for_the_hook_of_a_later_message(debounce_ms, first, sender):
    async def run():
        bot = _whatsapp(lambda data: data.content != "two" or bot.answered.wait(5), debounce_ms)
        await _write(bot, ("1", first), (sender, "two"))
        return bot._session_mgr.prompts

    assert asyncio.run(run()) == [first, "two"]


def test_messages_go_on_in_order_and_do_not_wait_for_other_people_in_the_group():
    async def run():
        release, done = threading.Event(), []
        bot = _whatsapp(lambda data: data.content != "slow" or release.wait(5), debounce_ms=50)

        async def receive(sender, text):
            await bot.afire_message_received(BotMessage(
                message_id=text, content=text, sender=BotUser(user_id=sender), channel=BotChannel(channel_id="group")))
            done.append(text)

        *own, other = (asyncio.create_task(receive(*args)) for args in (("1", "one"), ("1", "two"), ("2", "slow")))
        await asyncio.wait(own, timeout=3)
        before = list(done)
        release.set()
        await asyncio.gather(*own, other)
        return before

    assert asyncio.run(run()) == ["one", "two"]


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


def _on_the_loop_of_the_bot(send, loop):
    asyncio.run_coroutine_threadsafe(send, loop).result(5)


def _on_a_thread_of_its_own(send, loop):
    with ThreadPoolExecutor(1) as pool:
        pool.submit(asyncio.run, send).result(5)


@pytest.mark.parametrize("deliver", [_on_the_loop_of_the_bot, _on_a_thread_of_its_own])
def test_a_hook_can_send_a_message_itself(deliver):
    checked = []

    async def run():
        loop = asyncio.get_running_loop()

        def hook(data):
            checked.append(data.content)
            if data.content != "note":
                deliver(bot.afire_message_sending("+1", "note"), loop)

        bot = _bot(HookEvent.MESSAGE_SENDING, hook)
        await _receive(bot, "hi")
        return bot.sent

    assert asyncio.run(run()) == [("+1", "answer to hi")]
    assert checked == ["answer to hi", "note"]


def test_a_sent_hook_that_never_ends_holds_up_later_hooks_for_a_limited_time():
    release = threading.Event()

    async def hook(data):
        release.wait(30)  # its own limit cannot end this, but the runner gives up on it

    async def run():
        bot = _bot(HookEvent.MESSAGE_SENT, hook, timeout=0.1)
        await asyncio.wait_for(asyncio.gather(_receive(bot, "one"), _receive(bot, "two", "+2")), 15)

    try:
        asyncio.run(run())
    finally:
        release.set()


@pytest.mark.parametrize("event, debounce_ms, replies", [
    # Both messages of the chat are turned away, and one notice says so.
    (HookEvent.MESSAGE_RECEIVED, 0, [RESTART_NOTICE]),
    (HookEvent.MESSAGE_RECEIVED, 60_000, [RESTART_NOTICE]),
    (HookEvent.MESSAGE_SENT, 0, ["answer to early", RESTART_NOTICE]),
], ids=["received", "received-debounce", "sent"])
def test_a_shutdown_waits_for_a_running_hook_and_tells_the_sender(monkeypatch, event, debounce_ms, replies):
    from praisonai_bot.bots import _session

    monkeypatch.setattr(_session, "_REPLY_GRACE_SECONDS", 0)
    entered, release = threading.Event(), threading.Event()

    def hook(data):
        entered.set()
        release.wait(5)

    async def run():
        bot = _whatsapp(hook, debounce_ms, event)
        bot._session_mgr = _session.BotSessionManager(platform="whatsapp", ingress_journal=None)
        turns = asyncio.create_task(_webhook(bot, ("1", "early"), ("1", "late")))
        await asyncio.to_thread(entered.wait, 5)
        assert await bot._session_mgr.drain(0.3)
        release.set()  # after the time was over: nothing may start now
        assert await bot._session_mgr.drain(5) == 0
        await asyncio.wait_for(turns, 5)
        return bot.sent

    assert asyncio.run(run()) == replies


@pytest.mark.asyncio
async def test_drain_counts_received_hook_and_in_flight_turn_separately():
    from praisonai_bot.bots._session import BotSessionManager

    entered, release = threading.Event(), threading.Event()

    def hook(_data):
        entered.set()
        release.wait(5)

    bot = _whatsapp(hook, 0)
    session = BotSessionManager(platform="whatsapp", ingress_journal=None)
    bot._session_mgr = session
    session._in_flight["other chat"] = 1
    turn = asyncio.create_task(bot.afire_message_received(BotMessage(
        message_id="m", content="hello", sender=BotUser(user_id="1"),
        channel=BotChannel(channel_id="group"),
    )))
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        assert await session.drain(0) == 2
    finally:
        release.set()
        await turn
    assert await session.drain(0) == 1


def test_a_shutdown_during_a_hook_removes_the_files_of_the_message(tmp_path):
    entered, release, photo = threading.Event(), threading.Event(), tmp_path / "photo.jpg"
    photo.write_bytes(b"x")

    def hook(data):
        entered.set()
        release.wait(5)

    async def run():
        bot = _whatsapp(hook, 0)
        bot._cache_inbound_media = AsyncMock(return_value=str(photo))
        turn = asyncio.create_task(bot._process_webhook_data({"entry": [{"changes": [{"value": {"messages": [
            {"type": "image", "from": "1", "id": "m", "image": {"id": "i"}}]}}]}]}))
        await asyncio.to_thread(entered.wait, 5)
        turn.cancel()
        await asyncio.gather(turn, return_exceptions=True)
        release.set()

    asyncio.run(run())
    assert not photo.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("exit_path", ["command", "no-agent", "handler-cancelled"])
async def test_whatsapp_cleans_media_after_an_allowing_hook(tmp_path, exit_path):
    photo = tmp_path / "photo.jpg"
    photo.write_bytes(b"x")
    bot = _whatsapp(lambda _data: None, 0)
    bot._cache_inbound_media = AsyncMock(return_value=str(photo))
    handled = AsyncMock(return_value="command received")
    image = {"id": "i", "caption": "/test" if exit_path == "command" else "hello"}
    if exit_path == "command":
        bot._command_handlers["test"] = handled
    elif exit_path == "no-agent":
        bot._agent = None
        bot.afire_message_received = AsyncMock(return_value={"drop": False})

    if exit_path == "handler-cancelled":
        entered = asyncio.Event()

        async def handler(_message):
            assert photo.exists()
            entered.set()
            await asyncio.Event().wait()

        bot._message_handlers.append(handler)

    turn = asyncio.create_task(bot._handle_incoming_message(
        {"type": "image", "from": "1", "id": "m", "image": image}, {}, {},
    ))
    if exit_path == "handler-cancelled":
        try:
            await asyncio.wait_for(entered.wait(), 2)
        finally:
            turn.cancel()
        with pytest.raises(asyncio.CancelledError):
            await turn
    else:
        await turn
    if exit_path == "command":
        handled.assert_awaited_once()
        assert bot.sent == ["command received"]
    assert not photo.exists()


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


def test_a_hook_sees_which_message_is_answered_and_sent():
    seen = []

    async def run():
        await _bot(HookEvent.MESSAGE_SENDING, lambda data: seen.append(data.reply_to)).afire_message_sending(
            "+1", "hi", reply_to="7")
        await _bot(HookEvent.MESSAGE_SENT, lambda data: seen.append(data.message_id)).afire_message_sent(
            "+1", "hi", "8")

    asyncio.run(run())
    assert seen == ["7", "8"]


def test_an_adapter_with_its_own_gate_keeps_it():
    loops = []

    class Own(SignalBot):
        def fire_message_received(self, message):
            loops.append(asyncio.get_running_loop())  # it may use the loop
            return {"content": message.content, "drop": message.content == "spam"}

    async def run():
        bot = _bot(HookEvent.MESSAGE_RECEIVED, lambda data: None, cls=Own)
        await _receive(bot, "spam")
        await _receive(bot, "hi")
        assert loops == [asyncio.get_running_loop()] * 2
        return bot._session.prompts

    assert asyncio.run(run()) == ["hi"]


def test_no_adapter_calls_the_names_that_stop_the_loop():
    package = Path(praisonai_bot.__file__).parent
    calls = [
        f"{file.name}: {line.strip()}"
        for file in (*package.glob("bots/*.py"), package / "gateway" / "server.py")
        for line in file.read_text(encoding="utf-8").splitlines()
        if re.search(r"\b(self|bot)\.fire_message_(received|sending|sent)\(", line)
    ]
    assert calls == []
