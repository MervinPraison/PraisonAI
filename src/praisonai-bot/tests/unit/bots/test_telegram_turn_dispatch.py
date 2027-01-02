"""Telegram commands and bursts while an agent turn runs (#6828).

Real ``python-telegram-bot`` dispatch over a fake request, no network, for the
standalone adapter and the gateway channel.
"""
import asyncio
import itertools
import json
import threading
import time
from types import SimpleNamespace

import pytest

pytest.importorskip("telegram")

from telegram.ext import Application
from telegram.request import BaseRequest

from praisonaiagents.bots import BotConfig
from praisonaiagents.hooks import HookEvent, HookRegistry, HookResult, HookRunner
from praisonai_bot.bots import telegram as module
from praisonai_bot.bots._debounce import ArrivalOrder
from praisonai_bot.bots._session import RESTART_NOTICE
from praisonai_bot.bots.botos import BotOS
from praisonai_bot.gateway.pairing import PairingStore
from praisonai_bot.gateway.server import WebSocketGateway


class FakeTelegram(BaseRequest):
    read_timeout = 5
    ids = itertools.count(1)  # unique across tests: redelivered ids are deduplicated

    def __init__(self):
        self.updates, self.sent, self.chats, self.reactions = [], [], [], []
        self.edits = []

    async def initialize(self):
        pass

    async def shutdown(self):
        pass

    async def do_request(self, url, method, request_data=None, **kwargs):
        name = url.rsplit("/", 1)[1]
        params = request_data.parameters if request_data else {}
        result = True
        if name == "getMe":
            result = {"id": 1, "is_bot": True, "first_name": "B", "username": "b_bot"}
        elif name == "getUpdates":
            await asyncio.sleep(0.01)
            result, self.updates = self.updates, []
        elif name == "sendMessage":
            self.sent.append(params["text"])
            self.chats.append(int(params["chat_id"]))
            result = {"message_id": 999, "date": 1, "chat": {"id": 5, "type": "private"}}
        elif name == "editMessageText":
            self.edits.append(params["text"])
        elif name == "setMessageReaction":
            self.reactions += [(params["message_id"], r["emoji"]) for r in params["reaction"]]
        return 200, json.dumps({"ok": True, "result": result}).encode()

    def say(self, *texts, user=5, chat=5, **fields):
        for text in texts:
            number = next(self.ids)
            message = {
                "message_id": number, "date": int(time.time()), "text": text,
                "chat": {"id": chat, "type": "private" if chat > 0 else "group"},
                "from": {"id": user, "is_bot": False, "first_name": "A"},
            }
            if text.startswith("/"):
                message["entities"] = [{"type": "bot_command", "offset": 0, "length": len(text)}]
            message.update(fields)
            self.updates.append({"update_id": number, "message": message})

    async def until(self, check):
        for _ in range(500):
            if check():
                return
            await asyncio.sleep(0.01)
        raise AssertionError(f"timed out, sent={self.sent}")


class SlowAgent:
    """Its first turn works until it is released or cancelled."""

    name, llm, instructions = "slow", "test", ""

    def __init__(self):
        self.chat_history, self.calls = [], []
        self.release = threading.Event()
        self.cancelled = False

    def chat(self, prompt, cancel_token=None):
        self.calls.append(prompt)
        deadline = time.monotonic() + 5
        while not self.release.is_set() and time.monotonic() < deadline:
            if cancel_token is not None and cancel_token.is_set():
                self.cancelled = True
                break
            time.sleep(0.005)
        self.chat_history.append({"role": "user", "content": prompt})
        return f"answer to {prompt}"


@pytest.fixture(params=["standalone", "gateway"])
def start(request, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / ".praisonai"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setattr(module, "PairingStore", lambda: PairingStore(
        store_dir=str(tmp_path / "pairing"), secret="synthetic-test-secret"))
    api, builder = FakeTelegram(), Application.builder
    monkeypatch.setattr(Application, "builder", staticmethod(
        lambda: builder().request(api).get_updates_request(api)))

    async def _start(scope="per_user", profile=None, **config):
        agent = SlowAgent()
        bot = module.TelegramBot(token="1:x", agent=agent, config=BotConfig(
            token="1:x", allowed_users=["5", "6"], polling_interval=0.01,
            **{"typing_indicator": False, **config}))
        bot._session._session_scope = scope
        if request.param == "gateway":
            gateway = SimpleNamespace(
                _record_channel_inbound=lambda name: None,
                _determine_routing_context=lambda *a, **k: "dm",
                _build_route_facts=lambda *a, **k: None,
                _resolve_agent_for_message=lambda *a, **k: None,
                _resolve_tool_policy_for_message=lambda *a, **k: None,
                _resolve_profile_for_message=lambda *a, **k: profile,
            )
            task = asyncio.create_task(
                WebSocketGateway._start_telegram_bot_polling(gateway, "telegram", bot))
        else:
            task = asyncio.create_task(bot.start())
        await api.until(lambda: bot.is_running and bot._application.running)
        api.bot, api.task = bot, task

        async def stop():
            agent.release.set()
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        return api, agent, stop

    return _start


@pytest.mark.asyncio
@pytest.mark.parametrize("scope,chat", [("per_user", 5), ("per_chat", -77)])
async def test_stop_and_status_answer_during_a_turn(start, scope, chat):
    api, agent, stop = await start(scope, group_policy="respond_all")
    try:
        api.say("long task", chat=chat)
        await api.until(lambda: agent.calls)
        api.say("/status", "/stop", chat=chat)
        await api.until(lambda: agent.cancelled)
        await api.until(lambda: any("task cancelled" in text for text in api.sent))
        assert api.sent[0].startswith("Bot Status")
    finally:
        await stop()


@pytest.mark.parametrize("start", ["gateway"], indirect=True)
@pytest.mark.asyncio
async def test_stop_finds_the_turn_of_a_route_with_a_profile(start):
    api, agent, stop = await start(profile="tenant")
    try:
        api.say("long task")
        await api.until(lambda: agent.calls)
        assert api.bot._session.get_active_runs() == ["profile:tenant:5"]
        api.say("/stop", user=6, chat=6)  # someone else has nothing to stop
        await api.until(lambda: any("No active task" in text for text in api.sent))
        assert not agent.cancelled
        api.say("/stop")
        await api.until(lambda: agent.cancelled)
        await api.until(lambda: any("task cancelled" in text for text in api.sent))
    finally:
        await stop()


@pytest.mark.asyncio
async def test_a_shared_group_names_each_speaker_and_keeps_topics_apart(start):
    api, agent, stop = await start("per_chat", group_policy="respond_all")
    agent.release.set()
    histories = api.bot._session._histories
    ann, bob = ({"from": {"id": n, "is_bot": False, "first_name": name}, "is_topic_message": True}
                for n, name in ((5, "Ann"), (6, "Bob")))
    try:
        for text, who, thread in (("one", ann, 3), ("two", bob, 3), ("three", bob, 4)):
            count = len(agent.calls)
            api.say(text, chat=-77, message_thread_id=thread, **who)
            await api.until(lambda: len(api.sent) > count)
        assert agent.calls == ["[Ann] one", "[Bob] two", "[Bob] three"]
        assert sorted(key.rsplit(":", 1)[1] for key in histories) == ["3", "4"]
        # /new clears the topic it is written in, for everyone.
        api.say("/new", chat=-77, message_thread_id=3, **bob)
        await api.until(lambda: any("Session reset" in text for text in api.sent))
        assert [key.rsplit(":", 1)[1] for key in histories] == ["4"]
    finally:
        await stop()


@pytest.mark.parametrize("start", ["gateway"], indirect=True)
@pytest.mark.asyncio
async def test_an_observed_reply_is_in_the_transcript_of_the_next_turn(start):
    api, agent, stop = await start("per_chat", group_policy="observe")
    agent.release.set()
    try:
        # Outside a forum, a reply has a thread id but is not in a topic.
        api.say("lunch at one", chat=-77, message_thread_id=40)
        api.say("@b_bot when?", chat=-77)
        await api.until(lambda: api.sent)
        (history,) = api.bot._session._histories.values()
        assert [m["content"] for m in history][:2] == ["[A] lunch at one", "[A] @b_bot when?"]
    finally:
        await stop()


@pytest.mark.parametrize("start", ["gateway"], indirect=True)
@pytest.mark.asyncio
async def test_a_turn_per_user_gets_no_topic_and_no_name(start):
    api, agent, stop = await start(group_policy="respond_all")
    agent.release.set()
    turn, given = api.bot._session.chat, []

    async def chat(*args, **kwargs):
        given.append({"thread_id", "user_name"} & set(kwargs))
        return await turn(*args, **kwargs)

    api.bot._session.chat = chat
    try:
        api.say("one", chat=-77, message_thread_id=3, is_topic_message=True)
        await api.until(lambda: api.sent)
        assert given == [set()]
    finally:
        await stop()


@pytest.mark.parametrize("start", ["standalone"], indirect=True)
@pytest.mark.asyncio
async def test_retry_and_recap_use_this_chat(start):
    api, agent, stop = await start("per_chat", group_policy="respond_all")
    agent.release.set()
    try:
        for text, chat in (("in the group", -77), ("in private", 5)):
            api.say(text, chat=chat)
            await api.until(lambda: agent.calls[-1:] and text in agent.calls[-1])
        await api.until(lambda: len(api.sent) == 2)  # answered, so the history is saved
        api.say("/recap", chat=-77)
        await api.until(lambda: any("in the group" in text for text in api.sent[2:]))
        api.say("/retry", chat=-77)
        await api.until(lambda: len(agent.calls) == 3)
        assert agent.calls == ["[A] in the group", "in private", "[A] in the group"]
        assert not any("in private" in text for text in api.sent[2:])
    finally:
        await stop()


@pytest.mark.asyncio
async def test_the_hooks_see_a_retried_answer(start):
    api, agent, stop = await start()
    agent.release.set()
    registry = HookRegistry()
    seen = []
    registry.register_function(HookEvent.MESSAGE_SENDING, lambda data: seen.append(data.content), name="seen")
    agent._hook_runner = HookRunner(registry)
    try:
        api.say("one")
        await api.until(lambda: seen == ["answer to one"])
        await api.until(lambda: "answer to one" in api.sent)
        api.say("/retry")
        await api.until(lambda: api.sent.count("answer to one") == 2)
        assert seen == ["answer to one"] * 2
    finally:
        await stop()


@pytest.mark.asyncio
async def test_an_answer_is_checked_for_secrets(start):
    api, agent, stop = await start()
    secret = "sk-proj-" + "a1B2" * 12
    agent.chat = lambda prompt, **_kw: f"the key is {secret}"
    try:
        api.say("one")
        await api.until(lambda: any("the key is" in text for text in api.sent))
        assert not any(secret in text for text in api.sent)
    finally:
        await stop()


@pytest.mark.asyncio
async def test_burst_runs_as_one_turn(start):
    api, agent, stop = await start(debounce_ms=100)
    agent.release.set()
    try:
        api.say("one", "two", "three")
        await api.until(lambda: api.sent)
        assert agent.calls == ["one\ntwo\nthree"]
    finally:
        await stop()


@pytest.mark.parametrize("handlers", [False, True])  # they hold a burst at another place
@pytest.mark.asyncio
async def test_a_redelivered_message_does_not_take_a_new_one_down(start, handlers):
    api, agent, stop = await start(debounce_ms=100)
    agent.release.set()
    if handlers:
        api.bot.on_message(lambda message: None)
    try:
        api.say("one", "two")
        answered = list(api.updates)
        await api.until(lambda: api.sent)
        for number, update in enumerate(answered):
            api.say(f"new {number}")
            api.updates.append(update)
            await api.until(lambda: len(api.sent) == number + 2)
        assert agent.calls == ["one\ntwo", "new 0", "new 1"]
    finally:
        await stop()


@pytest.mark.asyncio
async def test_each_message_of_a_burst_keeps_its_quote(start):
    api, agent, stop = await start(debounce_ms=100)
    agent.release.set()
    chat = {"id": 5, "type": "private"}
    try:
        api.say("the second", reply_to_message={
            "message_id": 900, "date": 1, "text": "red or blue", "chat": chat})
        api.say("thanks")
        await api.until(lambda: api.sent)
        assert agent.calls == ['[In reply to: "red or blue"]\nthe second\nthanks']
    finally:
        await stop()


@pytest.mark.asyncio
async def test_group_messages_that_address_the_bot_are_acknowledged(start):
    api, agent, stop = await start(group_policy="respond_all", ack_emoji="👀", done_emoji="👍")
    agent.release.set()
    group = {"id": -77, "type": "group"}
    bot_said, human_said = (
        {"message_id": 900, "date": 1, "text": "red or blue", "chat": group,
         "from": {"id": sender, "is_bot": sender == 1, "first_name": "X"}} for sender in (1, 6))
    try:
        api.say("@b_bot hello", chat=-77)
        api.say("the second", chat=-77, reply_to_message=bot_said)
        api.say("I agree", chat=-77, reply_to_message=human_said)
        api.say("nice weather", chat=-77)
        mention, reply, *_ = (update["message"]["message_id"] for update in api.updates)
        await api.until(lambda: len(api.sent) == 4 and len(api.reactions) >= 4)
        assert sorted(api.reactions) == sorted(
            (message, emoji) for message in (mention, reply) for emoji in "👀👍")
    finally:
        await stop()


@pytest.mark.parametrize("hooked", [False, True])
@pytest.mark.asyncio
async def test_messages_keep_their_side_of_new(start, hooked):
    """Text sent after /new is answered, even when the reset waited for a turn."""
    api, agent, stop = await start(debounce_ms=100)
    if hooked:
        registry = HookRegistry()
        registry.register_function(HookEvent.MESSAGE_RECEIVED, lambda data: time.sleep(0.02), name="slow")
        agent._hook_runner = HookRunner(registry)
    try:
        api.say("first")
        await api.until(lambda: agent.calls)
        api.say("before", "/new", "after")
        await asyncio.sleep(0.3)  # both windows closed, the turn still runs
        agent.release.set()
        await api.until(lambda: "answer to after" in api.sent)
        # The gateway resets ahead of text still in its window, and drops it.
        assert agent.calls in (["first", "after"], ["first", "before", "after"])
    finally:
        await stop()


@pytest.mark.parametrize("handlers", [False, True])  # they wait at another place
@pytest.mark.asyncio
async def test_interrupt_mode_answers_the_new_message_instead(start, handlers):
    api, agent, stop = await start(busy_mode="interrupt")
    if handlers:
        api.bot.on_message(lambda message: None)
    try:
        api.say("first")
        await api.until(lambda: agent.calls)
        api.say("second")
        await api.until(lambda: agent.calls == ["first", "second"])
        assert agent.cancelled
        agent.release.set()
        await api.until(lambda: "answer to second" in api.sent)
        assert "answer to first" not in api.sent
    finally:
        await stop()


@pytest.mark.parametrize("mode,user,chat", [
    ("interrupt", 6, -77),  # another member of the group
    ("interrupt", 5, 5),  # the same person in another chat
    ("queue", 5, -77),
])
@pytest.mark.asyncio
async def test_a_turn_is_only_cancelled_by_its_sender_in_its_chat(start, mode, user, chat):
    api, agent, stop = await start(group_policy="respond_all", busy_mode=mode)
    try:
        api.say("first", chat=-77)
        await api.until(lambda: agent.calls)
        api.say("second", user=user, chat=chat)
        await asyncio.sleep(0.2)
        assert agent.calls == ["first"] and not agent.cancelled
        agent.release.set()
        await api.until(lambda: "answer to second" in api.sent)
        assert "answer to first" in api.sent
    finally:
        await stop()


@pytest.mark.asyncio
async def test_a_redelivered_message_does_not_cancel_its_own_turn(start):
    api, agent, stop = await start(busy_mode="interrupt")
    try:
        api.say("first")
        delivered = list(api.updates)
        await api.until(lambda: agent.calls)
        api.updates += delivered
        await asyncio.sleep(0.2)
        assert not agent.cancelled
        agent.release.set()
        await api.until(lambda: "answer to first" in api.sent)
        assert agent.calls == ["first"]
    finally:
        await stop()


standalone = pytest.mark.parametrize("start", ["standalone"], indirect=True)


@standalone
@pytest.mark.parametrize("mode", ["interrupt", "steer"])
@pytest.mark.asyncio
async def test_queue_command_does_not_promise_a_follow_up(start, mode):
    api, agent, stop = await start(busy_mode=mode)
    try:
        api.say("/queue later", entities=[{"type": "bot_command", "offset": 0, "length": 6}])
        await api.until(lambda: api.sent)
        assert "isn't enabled" in api.sent[0]
    finally:
        await stop()


@standalone
@pytest.mark.asyncio
async def test_turns_run_in_the_order_the_messages_arrived(start, monkeypatch):
    async def transcribe(self, update):
        await asyncio.sleep(0.2)
        return "spoken"

    monkeypatch.setattr(module.TelegramBot, "_transcribe_audio", transcribe)
    api, agent, stop = await start(debounce_ms=50)
    agent.release.set()
    try:
        voice = {"file_id": "v", "file_unique_id": "v", "duration": 1}
        api.say("one")
        api.say("", voice=voice)
        api.say("two", "three", "/whatever", "four")
        await api.until(lambda: "answer to four" in api.sent)
        assert agent.calls == ["one", "spoken", "two\nthree", "/whatever", "four"]
    finally:
        await stop()


@standalone
@pytest.mark.asyncio
async def test_handlers_and_turn_of_a_message_are_one_step(start):
    api, first, stop = await start(typing_indicator=True)
    second = SlowAgent()
    first.release.set()
    second.release.set()

    async def route(message):
        api.bot.set_agent(first if message.sender.user_id == "5" else second)
        await asyncio.sleep(0.02)

    api.bot.on_message(route)
    try:
        for number in range(3):
            api.say(f"a{number}", user=5, chat=5)
            api.say(f"b{number}", user=6, chat=6)
        await api.until(lambda: len(api.sent) == 6)
        assert first.calls == ["a0", "a1", "a2"]
        assert second.calls == ["b0", "b1", "b2"]
    finally:
        await stop()


@standalone
@pytest.mark.asyncio
async def test_burst_with_a_handler_runs_as_one_turn(start):
    api, agent, stop = await start(debounce_ms=100)
    seen = []

    async def log(message):
        seen.append((message.content, list(agent.calls)))
        if message.content == "one":
            message.content = "ONE"

    api.bot.on_message(log)
    try:
        api.say("one", "two", "three")
        await api.until(lambda: agent.calls)
        api.say("four", "five")
        await asyncio.sleep(0.2)
        assert len(seen) == 3  # the next burst waits for the turn
        agent.release.set()
        await api.until(lambda: len(api.sent) == 2)
        assert agent.calls == ["ONE\ntwo\nthree", "four\nfive"]
        assert seen == [("one", []), ("two", []), ("three", []),
                        ("four", agent.calls[:1]), ("five", agent.calls[:1])]
    finally:
        await stop()


@standalone
@pytest.mark.asyncio
async def test_observed_group_message_survives_a_running_turn(start):
    api, agent, stop = await start("per_chat", group_policy="observe")
    try:
        api.say("@b_bot first", chat=-77)
        await api.until(lambda: agent.calls)
        api.say("just saying", chat=-77, user=6)
        await asyncio.sleep(0.1)
        agent.release.set()
        history = api.bot._session._histories
        await api.until(lambda: any(
            "just saying" in str(row.get("content")) for rows in history.values() for row in rows))
        await asyncio.sleep(0.1)
        assert "just saying" in str(list(history.values()))
    finally:
        await stop()


@pytest.mark.asyncio
async def test_leaving_early_does_not_open_the_way_for_later_ones():
    order, ran = ArrivalOrder(), []
    release = asyncio.Event()

    async def handler(name, runs=True):
        with order.join() as place:
            if runs:
                await place.reached()
                if name == "first":
                    await release.wait()
                ran.append(name)

    waiting = asyncio.ensure_future(handler("first"))
    cancelled = asyncio.ensure_future(handler("cancelled"))
    last = asyncio.gather(handler("dropped", runs=False), handler("last"))
    await asyncio.sleep(0.01)
    cancelled.cancel()
    await asyncio.sleep(0.01)
    assert ran == []
    release.set()
    await asyncio.wait_for(asyncio.gather(waiting, last), 1)
    assert ran == ["first", "last"]


class SlowHook:
    """A message hook that waits until it is released, and needs the loop of the bot."""

    def __init__(self, agent, event, *quick):
        self.entered, self.release, self.loop = [], threading.Event(), asyncio.get_running_loop()
        registry = HookRegistry()
        registry.register_function(event, self, name="slow")
        for other in quick:
            registry.register_function(other, self.needs_the_loop, name="quick")
        agent._hook_runner = HookRunner(registry)

    def __call__(self, data):
        self.needs_the_loop(data)
        self.entered.append(data.content)
        if data.content == "/status":
            return HookResult.deny("not now")
        self.release.wait(5)

    def needs_the_loop(self, data):
        asyncio.run_coroutine_threadsafe(asyncio.sleep(0), self.loop).result(5)


@pytest.mark.asyncio
async def test_a_shutdown_tells_the_sender_of_a_message_whose_hook_still_runs(start):
    api, agent, stop = await start(group_policy="respond_all", unknown_user_policy="deny")
    hook = SlowHook(agent, HookEvent.MESSAGE_RECEIVED)
    try:
        api.say("/status", user=8, chat=8)
        await api.until(lambda: hook.entered == ["/status"])
        api.say("/help", user=6, chat=6)  # its hook runs, the others wait behind it
        api.say("a stranger", user=7, chat=7)
        api.say("a group", chat=-77)
        api.say("hello")
        await api.until(lambda: api.bot._session.running_turns() == 4)
        assert await BotOS(bots=[api.bot]).drain(0.2)
        assert api.sent == [RESTART_NOTICE] * 2 and sorted(api.chats) == [5, 6]
    finally:
        hook.release.set()
        await stop()
    assert not api.bot._unanswered and not agent.calls  # a message that is sent again must not run twice


@pytest.mark.parametrize("start, text, streaming", [
    ("standalone", "hello", False), ("standalone", "/whatever", False),
    ("standalone", "hello", True), ("gateway", "hello", True),
], indirect=["start"])
@pytest.mark.asyncio
async def test_a_shutdown_does_not_ask_again_for_an_answered_message(start, text, streaming):
    api, agent, stop = await start(streaming=streaming)
    hook = SlowHook(agent, HookEvent.MESSAGE_SENT, HookEvent.MESSAGE_SENDING)

    async def chat(*args, **kwargs):
        return "the answer"

    api.bot._session.chat = chat
    try:
        api.say(text)
        await api.until(lambda: hook.entered)
        assert await api.bot.drain(0.2)
        assert RESTART_NOTICE not in api.sent
    finally:
        hook.release.set()
        await stop()


@pytest.mark.parametrize("start", ["standalone"], indirect=True)
@pytest.mark.asyncio
async def test_an_album_stays_one_turn_when_a_hook_takes_longer_than_its_window(start):
    api, agent, stop = await start(metadata={"media_group_window_ms": 50, "max_inbound_media_bytes": 0})
    registry = HookRegistry()
    registry.register_function(HookEvent.MESSAGE_RECEIVED, lambda data: time.sleep(0.15), name="slow")
    agent._hook_runner = HookRunner(registry)
    agent.release.set()
    try:
        photo = [{"file_id": "f", "file_unique_id": "u", "width": 1, "height": 1}]
        for caption in ("two photos", None):
            api.say("", photo=photo, caption=caption, media_group_id="album")
        await api.until(lambda: api.sent)
        await asyncio.sleep(0.3)
        assert len(agent.calls) == len(api.sent) == 1
    finally:
        await stop()


@pytest.mark.parametrize("start", ["standalone"], indirect=True)
@pytest.mark.parametrize("starts_with_text", [True, False], ids=["mixed", "album-only"])
@pytest.mark.asyncio
async def test_slow_hooks_preserve_album_grouping(start, monkeypatch, starts_with_text):
    api, agent, stop = await start(
        metadata={"media_group_window_ms": 400, "max_inbound_media_bytes": 0}
    )
    first = "plain text" if starts_with_text else "first photo"
    entered = {
        label: asyncio.Event()
        for label in (first, "photo album", "[Media received]")
    }
    release_first = asyncio.Event()
    release_last = asyncio.Event()
    hook = api.bot._fire_off_loop

    async def fire(event, *args, **kwargs):
        if event != "message_received":
            return await hook(event, *args, **kwargs)
        label = args[0].content
        entered[label].set()
        await (release_last if label == "[Media received]" else release_first).wait()
        return {}

    monkeypatch.setattr(api.bot, "_fire_off_loop", fire)
    agent.release.set()
    try:
        photo = [{"file_id": "f", "file_unique_id": "u", "width": 1, "height": 1}]
        if starts_with_text:
            api.say(first)
        else:
            api.say("", photo=photo, caption=first, media_group_id="album")
        await asyncio.wait_for(entered[first].wait(), timeout=2)
        await asyncio.sleep(0.24)
        api.say("", photo=photo, caption="photo album", media_group_id="album")
        await asyncio.wait_for(entered["photo album"].wait(), timeout=2)
        await asyncio.sleep(0.24)
        api.say("", photo=photo, media_group_id="album")
        await asyncio.wait_for(entered["[Media received]"].wait(), timeout=2)

        release_first.set()
        await asyncio.sleep(0.5)
        release_last.set()
        expected = [first, "photo album"] if starts_with_text else [first]
        await api.until(lambda: len(api.sent) >= len(expected))
        await asyncio.sleep(0.5)
        assert agent.calls == expected
    finally:
        release_first.set()
        release_last.set()
        await stop()


def test_cancel_run_prefers_the_run_of_the_chat():
    from praisonai_bot.bots._session import BotSessionManager

    session, stopped = BotSessionManager(), []
    for name, sender, chat in (("a", "5", "A"), ("b", "5", "B"), ("other", "6", "A")):
        run = SimpleNamespace(request=lambda reason, name=name: stopped.append(name))
        session._active_runs[f"profile:{name}:{sender}"] = run
        session._run_origins[id(run)] = (run, sender, chat)
    assert session.cancel_run("5", chat_id="A")
    assert session.cancel_run("5", chat_id="elsewhere") and session.cancel_run("5")
    assert not session.cancel_run("7", chat_id="A")
    assert stopped == ["a", "b", "b"]


@pytest.mark.asyncio
async def test_stop_drops_text_waiting_in_the_window(start):
    api, agent, stop = await start(debounce_ms=400)
    agent.release.set()
    try:
        api.say("one", "two")
        await api.until(lambda: api.bot._debouncer.pending_count == 1)
        api.say("other", user=6, chat=6)
        await api.until(lambda: api.bot._debouncer.pending_count == 2)
        api.say("/stop")
        await api.until(lambda: any("task cancelled" in t or "No active" in t for t in api.sent))
        await asyncio.sleep(0.6)  # the window of both senders has ended
        assert agent.calls == ["other"]
        assert any("task cancelled" in t for t in api.sent)
        api.say("later")
        await api.until(lambda: "answer to later" in api.sent)
        assert agent.calls == ["other", "later"]
    finally:
        await stop()


@pytest.mark.parametrize("start", ["standalone"], indirect=True)
@pytest.mark.parametrize("how", ["stop", "cancel"])
@pytest.mark.asyncio
async def test_a_standalone_stop_cuts_a_turn_that_takes_too_long(start, how, monkeypatch):
    monkeypatch.setattr(module, "_DEFAULT_DRAIN_SECONDS", 0.3, raising=False)
    api, agent, stop = await start()
    try:
        api.say("long task")
        await api.until(lambda: agent.calls)
        if how == "stop":
            await api.bot.stop()
        else:
            api.task.cancel()
        await asyncio.wait_for(asyncio.gather(api.task, return_exceptions=True), 3)
        assert api.sent == [RESTART_NOTICE] and not api.bot.is_running
    finally:
        await stop()


@pytest.mark.parametrize("start", ["standalone"], indirect=True)
@pytest.mark.asyncio
async def test_a_standalone_stop_lets_a_short_turn_answer(start):
    api, agent, stop = await start()
    try:
        api.say("short task")
        await api.until(lambda: agent.calls)
        await api.bot.stop()
        agent.release.set()
        await asyncio.wait_for(api.task, 3)
        assert api.sent == ["answer to short task"]
    finally:
        await stop()


@pytest.mark.parametrize("start", ["standalone"], indirect=True)
@pytest.mark.asyncio
async def test_a_second_cancel_of_a_standalone_bot_does_not_wait(start):
    api, agent, stop = await start()
    try:
        api.say("long task")
        await api.until(lambda: agent.calls)
        api.task.cancel()
        await api.until(lambda: not api.bot._application.running)  # it waits for the turn
        api.task.cancel()
        await asyncio.wait_for(asyncio.gather(api.task, return_exceptions=True), 2)
        assert api.sent == []
    finally:
        await stop()


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.asyncio
async def test_a_draining_bot_sends_one_restart_notice_to_a_chat(start, streaming):
    api, agent, stop = await start(streaming=streaming)
    try:
        api.bot._session._draining = True
        api.say("one", "two", "three")
        api.say("four", user=6, chat=6)
        await api.until(lambda: 6 in api.chats and RESTART_NOTICE in api.sent + api.edits)
        await asyncio.sleep(0.5)
        assert (api.sent + api.edits).count(RESTART_NOTICE) == 2  # one for each chat
        assert not agent.calls
    finally:
        await stop()
