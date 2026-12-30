"""WhatsApp Cloud joins quick text messages into one turn when ``debounce_ms`` is set."""

import asyncio
import os
from unittest.mock import AsyncMock

import pytest

from praisonaiagents.bots import BotConfig

WINDOW_MS = 60_000  # skip_waits passes over it, so a test that waits it out stays quick

pytestmark = pytest.mark.usefixtures("skip_waits")


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))


class _Session:
    """Records each turn with the loop time at which it started."""

    def __init__(self):
        self.turns = []

    @property
    def prompts(self):
        return [prompt for _, prompt, _ in self.turns]

    async def chat(self, agent, user_id, prompt, **kwargs):
        self.turns.append((user_id, prompt, asyncio.get_running_loop().time()))


def _bot(debounce_ms=WINDOW_MS, **config):
    from praisonai_bot.bots.whatsapp import WhatsAppBot

    bot = WhatsAppBot(token="t", phone_number_id="1", agent=object(),
                      config=BotConfig(debounce_ms=debounce_ms, **config))
    bot._session_mgr = _Session()
    bot.send_message = AsyncMock()
    return bot


def _text(body, sender="1555", msg_id="", **fields):
    return {"type": "text", "from": sender, "id": msg_id or f"id-{body}", "text": {"body": body}, **fields}


def _payload(*messages):
    return {"entry": [{"changes": [{"value": {"messages": list(messages)}}]}]}


async def _separately(bot, *messages):
    """Deliver each message as its own webhook, one right after the other."""
    await asyncio.gather(*(bot._process_webhook_data(_payload(m)) for m in messages))


async def _in_one_payload(bot, *messages):
    await bot._process_webhook_data(_payload(*messages))


both_deliveries = pytest.mark.parametrize("deliver", [_separately, _in_one_payload])


@both_deliveries
def test_two_quick_texts_give_one_turn(deliver):
    bot = _bot()
    asyncio.run(deliver(bot, _text("hello"), _text("world")))
    assert bot._session_mgr.prompts == ["hello\nworld"]


class _Agent:
    def __init__(self, failures=0):
        self.prompts, self.chat_history, self.tools = [], [], []
        self.failures = failures

    def chat(self, prompt, **kwargs):
        self.prompts.append(prompt)
        if len(self.prompts) <= self.failures:
            raise RuntimeError("offline")
        return "answer"


def _bot_with_journal(agent):
    from praisonai_bot.bots._session import build_session_manager

    bot = _bot(debounce_ms=50)  # skip_waits does not pass over a wait beside a real turn
    bot._agent = agent
    bot._session_mgr = build_session_manager(bot.config, platform="whatsapp")
    return bot


@both_deliveries
@pytest.mark.parametrize("again", ["one", "two"])
def test_a_message_answered_before_a_restart_does_not_take_a_new_one_down(deliver, again):
    agent = _Agent()
    asyncio.run(deliver(_bot_with_journal(agent), _text("one"), _text("two")))
    asyncio.run(deliver(_bot_with_journal(agent), _text("three"), _text(again)))
    assert agent.prompts == ["one\ntwo", "three"]


def test_a_burst_that_failed_may_run_again():
    agent = _Agent(failures=1)
    bot = _bot_with_journal(agent)

    async def run():
        await _separately(bot, _text("one"), _text("two"))
        await _separately(bot, _text("two"))  # alone: "one" is still not answered
        await _separately(bot, _text("one"), _text("two"))

    asyncio.run(run())
    assert agent.prompts == ["one\ntwo", "two", "one"]


@both_deliveries
def test_a_redelivered_message_neither_runs_again_nor_hides_a_new_one(deliver):
    agent = _Agent()
    bot = _bot_with_journal(agent)

    async def run():
        await deliver(bot, _text("one"), _text("two"), _text("one"))
        await deliver(bot, _text("one"))
        await deliver(bot, _text("three"), _text("two"))

    asyncio.run(run())
    assert agent.prompts == ["one\ntwo", "three"]
    assert bot.send_message.await_count == 2


@both_deliveries
def test_without_debounce_each_message_is_a_turn(deliver):
    bot = _bot(debounce_ms=0)
    asyncio.run(deliver(bot, _text("hello"), _text("world")))
    assert bot._session_mgr.prompts == ["hello", "world"]
    first, second = (at for _, _, at in bot._session_mgr.turns)
    assert second - first < WINDOW_MS / 1000


@both_deliveries
def test_two_senders_give_two_turns(deliver):
    bot = _bot()
    asyncio.run(deliver(bot, _text("hello"), _text("world", sender="1666")))
    assert sorted(turn[:2] for turn in bot._session_mgr.turns) == [("1555", "hello"), ("1666", "world")]


@pytest.mark.parametrize("message", [
    {"type": "location", "from": "1555", "id": "m", "location": {"latitude": 1, "longitude": 2}},
    _text("stop"),
    _text("/unknown thing"),
])
def test_other_messages_are_not_held(message):
    bot = _bot()

    async def run():
        started = asyncio.get_running_loop().time()
        await bot._process_webhook_data(_payload(message))
        return started

    started = asyncio.run(run())
    (_, _, at), = bot._session_mgr.turns
    assert at - started < WINDOW_MS / 1000


def test_media_with_a_caption_is_not_held_and_its_file_is_deleted(tmp_path):
    bot, files = _bot(), []
    cached = tmp_path / "photo.jpg"
    cached.write_bytes(b"x")
    bot._cache_inbound_media = AsyncMock(return_value=str(cached))
    bot._debouncer.debounce = AsyncMock()

    async def chat(agent, user_id, prompt, attachments=None, **kwargs):
        files.append((prompt, attachments, os.path.exists(attachments[0])))

    bot._session_mgr.chat = chat
    asyncio.run(bot._process_webhook_data(_payload(
        {"type": "image", "from": "1555", "id": "m", "image": {"id": "i", "caption": "look"}})))
    bot._debouncer.debounce.assert_not_awaited()
    assert files == [("look", [str(cached)], True)]
    assert not cached.exists()


def test_files_of_one_payload_keep_their_order():
    bot = _bot()

    async def download(media_id, *args, **kwargs):
        await asyncio.sleep(2 if media_id == "first" else 0)

    bot._cache_inbound_media = download
    asyncio.run(_in_one_payload(bot, _text("hello"), *(
        {"type": "image", "from": "1555", "id": name, "image": {"id": name, "caption": name}}
        for name in ("first", "second")), _text("world")))
    assert bot._session_mgr.prompts == ["first", "second", "hello\nworld"]


def test_a_quoted_reply_keeps_its_quote():
    bot = _bot()
    bot._record_sent("1555", "wamid.1", "1) red 2) blue")
    reply = _text("the second one", context={"from": "900", "id": "wamid.1"})
    asyncio.run(_in_one_payload(bot, _text("hello"), reply))
    assert bot._session_mgr.prompts == ['hello\n[In reply to: "1) red 2) blue"]\nthe second one']


@pytest.mark.parametrize("window_ms", [WINDOW_MS, 600])  # longer and shorter than the slow ack
@both_deliveries
def test_the_order_survives_a_slow_ack_and_only_one_message_is_done(deliver, window_ms):
    bot, reactions = _bot(debounce_ms=window_ms, ack_emoji="⏳"), []

    async def react(to, msg_id, emoji):
        if (msg_id, emoji) == ("id-hello", "⏳"):
            await asyncio.sleep(1)  # the second one is acknowledged first
        reactions.append((msg_id, emoji))

    async def chat(agent, user_id, prompt, **kwargs):
        bot._session_mgr.turns.append((user_id, prompt, 0))
        return "answer"

    bot.send_reaction, bot._session_mgr.chat = react, chat
    asyncio.run(deliver(bot, _text("hello"), _text("world")))
    assert bot._session_mgr.prompts == ["hello\nworld"]
    done = [msg_id for msg_id, emoji in reactions if emoji == "✅"]
    # Both processing marks are gone, and one message shows the completion.
    assert len(done) == 1 and {msg_id for msg_id, emoji in reactions if emoji == ""} == {"id-hello", "id-world"}


def test_one_failing_message_does_not_stop_the_others(caplog):
    bot = _bot()
    asyncio.run(_in_one_payload(bot, _text("bad", timestamp="not a number"), _text("good")))
    assert bot._session_mgr.prompts == ["good"]
    assert "not a number" in caplog.text


def test_stop_ends_a_waiting_message_without_a_turn():
    bot = _bot()

    async def run():
        task = asyncio.create_task(bot._process_webhook_data(_payload(_text("hello"), _text("world"))))
        bot._background_tasks.add(task)
        for _ in range(20):
            await asyncio.sleep(0)
        assert bot._debouncer.pending_count == 1
        await bot.stop()
        assert task.cancelled() and bot._debouncer.pending_count == 0

    asyncio.run(run())
    assert bot._session_mgr.turns == []
