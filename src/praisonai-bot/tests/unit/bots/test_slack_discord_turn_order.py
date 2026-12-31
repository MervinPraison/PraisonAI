"""On Slack and Discord a text does not overtake the voice note that was sent before it,
while messages arriving during a running turn still reach session busy/ingress handling."""

import asyncio
import sys
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio

from praisonaiagents.bots import BotConfig


class _Registry:
    """Stands for the Slack app and the Discord client: keeps the handlers."""

    def __init__(self, handlers):
        self.handlers = handlers
        self.user = SimpleNamespace(id=1, mentioned_in=lambda _m: False)
        self.start = AsyncMock()

    def __call__(self, *_, **__):
        return self

    def event(self, name):
        if callable(name):  # Discord: @client.event
            self.handlers[name.__name__] = name
            return name
        return lambda fn: self.handlers.setdefault(name, fn)

    def command(self, _name):
        return lambda fn: fn

    action = command

    async def auth_test(self):
        return {"user_id": "UBOT", "user": "bot"}


def _discord(monkeypatch, handlers):
    from praisonai_bot.bots.discord import DiscordBot

    app = _Registry(handlers)
    commands = SimpleNamespace(Bot=app)
    monkeypatch.setitem(sys.modules, "discord", MagicMock())
    monkeypatch.setitem(sys.modules, "discord.ext", SimpleNamespace(commands=commands))
    cfg = BotConfig(
        token="t",
        allowed_users=["7", "8"],
        typing_indicator=False,
        debounce_ms=0,
    )
    bot = DiscordBot(token="t", agent=MagicMock(), config=cfg)
    bot._send_long_message = AsyncMock()
    ids = iter(range(100, 200))

    def message(text="", voice=False, user=7, chat=5):
        attachments = [SimpleNamespace(content_type="audio/ogg")] if voice else []
        return handlers["on_message"](
            SimpleNamespace(
                id=next(ids),
                content=text,
                attachments=attachments,
                guild=None,
                reference=None,
                author=SimpleNamespace(id=user, name="p", display_name="P", bot=False),
                channel=SimpleNamespace(id=chat, name="c"),
                created_at=None,
                mentions=[],
                reply=AsyncMock(),
                add_reaction=AsyncMock(),
                remove_reaction=AsyncMock(),
            )
        )

    return bot, message


def _slack(monkeypatch, handlers):
    from praisonai_bot.bots.slack import SlackBot

    app = _Registry(handlers)
    for name in (
        "slack_bolt",
        "slack_bolt.adapter",
        "slack_bolt.adapter.socket_mode",
        "slack_bolt.adapter.socket_mode.async_handler",
        "slack_sdk",
        "slack_sdk.web",
    ):
        monkeypatch.setitem(sys.modules, name, MagicMock())
    monkeypatch.setitem(sys.modules, "slack_bolt.async_app", SimpleNamespace(AsyncApp=app))
    monkeypatch.setitem(
        sys.modules, "slack_sdk.web.async_client", SimpleNamespace(AsyncWebClient=app)
    )
    cfg = BotConfig(
        token="t",
        allowed_users=["7", "8"],
        debounce_ms=0,
    )
    bot = SlackBot(token="t", agent=MagicMock(), config=cfg)
    bot._send_response_with_media = AsyncMock()
    ids = iter(range(100, 200))

    def message(text="", voice=False, user=7, chat=5):
        files = [{"mimetype": "audio/ogg"}] if voice else []
        return handlers["message"](
            {
                "user": str(user),
                "channel": str(chat),
                "channel_type": "im",
                "ts": str(next(ids)),
                "text": text,
                "files": files,
            },
            AsyncMock(),
        )

    return bot, message


@pytest_asyncio.fixture(params=[_slack, _discord], ids=["slack", "discord"])
async def chat(request, monkeypatch):
    """The bot after ``start()``. Synchronised via explicit asyncio.Events."""
    turns = []
    transcribe_started = asyncio.Event()
    release_transcribe = asyncio.Event()

    bot, message = request.param(monkeypatch, {})
    await bot.start()
    bot._ack = SimpleNamespace(enabled=False)
    bot._streaming_config = None
    bot._debouncer.debounce = AsyncMock(
        side_effect=lambda _key, text: SimpleNamespace(final=text)
    )

    async def answer(_agent, _user, text, **_):
        turns.append(text)
        return "ok"

    async def transcribe(_message):
        transcribe_started.set()
        await release_transcribe.wait()
        return "voice"

    bot._session = SimpleNamespace(
        chat=answer,
        cancel_run=lambda *_, **__: turns.append("stopped") or True,
    )
    bot._transcribe_audio = transcribe
    bot._maybe_send_voice_reply = AsyncMock()
    return SimpleNamespace(
        bot=bot,
        message=message,
        turns=turns,
        transcribe_started=transcribe_started,
        release_transcribe=release_transcribe,
    )


@pytest.mark.asyncio
async def test_text_waits_for_the_voice_note(chat):
    voice_task = asyncio.create_task(chat.message(voice=True))
    await asyncio.wait_for(chat.transcribe_started.wait(), 2)
    text_task = asyncio.create_task(chat.message("text"))
    # Give the text handler turns on the loop to overtake if unordered.
    for _ in range(25):
        await asyncio.sleep(0)
    assert chat.turns == []
    chat.release_transcribe.set()
    await asyncio.wait_for(asyncio.gather(voice_task, text_task), 2)
    assert chat.turns == ["voice", "text"]


@pytest.mark.asyncio
async def test_stop_does_not_wait(chat):
    voice_task = asyncio.create_task(chat.message(voice=True))
    await asyncio.wait_for(chat.transcribe_started.wait(), 2)
    stop_task = asyncio.create_task(chat.message("/stop"))
    await asyncio.wait_for(stop_task, 2)
    assert chat.turns == ["stopped"]
    chat.release_transcribe.set()
    await asyncio.wait_for(voice_task, 2)
    assert chat.turns == ["stopped", "voice"]


@pytest.mark.asyncio
@pytest.mark.parametrize("other", [{"user": 8}, {"chat": 6}])
async def test_other_people_and_chats_do_not_wait(chat, other):
    voice_task = asyncio.create_task(chat.message(voice=True))
    await asyncio.wait_for(chat.transcribe_started.wait(), 2)
    other_task = asyncio.create_task(chat.message("text", **other))
    await asyncio.wait_for(other_task, 2)
    assert chat.turns == ["text"]
    chat.release_transcribe.set()
    await asyncio.wait_for(voice_task, 2)
    assert chat.turns == ["text", "voice"]


@pytest.mark.asyncio
async def test_a_failed_turn_lets_the_next_one_run(chat):
    async def fail(_message):
        chat.transcribe_started.set()
        await chat.release_transcribe.wait()
        raise RuntimeError("no transcript")

    chat.bot._transcribe_audio = fail
    voice_task = asyncio.create_task(chat.message(voice=True))
    await asyncio.wait_for(chat.transcribe_started.wait(), 2)
    text_task = asyncio.create_task(chat.message("text"))
    chat.release_transcribe.set()
    await asyncio.wait_for(
        asyncio.gather(voice_task, text_task, return_exceptions=True), 2
    )
    assert chat.turns == ["text"]


@pytest.mark.asyncio
@pytest.mark.parametrize("factory", [_slack, _discord], ids=["slack", "discord"])
async def test_second_message_interrupts_running_turn_and_persists_to_journal(
    factory, monkeypatch, tmp_path
):
    """While turn 1 is executing in BotSessionManager.chat(), a second message
    must NOT wait behind ArrivalOrders: it must reach chat() immediately so
    durable ingress persists it and busy_mode='interrupt' cancels turn 1."""
    from praisonai_bot.bots._ingress import InboundJournal
    from praisonai_bot.bots._session import BotSessionManager

    turn1_entered = threading.Event()
    release_turn1 = threading.Event()
    seen_prompts = []
    interrupted_seen = []

    class _BlockingAgent:
        def __init__(self):
            self.chat_history = []
            self.interrupt_controller = None
            self.active_cancel = None

        def chat(self, prompt, cancel_token=None, **_):
            seen_prompts.append(prompt)
            if len(seen_prompts) == 1:
                self.active_cancel = cancel_token
                turn1_entered.set()
                release_turn1.wait(timeout=3.0)
                if cancel_token is not None and cancel_token.is_set():
                    interrupted_seen.append(prompt)
                    raise InterruptedError("superseded")
            return f"reply:{prompt}"

    bot, message = factory(monkeypatch, {})
    agent = _BlockingAgent()
    bot._agent = agent
    journal = InboundJournal(tmp_path / "ingress.db")
    session = BotSessionManager(
        platform="test",
        ingress_journal=journal,
        timestamps=False,
    )
    session._busy_mode = "interrupt"
    bot._session = session
    await bot.start()
    bot._ack = SimpleNamespace(enabled=False)
    bot._streaming_config = None
    bot._maybe_send_voice_reply = AsyncMock()

    # Start turn 1 and wait until it is inside agent.chat().
    t1 = asyncio.create_task(message("first"))
    loop = asyncio.get_running_loop()
    assert await loop.run_in_executor(None, turn1_entered.wait, 2.0)

    # Message 2 arrives while turn 1 is actively executing!
    t2 = asyncio.create_task(message("second"))

    # Wait until message 2 supersedes turn 1 AND persists to the ingress journal
    # BEFORE we release turn 1 — proving message 2 was NOT blocked behind turn 1.
    deadline = loop.time() + 2.0
    while loop.time() < deadline:
        if agent.active_cancel is not None and agent.active_cancel.is_set():
            break
        await asyncio.sleep(0.01)

    try:
        assert agent.active_cancel is not None
        assert agent.active_cancel.is_set(), (
            "Message 2 was blocked by ArrivalOrders and could not interrupt running turn 1"
        )
        assert journal.size() == 2, (
            f"Expected both turns persisted in ingress journal while turn 1 ran, got {journal.size()}"
        )
    finally:
        release_turn1.set()

    await asyncio.wait_for(asyncio.gather(t1, t2, return_exceptions=True), 3)
    assert seen_prompts == ["first", "second"]
    assert interrupted_seen == ["first"]


@pytest.mark.asyncio
@pytest.mark.parametrize("factory", [_slack, _discord], ids=["slack", "discord"])
async def test_voice_note_and_text_with_real_session_preserve_order_and_journal(
    factory, monkeypatch, tmp_path
):
    """With a real BotSessionManager + InboundJournal in default queue mode,
    a text sent right after a voice note waits for transcription + turn 1 start,
    journals itself while turn 1 runs, and executes strictly after the voice note."""
    from praisonai_bot.bots._ingress import InboundJournal
    from praisonai_bot.bots._session import BotSessionManager

    transcribe_started = asyncio.Event()
    release_transcribe = asyncio.Event()
    turn1_entered = threading.Event()
    release_turn1 = threading.Event()
    seen_prompts = []

    class _RecordingAgent:
        def __init__(self):
            self.chat_history = []

        def chat(self, prompt, **_):
            seen_prompts.append(prompt)
            if prompt == "voice":
                turn1_entered.set()
                release_turn1.wait(timeout=3.0)
            return f"reply:{prompt}"

    bot, message = factory(monkeypatch, {})
    bot._agent = _RecordingAgent()
    journal = InboundJournal(tmp_path / "ingress.db")
    bot._session = BotSessionManager(
        platform="test",
        ingress_journal=journal,
        timestamps=False,
    )
    await bot.start()
    bot._ack = SimpleNamespace(enabled=False)
    bot._streaming_config = None
    bot._maybe_send_voice_reply = AsyncMock()

    async def transcribe(_message):
        transcribe_started.set()
        await release_transcribe.wait()
        return "voice"

    bot._transcribe_audio = transcribe

    t_voice = asyncio.create_task(message(voice=True))
    await asyncio.wait_for(transcribe_started.wait(), 2)
    t_text = asyncio.create_task(message("text"))

    # While voice note is still transcribing, text must NOT have entered chat().
    for _ in range(25):
        await asyncio.sleep(0)
    assert seen_prompts == []

    # Release transcription -> voice note starts its LLM turn and releases ArrivalOrders.
    release_transcribe.set()
    loop = asyncio.get_running_loop()
    assert await loop.run_in_executor(None, turn1_entered.wait, 2.0)

    # While voice note's LLM turn is still running, text must ALREADY be persisted
    # in the durable ingress journal (waiting on user_lock, not ArrivalOrders).
    deadline = loop.time() + 2.0
    while loop.time() < deadline and journal.size() < 2:
        await asyncio.sleep(0.01)
    try:
        assert journal.size() == 2, (
            "Text message was not persisted to ingress journal while voice note turn ran"
        )
    finally:
        release_turn1.set()

    await asyncio.wait_for(asyncio.gather(t_voice, t_text), 3)
    assert seen_prompts == ["voice", "text"]


@pytest.mark.asyncio
async def test_a_conversation_with_nobody_waiting_is_forgotten():
    from praisonai_bot.bots._debounce import ArrivalOrders

    orders = ArrivalOrders()
    first, second = orders.join("a"), orders.join("a")
    first.leave()
    await asyncio.sleep(0)
    assert "a" in orders._orders  # the second is still in
    second.leave()
    await asyncio.sleep(0)
    assert orders._orders == {}
