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


@pytest.mark.asyncio
@pytest.mark.parametrize("factory", [_slack, _discord], ids=["slack", "discord"])
async def test_third_message_reaches_busy_mode_while_second_waits_on_user_lock(
    factory, monkeypatch, tmp_path
):
    """When turn 1 holds user_lock and message 2 waits on user_lock without
    cancelling turn 1 (e.g. an approval keyword), message 3 must NOT stall behind
    message 2's ArrivalOrders place: it must reach chat(), persist to the
    ingress journal, and trigger busy_mode='interrupt' immediately while turn 1
    is still running, while preserving FIFO execution order."""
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
            if prompt == "first":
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

    loop = asyncio.get_running_loop()

    # Turn 1 starts and blocks inside agent.chat().
    t1 = asyncio.create_task(message("first"))
    assert await loop.run_in_executor(None, turn1_entered.wait, 2.0)

    # Message 2 is an approval keyword ("yes"): supersede_run() deliberately
    # leaves turn 1 running, so message 2 persists to the journal and blocks on
    # user_lock.
    t2 = asyncio.create_task(message("yes"))
    deadline = loop.time() + 2.0
    while loop.time() < deadline and journal.size() < 2:
        await asyncio.sleep(0.01)
    assert journal.size() == 2
    assert agent.active_cancel is not None and not agent.active_cancel.is_set()

    # Give message 2 ticks to reach and block on user_lock.
    for _ in range(10):
        await asyncio.sleep(0)

    # Message 3 arrives while turn 1 is running and message 2 waits on user_lock.
    t3 = asyncio.create_task(message("third"))

    deadline = loop.time() + 1.5
    while loop.time() < deadline:
        if agent.active_cancel.is_set() and journal.size() == 3:
            break
        await asyncio.sleep(0.01)

    try:
        assert agent.active_cancel.is_set(), (
            "Message 3 was blocked by message 2's ArrivalOrders place and could not interrupt turn 1"
        )
        assert journal.size() == 3, (
            f"Expected all 3 messages persisted while turn 1 ran, got {journal.size()}"
        )
    finally:
        release_turn1.set()

    await asyncio.wait_for(asyncio.gather(t1, t2, t3, return_exceptions=True), 3)
    assert seen_prompts == ["first", "yes", "third"]
    assert interrupted_seen == ["first"]


@pytest.mark.asyncio
@pytest.mark.parametrize("factory", [_slack, _discord], ids=["slack", "discord"])
async def test_three_messages_journal_mid_turn_and_preserve_fifo_order(
    factory, monkeypatch, tmp_path
):
    """In default queue mode, a voice note followed by two texts executes
    strictly in arrival order (voice -> second -> third) while both queued texts
    persist to the ingress journal before turn 1 finishes."""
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

    t1 = asyncio.create_task(message(voice=True))
    await asyncio.wait_for(transcribe_started.wait(), 2)
    t2 = asyncio.create_task(message("second"))
    t3 = asyncio.create_task(message("third"))

    # While the voice note is transcribing, neither text may enter chat().
    for _ in range(25):
        await asyncio.sleep(0)
    assert seen_prompts == []
    assert journal.size() == 0

    release_transcribe.set()
    loop = asyncio.get_running_loop()
    assert await loop.run_in_executor(None, turn1_entered.wait, 2.0)

    deadline = loop.time() + 1.5
    while loop.time() < deadline and journal.size() < 3:
        await asyncio.sleep(0.01)
    try:
        assert journal.size() == 3, (
            f"Expected both queued texts persisted while voice note ran, got {journal.size()}"
        )
    finally:
        release_turn1.set()

    await asyncio.wait_for(asyncio.gather(t1, t2, t3), 3)
    assert seen_prompts == ["voice", "second", "third"]


@pytest.mark.asyncio
@pytest.mark.parametrize("factory", [_slack, _discord], ids=["slack", "discord"])
async def test_contended_agent_lock_releases_arrival_order_and_preserves_fifo(
    factory, monkeypatch, tmp_path
):
    """When user 8 holds the shared agent_lock and user 7's first message blocks
    on agent_lock, user 7's second message must still reach chat() and persist to
    the ingress journal while preserving FIFO order for user 7."""
    from praisonai_bot.bots._ingress import InboundJournal
    from praisonai_bot.bots._session import BotSessionManager

    u8_entered = threading.Event()
    release_u8 = threading.Event()
    seen_prompts = []

    class _SharedAgent:
        def __init__(self):
            self.chat_history = []

        def chat(self, prompt, **_):
            seen_prompts.append(prompt)
            if prompt == "u8-first":
                u8_entered.set()
                release_u8.wait(timeout=3.0)
            return f"reply:{prompt}"

    bot, message = factory(monkeypatch, {})
    bot._agent = _SharedAgent()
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

    loop = asyncio.get_running_loop()

    # User 8 takes the shared agent_lock.
    t_u8 = asyncio.create_task(message("u8-first", user=8))
    assert await loop.run_in_executor(None, u8_entered.wait, 2.0)

    # User 7 sends message 1 (acquires user_lock_7, then blocks on agent_lock)
    # and message 2 right after.
    t_u7_1 = asyncio.create_task(message("u7-first", user=7))
    deadline = loop.time() + 2.0
    while loop.time() < deadline and journal.size() < 2:
        await asyncio.sleep(0.01)
    assert journal.size() == 2

    t_u7_2 = asyncio.create_task(message("u7-second", user=7))
    deadline = loop.time() + 1.5
    while loop.time() < deadline and journal.size() < 3:
        await asyncio.sleep(0.01)
    try:
        assert journal.size() == 3, (
            f"User 7's second message stalled behind ArrivalOrders while first waited on agent_lock (journal={journal.size()})"
        )
    finally:
        release_u8.set()

    await asyncio.wait_for(asyncio.gather(t_u8, t_u7_1, t_u7_2), 3)
    assert seen_prompts == ["u8-first", "u7-first", "u7-second"]


@pytest.mark.asyncio
async def test_uncontended_turn_holds_arrival_order_until_active_run_registered(
    monkeypatch, tmp_path
):
    """Turn 1 on the uncontended path must keep holding ArrivalOrders across
    history load until _active_runs is registered, so message 2 in interrupt
    mode still sees and cancels turn 1 instead of racing ahead."""
    from praisonai_bot.bots._ingress import InboundJournal
    from praisonai_bot.bots._session import BotSessionManager

    load_entered = threading.Event()
    release_load = threading.Event()
    turn1_entered = threading.Event()
    release_turn1 = threading.Event()
    interrupted = []

    class _BlockingAgent:
        def __init__(self):
            self.chat_history = []
            self.interrupt_controller = None
            self.active_cancel = None

        def chat(self, prompt, cancel_token=None, **_):
            if prompt == "first":
                self.active_cancel = cancel_token
                turn1_entered.set()
                release_turn1.wait(timeout=3.0)
                if cancel_token is not None and cancel_token.is_set():
                    interrupted.append(prompt)
                    raise InterruptedError("superseded")
            return f"reply:{prompt}"

    bot, message = _discord(monkeypatch, {})
    agent = _BlockingAgent()
    bot._agent = agent
    journal = InboundJournal(tmp_path / "ingress.db")
    session = BotSessionManager(
        platform="test",
        ingress_journal=journal,
        timestamps=False,
    )
    session._busy_mode = "interrupt"
    orig_load = session._load_history

    def slow_load(*args, **kwargs):
        if not load_entered.is_set():
            load_entered.set()
            release_load.wait(timeout=3.0)
        return orig_load(*args, **kwargs)

    session._load_history = slow_load
    bot._session = session
    await bot.start()
    bot._ack = SimpleNamespace(enabled=False)
    bot._streaming_config = None
    bot._maybe_send_voice_reply = AsyncMock()

    loop = asyncio.get_running_loop()
    t1 = asyncio.create_task(message("first"))
    assert await loop.run_in_executor(None, load_entered.wait, 2.0)

    # Message 2 arrives while turn 1 is still loading history (uncontended).
    t2 = asyncio.create_task(message("second"))
    for _ in range(25):
        await asyncio.sleep(0)
    # Turn 1 must STILL hold ArrivalOrders so message 2 has not raced ahead of
    # active-run registration.
    assert journal.size() == 1

    release_load.set()
    assert await loop.run_in_executor(None, turn1_entered.wait, 2.0)

    deadline = loop.time() + 2.0
    while loop.time() < deadline:
        if agent.active_cancel is not None and agent.active_cancel.is_set():
            break
        await asyncio.sleep(0.01)
    try:
        assert agent.active_cancel is not None and agent.active_cancel.is_set()
    finally:
        release_turn1.set()

    await asyncio.wait_for(asyncio.gather(t1, t2, return_exceptions=True), 3)
    assert interrupted == ["first"]


@pytest.mark.asyncio
async def test_contended_redis_turn_lock_releases_arrival_order(monkeypatch, tmp_path):
    """RedisTurnLock also releases ArrivalOrders on local contention while
    preserving FIFO execution order."""
    from praisonai_bot.bots._ingress import InboundJournal
    from praisonai_bot.bots._redis_turn_lock import RedisTurnLock
    from praisonai_bot.bots._session import BotSessionManager

    class _FakeRedis:
        def __init__(self):
            self._store = {}

        async def set(self, key, val, nx=False, px=None):
            if nx and key in self._store:
                return False
            self._store[key] = val
            return True

        async def get(self, key):
            return self._store.get(key)

        async def delete(self, key):
            self._store.pop(key, None)

        async def eval(self, script, numkeys, key, token, *rest):
            if self._store.get(key) != token:
                return 0
            if "del" in script:
                del self._store[key]
            return 1

    turn1_entered = threading.Event()
    release_turn1 = threading.Event()
    seen_prompts = []

    class _RecordingAgent:
        def __init__(self):
            self.chat_history = []

        def chat(self, prompt, **_):
            seen_prompts.append(prompt)
            if prompt == "first":
                turn1_entered.set()
                release_turn1.wait(timeout=3.0)
            return f"reply:{prompt}"

    bot, message = _discord(monkeypatch, {})
    bot._agent = _RecordingAgent()
    journal = InboundJournal(tmp_path / "ingress.db")
    bot._session = BotSessionManager(
        platform="test",
        ingress_journal=journal,
        turn_lock_map=RedisTurnLock(_FakeRedis(), ttl=5.0, poll_interval=0.01),
        timestamps=False,
    )
    await bot.start()
    bot._ack = SimpleNamespace(enabled=False)
    bot._streaming_config = None
    bot._maybe_send_voice_reply = AsyncMock()

    loop = asyncio.get_running_loop()
    t1 = asyncio.create_task(message("first"))
    assert await loop.run_in_executor(None, turn1_entered.wait, 2.0)

    t2 = asyncio.create_task(message("second"))
    t3 = asyncio.create_task(message("third"))

    deadline = loop.time() + 1.5
    while loop.time() < deadline and journal.size() < 3:
        await asyncio.sleep(0.01)
    try:
        assert journal.size() == 3, (
            f"Expected all 3 messages persisted with RedisTurnLock, got {journal.size()}"
        )
    finally:
        release_turn1.set()

    await asyncio.wait_for(asyncio.gather(t1, t2, t3), 3)
    assert seen_prompts == ["first", "second", "third"]


@pytest.mark.asyncio
@pytest.mark.parametrize("factory", [_slack, _discord], ids=["slack", "discord"])
async def test_saturated_admission_gate_releases_arrival_order_for_interrupt_and_fifo(
    factory, monkeypatch, tmp_path
):
    """When AdmissionGate(max_concurrent_runs=1) is saturated and message 2
    blocks in the admission queue before reaching user_lock, message 3 must NOT
    stall behind ArrivalOrders: it must reach chat() immediately to persist to
    the ingress journal and trigger busy_mode='interrupt' while preserving FIFO
    order when not shed."""
    from praisonai_bot.bots._admission import build_admission_gate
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
            if prompt == "first":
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
    gate = build_admission_gate(
        max_concurrent_runs=1, queue_depth=2, overflow_policy="reject"
    )
    session = BotSessionManager(
        platform="test",
        ingress_journal=journal,
        admission_gate=gate,
        timestamps=False,
    )
    session._busy_mode = "interrupt"
    bot._session = session
    await bot.start()
    bot._ack = SimpleNamespace(enabled=False)
    bot._streaming_config = None
    bot._maybe_send_voice_reply = AsyncMock()

    loop = asyncio.get_running_loop()

    # Turn 1 saturates the single admission slot.
    t1 = asyncio.create_task(message("first"))
    assert await loop.run_in_executor(None, turn1_entered.wait, 2.0)
    assert gate.in_flight == 1

    # Message 2 ("yes", an approval keyword that leaves turn 1 running) persists
    # to the journal and blocks in the admission queue before reaching user_lock.
    t2 = asyncio.create_task(message("yes"))
    deadline = loop.time() + 2.0
    while loop.time() < deadline and (journal.size() < 2 or gate.queued < 1):
        await asyncio.sleep(0.01)
    assert journal.size() == 2
    assert gate.queued == 1
    assert agent.active_cancel is not None and not agent.active_cancel.is_set()

    # Message 3 arrives while turn 1 runs and message 2 waits in the admission queue.
    t3 = asyncio.create_task(message("third"))

    deadline = loop.time() + 1.5
    while loop.time() < deadline:
        if agent.active_cancel.is_set() and journal.size() == 3 and gate.queued == 2:
            break
        await asyncio.sleep(0.01)

    try:
        assert agent.active_cancel.is_set(), (
            "Message 3 stalled behind ArrivalOrders while message 2 waited in AdmissionGate"
        )
        assert journal.size() == 3, (
            f"Expected all 3 messages persisted while turn 1 ran, got {journal.size()}"
        )
        assert gate.queued == 2
    finally:
        release_turn1.set()

    await asyncio.wait_for(asyncio.gather(t1, t2, t3, return_exceptions=True), 3)
    assert seen_prompts == ["first", "yes", "third"]
    assert interrupted_seen == ["first"]
    assert gate.in_flight == 0
    assert gate.queued == 0
    assert gate._ensure_sem()._value == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("factory", [_slack, _discord], ids=["slack", "discord"])
async def test_saturated_admission_gate_shed_oldest_evicts_queued_same_user_message(
    factory, monkeypatch, tmp_path
):
    """Under overflow_policy='shed_oldest', when message 2 waits in a saturated
    AdmissionGate queue, message 3 from the same user must immediately enter
    chat(), persist to the journal, and evict message 2 while turn 1 is still
    running, leaving no leaked semaphore permit."""
    from praisonai_bot.bots._admission import build_admission_gate
    from praisonai_bot.bots._ingress import InboundJournal
    from praisonai_bot.bots._session import BotSessionManager

    turn1_entered = threading.Event()
    release_turn1 = threading.Event()
    seen_prompts = []

    class _RecordingAgent:
        def __init__(self):
            self.chat_history = []

        def chat(self, prompt, **_):
            seen_prompts.append(prompt)
            if prompt == "first":
                turn1_entered.set()
                release_turn1.wait(timeout=3.0)
            return f"reply:{prompt}"

    bot, message = factory(monkeypatch, {})
    bot._agent = _RecordingAgent()
    journal = InboundJournal(tmp_path / "ingress.db")
    gate = build_admission_gate(
        max_concurrent_runs=1, queue_depth=1, overflow_policy="shed_oldest"
    )
    bot._session = BotSessionManager(
        platform="test",
        ingress_journal=journal,
        admission_gate=gate,
        timestamps=False,
    )
    await bot.start()
    bot._ack = SimpleNamespace(enabled=False)
    bot._streaming_config = None
    bot._maybe_send_voice_reply = AsyncMock()

    loop = asyncio.get_running_loop()

    t1 = asyncio.create_task(message("first"))
    assert await loop.run_in_executor(None, turn1_entered.wait, 2.0)

    t2 = asyncio.create_task(message("second"))
    deadline = loop.time() + 2.0
    while loop.time() < deadline and (journal.size() < 2 or gate.queued < 1):
        await asyncio.sleep(0.01)
    assert journal.size() == 2
    assert gate.queued == 1

    # Message 3 must reach chat() immediately and evict message 2 via shed_oldest.
    t3 = asyncio.create_task(message("third"))
    deadline = loop.time() + 1.5
    while loop.time() < deadline:
        if gate.stats()["shed"] == 1 and t2.done() and journal.size() == 3:
            break
        await asyncio.sleep(0.01)

    try:
        assert journal.size() == 3, (
            f"Message 3 did not reach chat() while turn 1 ran (journal={journal.size()})"
        )
        assert gate.stats()["shed"] == 1, (
            f"Expected message 2 to be shed by message 3 while turn 1 ran, got {gate.stats()}"
        )
        assert t2.done(), "Expected evicted message 2 task to finish immediately"
        assert gate.queued == 1
    finally:
        release_turn1.set()

    await asyncio.wait_for(asyncio.gather(t1, t2, t3), 3)
    assert seen_prompts == ["first", "third"]
    assert gate.in_flight == 0
    assert gate.queued == 0
    assert gate._ensure_sem()._value == 1


@pytest.mark.asyncio
async def test_uncontended_admission_gate_holds_arrival_order_until_active_run_registered(
    monkeypatch, tmp_path
):
    """When AdmissionGate has free capacity (not waited), turn 1 must keep
    holding ArrivalOrders across admission and history load until _active_runs
    is registered."""
    from praisonai_bot.bots._admission import build_admission_gate
    from praisonai_bot.bots._ingress import InboundJournal
    from praisonai_bot.bots._session import BotSessionManager

    load_entered = threading.Event()
    release_load = threading.Event()
    turn1_entered = threading.Event()
    release_turn1 = threading.Event()
    interrupted = []

    class _BlockingAgent:
        def __init__(self):
            self.chat_history = []
            self.interrupt_controller = None
            self.active_cancel = None

        def chat(self, prompt, cancel_token=None, **_):
            if prompt == "first":
                self.active_cancel = cancel_token
                turn1_entered.set()
                release_turn1.wait(timeout=3.0)
                if cancel_token is not None and cancel_token.is_set():
                    interrupted.append(prompt)
                    raise InterruptedError("superseded")
            return f"reply:{prompt}"

    bot, message = _discord(monkeypatch, {})
    agent = _BlockingAgent()
    bot._agent = agent
    journal = InboundJournal(tmp_path / "ingress.db")
    gate = build_admission_gate(
        max_concurrent_runs=2, queue_depth=2, overflow_policy="reject"
    )
    session = BotSessionManager(
        platform="test",
        ingress_journal=journal,
        admission_gate=gate,
        timestamps=False,
    )
    session._busy_mode = "interrupt"
    orig_load = session._load_history

    def slow_load(*args, **kwargs):
        if not load_entered.is_set():
            load_entered.set()
            release_load.wait(timeout=3.0)
        return orig_load(*args, **kwargs)

    session._load_history = slow_load
    bot._session = session
    await bot.start()
    bot._ack = SimpleNamespace(enabled=False)
    bot._streaming_config = None
    bot._maybe_send_voice_reply = AsyncMock()

    loop = asyncio.get_running_loop()
    t1 = asyncio.create_task(message("first"))
    assert await loop.run_in_executor(None, load_entered.wait, 2.0)

    # Message 2 arrives while uncontended turn 1 is still loading history.
    t2 = asyncio.create_task(message("second"))
    for _ in range(25):
        await asyncio.sleep(0)
    assert journal.size() == 1

    release_load.set()
    assert await loop.run_in_executor(None, turn1_entered.wait, 2.0)

    deadline = loop.time() + 2.0
    while loop.time() < deadline:
        if agent.active_cancel is not None and agent.active_cancel.is_set():
            break
        await asyncio.sleep(0.01)
    try:
        assert agent.active_cancel is not None and agent.active_cancel.is_set()
    finally:
        release_turn1.set()

    await asyncio.wait_for(asyncio.gather(t1, t2, return_exceptions=True), 3)
    assert interrupted == ["first"]
    assert gate.in_flight == 0
    assert gate._ensure_sem()._value == 2


@pytest.mark.asyncio
async def test_saturated_admission_gate_cancelled_waiter_leaves_no_leaked_permit():
    """Cancelling a queued AdmissionGate waiter that handed off ArrivalOrders
    must leave no leaked semaphore permit and preserve FIFO for the next waiter."""
    from praisonai_bot.bots._admission import build_admission_gate
    from praisonai_bot.bots._debounce import ArrivalOrders

    gate = build_admission_gate(
        max_concurrent_runs=1, queue_depth=2, overflow_policy="reject"
    )
    orders = ArrivalOrders()
    release_holder = asyncio.Event()
    holder_entered = asyncio.Event()
    order_ran = []

    async def holder():
        async with gate.admit(session_id="u"):
            holder_entered.set()
            order_ran.append("holder")
            await release_holder.wait()

    async def queued_turn(label):
        with orders.join("u") as place:
            await place.reached()
            with place.handoff():
                async with gate.admit(session_id="u"):
                    order_ran.append(label)

    t1 = asyncio.create_task(holder())
    await asyncio.wait_for(holder_entered.wait(), 2)

    t2 = asyncio.create_task(queued_turn("second"))
    while gate.queued < 1:
        await asyncio.sleep(0)

    t3 = asyncio.create_task(queued_turn("third"))
    # Waiter 3 must reach the admission queue immediately because waiter 2
    # handed off ArrivalOrders once queued on the semaphore.
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 1.5
    while loop.time() < deadline and gate.queued < 2:
        await asyncio.sleep(0.01)
    assert gate.queued == 2

    # Cancel waiter 2 while queued.
    t2.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t2
    assert gate.queued == 1

    release_holder.set()
    await asyncio.wait_for(asyncio.gather(t1, t3), 2)
    assert order_ran == ["holder", "third"]
    assert gate.in_flight == 0
    assert gate.queued == 0
    assert gate._ensure_sem()._value == 1
