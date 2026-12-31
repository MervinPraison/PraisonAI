"""Regression tests for VER-06: queued commands and /retry cut by restart get notice."""

from __future__ import annotations

import asyncio
import itertools
import json
import os
import sqlite3
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from praisonaiagents.bots import BotConfig
from praisonaiagents.hooks import HookEvent, HookRegistry, HookRunner
from praisonai_bot.bots import _ingress
from praisonai_bot.bots._admission import AdmissionRejected
from praisonai_bot.bots._commands import handle_queue_command
from praisonai_bot.bots._ingress import InboundJournal
from praisonai_bot.bots._run_control import RunDecision, SessionRunControl
from praisonai_bot.bots._session import RESTART_NOTICE, BotSessionManager, _TurnNotice, build_session_manager
from praisonai_bot.gateway.pairing import PairingStore
from praisonai_bot.gateway.server import WebSocketGateway


# ---------------------------------------------------------------------------
# Helpers for inbound-journal / restart-recovery tests
# ---------------------------------------------------------------------------


class _RecoveryBot:
    """Minimal bot adapter exposing the attributes WebSocketGateway recovery uses."""

    def __init__(self, session: BotSessionManager):
        self._session = session
        self.sent: list[tuple[str, str, str | None, str | None]] = []

    async def send_message(self, channel_id, content, reply_to=None, thread_id=None):
        self.sent.append((channel_id, content, reply_to, thread_id))


def _simulate_process_crash(journal: InboundJournal) -> None:
    """Rewrite current-process owner stamps to an earlier dead process."""
    dead_owner = f"{_ingress.socket.gethostname()}|{os.getpid()}|previous-process"
    with sqlite3.connect(journal.path) as db:
        db.execute("UPDATE ingress_journal SET owner = ? WHERE owner IS NOT NULL", (dead_owner,))


def _recover_after_restart(bot: _RecoveryBot) -> int:
    WebSocketGateway._replay_inbound_journal(bot)
    return asyncio.run(WebSocketGateway._report_lost_messages(bot))


# ---------------------------------------------------------------------------
# Part 1: Queued /queue <msg> and chat_with_run_control journaling
# ---------------------------------------------------------------------------


def test_queued_message_is_journaled_and_reported_as_lost_on_restart(tmp_path, monkeypatch):
    """A /queue <msg> parked in run control must be journaled and notified after a crash."""
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    run_control = SessionRunControl(busy_mode="queue")
    session = build_session_manager(
        BotConfig(token="token-ver06"), "telegram", run_control=run_control
    )

    # Simulate an active in-flight turn for user "7".
    assert asyncio.run(run_control.submit("7", "running turn")) == RunDecision.RUN_NOW

    # User queues a follow-up via /queue while the turn is busy.
    reply = handle_queue_command(
        session,
        "7",
        "follow-up work",
        chat_id="42",
        thread_id="3",
        message_id="99",
    )
    assert "queued" in reply.lower() or "noted" in reply.lower()

    # Process crashes before the queued message ever runs.
    _simulate_process_crash(session._ingress_journal)

    # Next process starts up and runs journal replay + lost-message reporting.
    restarted_session = build_session_manager(BotConfig(token="token-ver06"), "telegram")
    bot = _RecoveryBot(restarted_session)
    assert _recover_after_restart(bot) == 1
    assert len(bot.sent) == 1
    chat, text, reply_to, thread = bot.sent[0]
    assert (chat, reply_to, thread) == ("42", "99", "3")
    assert "Please send it again" in text

    # Reported exactly once — a second startup sends nothing.
    second_bot = _RecoveryBot(build_session_manager(BotConfig(token="token-ver06"), "telegram"))
    assert _recover_after_restart(second_bot) == 0


def test_queued_message_completed_normally_is_not_reported_as_lost(tmp_path, monkeypatch):
    """Queued /queue follow-ups drained by chat_with_run_control settle cleanly with no restart notice."""
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    run_control = SessionRunControl(busy_mode="queue")
    session = build_session_manager(
        BotConfig(token="token-ver06-ok"), "telegram", run_control=run_control
    )
    prompts_seen: list[str] = []

    class _Agent:
        name = "test"
        chat_history: list = []
        interrupt_controller = None

        def chat(self, prompt, **kwargs):
            prompts_seen.append(prompt)
            return f"done:{prompt}"

    async def _run():
        real_chat = session.chat

        async def _chat_with_mid_run_queue(agent, user_id, prompt, *args, **kwargs):
            if prompt == "first":
                handle_queue_command(
                    session,
                    user_id,
                    "follow-up one",
                    chat_id="42",
                    thread_id="3",
                    message_id="101",
                )
                handle_queue_command(
                    session,
                    user_id,
                    "follow-up two",
                    chat_id="42",
                    thread_id="3",
                    message_id="102",
                )
                # Let scheduled _submit tasks execute before first turn ends.
                await asyncio.sleep(0.05)
            return await real_chat(agent, user_id, prompt, *args, **kwargs)

        monkeypatch.setattr(session, "chat", _chat_with_mid_run_queue)
        return await session.chat_with_run_control(
            _Agent(),
            "7",
            "first",
            chat_id="42",
            thread_id="3",
            message_id="100",
        )

    result = asyncio.run(_run())
    assert prompts_seen == ["first", "follow-up one\nfollow-up two"]
    assert result["response"] == "done:follow-up one\nfollow-up two"

    # Every message (initial + both merged /queue messages) is completed, none lost.
    journal = session._ingress_journal
    with sqlite3.connect(journal.path) as db:
        rows = db.execute(
            "SELECT message_id, status FROM ingress_journal ORDER BY message_id"
        ).fetchall()
    assert rows == [("100", "completed"), ("101", "completed"), ("102", "completed")]

    _simulate_process_crash(journal)
    bot = _RecoveryBot(build_session_manager(BotConfig(token="token-ver06-ok"), "telegram"))
    assert _recover_after_restart(bot) == 0


def test_chat_with_run_control_queued_message_reported_on_crash(tmp_path, monkeypatch):
    """A mid-run message queued via chat_with_run_control is journaled and notified if lost."""
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    run_control = SessionRunControl(busy_mode="queue")
    session = build_session_manager(
        BotConfig(token="token-ver06-rc"), "telegram", run_control=run_control
    )

    async def _run():
        assert await run_control.submit("7", "busy") == RunDecision.RUN_NOW
        res = await session.chat_with_run_control(
            MagicMock(),
            "7",
            "queued via run control",
            chat_id="42",
            thread_id="3",
            message_id="202",
        )
        assert res["metadata"]["queued"] is True

    asyncio.run(_run())
    _simulate_process_crash(session._ingress_journal)

    bot = _RecoveryBot(build_session_manager(BotConfig(token="token-ver06-rc"), "telegram"))
    assert _recover_after_restart(bot) == 1
    assert bot.sent[0][0] == "42"
    assert bot.sent[0][2] == "202"


def test_queued_message_cancelled_by_stop_is_not_reported_as_lost(tmp_path, monkeypatch):
    """A /queue follow-up cancelled by /stop must not trigger a bogus restart notice later."""
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    run_control = SessionRunControl(busy_mode="queue")
    session = build_session_manager(
        BotConfig(token="token-ver06-stop"), "telegram", run_control=run_control
    )

    assert asyncio.run(run_control.submit("7", "busy")) == RunDecision.RUN_NOW
    handle_queue_command(
        session, "7", "cancel me", chat_id="42", thread_id="3", message_id="303"
    )
    assert asyncio.run(run_control.stop("7")) is True

    _simulate_process_crash(session._ingress_journal)
    bot = _RecoveryBot(build_session_manager(BotConfig(token="token-ver06-stop"), "telegram"))
    assert _recover_after_restart(bot) == 0


# ---------------------------------------------------------------------------
# Part 2 & 3: Telegram queued slash commands & /retry cut by drain()
# ---------------------------------------------------------------------------


class _FakeTelegram:
    """Minimal in-memory Telegram Bot API transport (no network)."""

    ids = itertools.count(500)

    def __init__(self):
        self.updates: list[dict] = []
        self.sent: list[str] = []
        self.chats: list[int] = []
        self.threads: list[int | None] = []

    def say(self, *texts, user=5, chat=5, **fields):
        for text in texts:
            number = next(self.ids)
            message = {
                "message_id": number,
                "date": int(time.time()),
                "text": text,
                "chat": {"id": chat, "type": "private" if chat > 0 else "group"},
                "from": {"id": user, "is_bot": False, "first_name": "A"},
            }
            if text.startswith("/"):
                cmd_len = len(text.split(maxsplit=1)[0])
                message["entities"] = [{"type": "bot_command", "offset": 0, "length": cmd_len}]
            message.update(fields)
            self.updates.append({"update_id": number, "message": message})

    async def until(self, check):
        for _ in range(500):
            if check():
                return
            await asyncio.sleep(0.01)
        raise AssertionError(f"timed out, sent={self.sent}, chats={self.chats}")


class _ControllableAgent:
    name, llm, instructions = "slow", "test", ""

    def __init__(self):
        self.chat_history: list = []
        self.calls: list[str] = []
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
def tg_start(request, monkeypatch, tmp_path):
    pytest.importorskip("telegram")
    from telegram.ext import Application
    from telegram.request import BaseRequest
    from praisonai_bot.bots import telegram as tg_module

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / ".praisonai"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setattr(
        tg_module,
        "PairingStore",
        lambda: PairingStore(store_dir=str(tmp_path / "pairing"), secret="test-secret"),
    )

    api = _FakeTelegram()

    class _Req(BaseRequest):
        read_timeout = 5

        async def initialize(self):
            pass

        async def shutdown(self):
            pass

        async def do_request(self, url, method, request_data=None, **kwargs):
            name = url.rsplit("/", 1)[1]
            params = request_data.parameters if request_data else {}
            result: object = True
            if name == "getMe":
                result = {"id": 1, "is_bot": True, "first_name": "B", "username": "b_bot"}
            elif name == "getUpdates":
                await asyncio.sleep(0.01)
                result, api.updates = api.updates, []
            elif name == "sendMessage":
                api.sent.append(params["text"])
                api.chats.append(int(params["chat_id"]))
                api.threads.append(params.get("message_thread_id"))
                result = {"message_id": 999, "date": 1, "chat": {"id": 5, "type": "private"}}
            return 200, json.dumps({"ok": True, "result": result}).encode()

    builder = Application.builder
    monkeypatch.setattr(
        Application,
        "builder",
        staticmethod(lambda: builder().request(_Req()).get_updates_request(_Req())),
    )

    async def _start(**config):
        agent = _ControllableAgent()
        bot = tg_module.TelegramBot(
            token="1:x",
            agent=agent,
            config=BotConfig(
                token="1:x",
                allowed_users=["5", "6"],
                polling_interval=0.01,
                **{"typing_indicator": False, **config},
            ),
        )
        if request.param == "gateway":
            gateway = SimpleNamespace(
                _record_channel_inbound=lambda name: None,
                _determine_routing_context=lambda *a, **k: "dm",
                _build_route_facts=lambda *a, **k: None,
                _resolve_agent_for_message=lambda *a, **k: None,
                _resolve_tool_policy_for_message=lambda *a, **k: None,
                _resolve_profile_for_message=lambda *a, **k: None,
            )
            task = asyncio.create_task(
                WebSocketGateway._start_telegram_bot_polling(gateway, "telegram", bot)
            )
        else:
            task = asyncio.create_task(bot.start())
        await api.until(lambda: bot.is_running and bot._application.running)
        api.bot = bot

        async def stop():
            agent.release.set()
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        return api, agent, stop

    return _start


@pytest.mark.parametrize("command", ["/model", "/new", "/compress", "/undo", "/resume", "/reasoning", "/customcmd"])
@pytest.mark.asyncio
async def test_queued_slash_command_in_turn_order_gets_restart_notice(tg_start, command):
    """A slash command waiting in in_turn_order / turn_lock gets RESTART_NOTICE when drain cuts it."""
    api, agent, stop = await tg_start()
    try:
        api.say("long task", user=5, chat=5)
        await api.until(lambda: agent.calls == ["long task"])

        # User 6 sends a turn-ordered slash command while user 5's turn is running.
        api.say(command, user=6, chat=6)
        await api.until(lambda: len(api.bot._unanswered) >= 2)

        assert await api.bot.drain(0.2) >= 1
        notices = [chat for chat, text in zip(api.chats, api.sent) if text == RESTART_NOTICE]
        assert sorted(notices) == [5, 6]
        assert api.bot._unanswered == {}
    finally:
        await stop()


@pytest.mark.asyncio
async def test_retry_cut_while_executing_gets_restart_notice(tg_start):
    """/retry cut mid-execution by drain() must send RESTART_NOTICE."""
    api, agent, stop = await tg_start()
    try:
        # Complete an initial turn so /retry has a previous message to replay.
        agent.release.set()
        api.say("first question", user=5, chat=5)
        await api.until(lambda: "answer to first question" in api.sent)

        # Now block the agent for the retried turn.
        agent.release.clear()
        api.sent.clear()
        api.chats.clear()

        api.say("/retry", user=5, chat=5)
        await api.until(lambda: len(agent.calls) == 2)

        assert await api.bot.drain(0.2) >= 1
        assert RESTART_NOTICE in api.sent
        assert api.bot._unanswered == {}
    finally:
        await stop()


@pytest.mark.asyncio
async def test_retry_cut_while_waiting_in_turn_order_gets_restart_notice(tg_start):
    """/retry waiting behind another running turn must get RESTART_NOTICE when drain cuts it."""
    api, agent, stop = await tg_start()
    try:
        api.say("slow turn", user=5, chat=5)
        await api.until(lambda: agent.calls == ["slow turn"])

        api.say("/retry", user=6, chat=6)
        await api.until(lambda: len(api.bot._unanswered) >= 2)

        assert await api.bot.drain(0.2) >= 1
        notices = [chat for chat, text in zip(api.chats, api.sent) if text == RESTART_NOTICE]
        assert sorted(notices) == [5, 6]
        assert api.bot._unanswered == {}
    finally:
        await stop()


@pytest.mark.asyncio
async def test_unauthorized_queued_slash_command_gets_no_restart_notice(tg_start):
    """An unauthorized stranger's queued slash command must NOT receive RESTART_NOTICE."""
    api, agent, stop = await tg_start(unknown_user_policy="deny")
    try:
        api.say("slow turn", user=5, chat=5)
        await api.until(lambda: agent.calls == ["slow turn"])

        # Stranger (user 99) is not in allowed_users ["5", "6"].
        api.say("/model", user=99, chat=99)
        await asyncio.sleep(0.15)

        assert await api.bot.drain(0.2) >= 1
        notices = [chat for chat, text in zip(api.chats, api.sent) if text == RESTART_NOTICE]
        assert notices == [5]
        assert api.bot._unanswered == {}
    finally:
        await stop()


@pytest.mark.asyncio
async def test_completed_slash_command_cleans_up_unanswered(tg_start):
    """A slash command that finishes normally leaves _unanswered empty and gets no notice."""
    api, agent, stop = await tg_start()
    try:
        api.say("/new", user=5, chat=5)
        await api.until(lambda: any("Session reset" in t for t in api.sent))
        assert api.bot._unanswered == {}
        assert await api.bot.drain(0.2) == 0
        assert RESTART_NOTICE not in api.sent
    finally:
        await stop()


@pytest.mark.asyncio
async def test_retry_answered_before_slow_sent_hook_gets_no_duplicate_notice(tg_start):
    """Once /retry has delivered its reply, a slow MESSAGE_SENT hook cut by drain sends no notice."""
    api, agent, stop = await tg_start()
    agent.release.set()
    try:
        api.say("initial", user=5, chat=5)
        await api.until(lambda: "answer to initial" in api.sent)
        # Wait for the initial turn's post-send hooks to finish before registering
        # the slow MESSAGE_SENT hook for /retry.
        await asyncio.sleep(0.05)

        entered = threading.Event()
        release_hook = threading.Event()
        registry = HookRegistry()

        def slow_sent(data):
            entered.set()
            release_hook.wait(5)

        registry.register_function(HookEvent.MESSAGE_SENT, slow_sent, name="slow_sent")
        agent._hook_runner = HookRunner(registry)

        api.sent.clear()
        api.say("/retry", user=5, chat=5)
        await api.until(lambda: "answer to initial" in api.sent and entered.is_set())
        try:
            assert await api.bot.drain(0.2) >= 1
            assert RESTART_NOTICE not in api.sent
        finally:
            release_hook.set()
    finally:
        await stop()


# ---------------------------------------------------------------------------
# Part 4: Discord & Slack /queue journaling + /retry draining parity
# ---------------------------------------------------------------------------


def test_slack_queue_passes_message_id_and_journals_for_restart(tmp_path, monkeypatch):
    """Slack /queue passes chat_id/thread_id/message_id so lost queued messages get notified."""
    from praisonai_bot.bots.slack import SlackBot

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    run_control = SessionRunControl(busy_mode="queue")
    session = build_session_manager(
        BotConfig(token="slack-ver06-token"), "slack", run_control=run_control
    )
    assert asyncio.run(run_control.submit("U1", "busy")) == RunDecision.RUN_NOW

    bot = SlackBot(token="slack-ver06-token", app_token="slack-app-token", config=BotConfig(token="slack-ver06-token"))
    bot._session = session
    bot.route_turn = AsyncMock()
    say = AsyncMock()
    event = {"user": "U1", "channel": "C1", "thread_ts": "1700.001", "ts": "1700.002", "text": "/queue follow up"}

    async def _run():
        handled = await bot._run_text_command("/queue follow up", event, say, MagicMock())
        assert handled is True
        await asyncio.sleep(0.05)

    asyncio.run(_run())
    _simulate_process_crash(session._ingress_journal)

    recovered_bot = _RecoveryBot(
        build_session_manager(BotConfig(token="slack-ver06-token"), "slack")
    )
    assert _recover_after_restart(recovered_bot) == 1
    assert recovered_bot.sent[0][0] == "C1"
    assert recovered_bot.sent[0][2] == "1700.002"
    assert recovered_bot.sent[0][3] == "1700.001"


def test_slack_retry_while_draining_replies_restart_notice_directly(tmp_path, monkeypatch):
    """Slack /retry while draining returns RESTART_NOTICE without promising a retry first."""
    from praisonai_bot.bots.slack import SlackBot

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    bot = SlackBot(token="slack-ver06-drain", app_token="slack-app-token", config=BotConfig(token="slack-ver06-drain"))
    bot._session._draining = True
    bot._session._histories[bot._session._storage_key("U1")] = [
        {"role": "user", "content": "prev msg"}
    ]
    bot.route_turn = AsyncMock()
    say = AsyncMock()
    event = {"user": "U1", "channel": "C1", "ts": "1700.010", "text": "/retry"}

    asyncio.run(bot._run_text_command("/retry", event, say, MagicMock()))
    texts = [call.kwargs.get("text") for call in say.await_args_list]
    assert texts == [RESTART_NOTICE]


def test_discord_queue_and_retry_while_draining(tmp_path, monkeypatch):
    """Discord /queue passes message_id to journal; /retry while draining replies RESTART_NOTICE."""
    import sys
    import types

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    events: dict[str, object] = {}

    class _FakeIntents:
        message_content = False
        members = False
        guilds = False
        reactions = False

        @staticmethod
        def default():
            return _FakeIntents()

    class _FakeClient:
        def __init__(self, command_prefix=None, intents=None):
            self.user = SimpleNamespace(id=999, name="bot", mentioned_in=lambda m: False)

        def event(self, fn):
            events[fn.__name__] = fn
            return fn

        async def start(self, token):
            return None

    fake_discord = types.ModuleType("discord")
    fake_discord.Intents = _FakeIntents
    fake_discord.Client = _FakeClient
    fake_ext = types.ModuleType("discord.ext")
    fake_commands = types.ModuleType("discord.ext.commands")
    fake_commands.Bot = _FakeClient
    fake_ext.commands = fake_commands
    fake_discord.ext = fake_ext
    monkeypatch.setitem(sys.modules, "discord", fake_discord)
    monkeypatch.setitem(sys.modules, "discord.ext", fake_ext)
    monkeypatch.setitem(sys.modules, "discord.ext.commands", fake_commands)

    from praisonai_bot.bots.discord import DiscordBot

    run_control = SessionRunControl(busy_mode="queue")
    session = build_session_manager(
        BotConfig(token="discord-ver06.token", allowed_users=["10"]),
        "discord",
        run_control=run_control,
    )
    assert asyncio.run(run_control.submit("10", "busy")) == RunDecision.RUN_NOW

    bot = DiscordBot(
        token="discord-ver06.token",
        config=BotConfig(token="discord-ver06.token", allowed_users=["10"]),
    )
    bot._session = session
    bot.route_turn = AsyncMock()
    asyncio.run(bot.start())

    def _msg(content: str, mid: int):
        msg = SimpleNamespace(
            id=mid,
            content=content,
            author=SimpleNamespace(id=10, name="alice", display_name="Alice", bot=False),
            channel=SimpleNamespace(id=77, name="dm", type=SimpleNamespace(name="private")),
            guild=None,
            attachments=[],
            stickers=[],
            reference=None,
            created_at=None,
            reply=AsyncMock(),
        )
        return msg

    async def _run_queue():
        m = _msg("/queue later task", 808)
        await events["on_message"](m)
        await asyncio.sleep(0.05)
        return m

    q_msg = asyncio.run(_run_queue())
    assert q_msg.reply.await_count == 1
    _simulate_process_crash(session._ingress_journal)
    recovered = _RecoveryBot(
        build_session_manager(BotConfig(token="discord-ver06.token"), "discord")
    )
    assert _recover_after_restart(recovered) == 1
    assert recovered.sent[0][0] == "77"
    assert recovered.sent[0][2] == "808"

    # Now verify /retry while draining replies RESTART_NOTICE directly.
    session._draining = True
    session._histories[session._storage_key("10")] = [{"role": "user", "content": "prev"}]
    r_msg = _msg("/retry", 809)
    asyncio.run(events["on_message"](r_msg))
    assert [c.args[0] for c in r_msg.reply.await_args_list] == [RESTART_NOTICE]


@pytest.mark.asyncio
async def test_telegram_queue_passes_message_id_and_journals_for_restart(tg_start, tmp_path):
    """Telegram /queue <msg> passes chat_id/message_id so lost queued work is notified after crash."""
    api, agent, stop = await tg_start()
    try:
        run_control = SessionRunControl(busy_mode="queue")
        api.bot._session._run_control = run_control
        assert await run_control.submit("5", "busy") == RunDecision.RUN_NOW

        api.say("/queue remember this", user=5, chat=5)
        await api.until(lambda: any("noted" in t.lower() or "queued" in t.lower() for t in api.sent))
        await asyncio.sleep(0.05)

        _simulate_process_crash(api.bot._session._ingress_journal)
        recovered = _RecoveryBot(
            build_session_manager(BotConfig(token="1:x"), "telegram")
        )
        WebSocketGateway._replay_inbound_journal(recovered)
        assert await WebSocketGateway._report_lost_messages(recovered) == 1
        assert recovered.sent[0][0] == "5"
    finally:
        await stop()


# ---------------------------------------------------------------------------
# Part 5: Adversarial review regressions (preclaim release, admission shed,
# atomic route selection, denied command policy)
# ---------------------------------------------------------------------------


def test_shared_agent_lock_admission_rejection_releases_preclaimed_entry(tmp_path, monkeypatch):
    """AdmissionRejected on shared agent_lock releases a preclaimed journal entry."""
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    session = build_session_manager(BotConfig(token="token-ver06-agentlock"), "telegram")

    class _RejectingLock:
        async def acquire(self):
            raise AdmissionRejected("Server busy")

        def release(self):
            pass

    class _Agent:
        name = "shared"
        chat_history: list = []

        def chat(self, prompt, **kwargs):
            raise AssertionError("agent.chat should not run when agent_lock rejects")

    agent = _Agent()
    monkeypatch.setattr(session, "_get_agent_lock", lambda _a: _RejectingLock())

    key = session.journal_queued_message(
        "7", "hello", chat_id="42", thread_id="3", message_id="401"
    )
    assert key is not None
    entry_key = tuple(session._journal_entry("7", "42", "default", "401").values())
    session._preclaimed_journal[entry_key] = key

    result = asyncio.run(
        session.chat(agent, "7", "hello", chat_id="42", thread_id="3", message_id="401")
    )
    assert isinstance(result, _TurnNotice)
    assert result != RESTART_NOTICE

    journal = session._ingress_journal
    with sqlite3.connect(journal.path) as db:
        rows = db.execute(
            "SELECT message_id, status FROM ingress_journal ORDER BY message_id"
        ).fetchall()
    assert rows == [("401", "pending")]

    # Released entry must not trigger a false restart notice after a crash.
    _simulate_process_crash(journal)
    bot = _RecoveryBot(build_session_manager(BotConfig(token="token-ver06-agentlock"), "telegram"))
    assert _recover_after_restart(bot) == 0


def test_merged_queued_messages_admission_rejection_releases_all_claims(tmp_path, monkeypatch):
    """When merged queued messages hit AdmissionRejected, none are marked completed or left claimed."""
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    run_control = SessionRunControl(busy_mode="queue")
    session = build_session_manager(
        BotConfig(token="token-ver06-shed"), "telegram", run_control=run_control
    )
    reject_next = {"enabled": False}

    class _ToggleLock:
        async def acquire(self):
            if reject_next["enabled"]:
                raise AdmissionRejected("Too busy right now")

        def release(self):
            pass

    class _Agent:
        name = "test"
        chat_history: list = []
        interrupt_controller = None

        def chat(self, prompt, **kwargs):
            return f"done:{prompt}"

    monkeypatch.setattr(session, "_get_agent_lock", lambda _a: _ToggleLock())

    async def _run():
        real_chat = session.chat

        async def _chat_hook(agent, user_id, prompt, *args, **kwargs):
            if prompt == "first":
                handle_queue_command(
                    session,
                    user_id,
                    "queued one",
                    chat_id="42",
                    thread_id="3",
                    message_id="501",
                )
                handle_queue_command(
                    session,
                    user_id,
                    "queued two",
                    chat_id="42",
                    thread_id="3",
                    message_id="502",
                )
                await asyncio.sleep(0.05)
                resp = await real_chat(agent, user_id, prompt, *args, **kwargs)
                reject_next["enabled"] = True
                return resp
            return await real_chat(agent, user_id, prompt, *args, **kwargs)

        monkeypatch.setattr(session, "chat", _chat_hook)
        return await session.chat_with_run_control(
            _Agent(),
            "7",
            "first",
            chat_id="42",
            thread_id="3",
            message_id="500",
        )

    result = asyncio.run(_run())
    assert isinstance(result["response"], _TurnNotice)
    assert result["response"] != RESTART_NOTICE

    journal = session._ingress_journal
    with sqlite3.connect(journal.path) as db:
        rows = db.execute(
            "SELECT message_id, status FROM ingress_journal ORDER BY message_id"
        ).fetchall()
    # Initial turn completed; both merged queued turns released back to pending (not completed, not claimed).
    assert rows == [("500", "completed"), ("501", "pending"), ("502", "pending")]

    _simulate_process_crash(journal)
    bot = _RecoveryBot(build_session_manager(BotConfig(token="token-ver06-shed"), "telegram"))
    assert _recover_after_restart(bot) == 0


def test_merged_pending_items_select_route_atomically(tmp_path, monkeypatch):
    """Merged pending items select (message_id, chat_id, thread_id, account) from one item without hybrid routes."""
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    run_control = SessionRunControl(busy_mode="queue")
    session = build_session_manager(
        BotConfig(token="token-ver06-route"),
        "telegram",
        run_control=run_control,
    )
    session._session_scope = "per_chat"
    recorded_calls: list[dict] = []

    class _Agent:
        name = "test"
        chat_history: list = []
        interrupt_controller = None

        def chat(self, prompt, **kwargs):
            return f"done:{prompt}"

    async def _run():
        real_chat = session.chat

        async def _spy_chat(agent, user_id, prompt, chat_id="", thread_id="", user_name="", **kwargs):
            recorded_calls.append(
                {
                    "prompt": prompt,
                    "chat_id": chat_id,
                    "thread_id": thread_id,
                    "account": kwargs.get("account", "default"),
                    "message_id": kwargs.get("message_id"),
                }
            )
            if prompt == "initial":
                # Item 1 has chat-A, thread-A, acct-A.
                handle_queue_command(
                    session,
                    user_id,
                    "from-chat-a",
                    chat_id="chat-A",
                    thread_id="thread-A",
                    account="acct-A",
                    message_id="601",
                )
                # Item 2 has chat-B, NO thread_id, default account.
                handle_queue_command(
                    session,
                    user_id,
                    "from-chat-b",
                    chat_id="chat-B",
                    thread_id="",
                    account="default",
                    message_id="602",
                )
                await asyncio.sleep(0.05)
            return await real_chat(
                agent, user_id, prompt, chat_id, thread_id, user_name, **kwargs
            )

        monkeypatch.setattr(session, "chat", _spy_chat)
        return await session.chat_with_run_control(
            _Agent(),
            "7",
            "initial",
            chat_id="chat-0",
            thread_id="thread-0",
            account="acct-0",
            message_id="600",
        )

    asyncio.run(_run())
    assert len(recorded_calls) == 2
    resumed = recorded_calls[1]
    assert resumed == {
        "prompt": "from-chat-a\nfrom-chat-b",
        "chat_id": "chat-B",
        "thread_id": "",
        "account": "default",
        "message_id": "602",
    }

    with sqlite3.connect(session._ingress_journal.path) as db:
        rows = db.execute(
            "SELECT message_id, status FROM ingress_journal ORDER BY message_id"
        ).fetchall()
    assert rows == [("600", "completed"), ("601", "completed"), ("602", "completed")]


@pytest.mark.parametrize("denied_cmd", ["/learn", "/model", "/model@b_bot"])
@pytest.mark.asyncio
async def test_denied_queued_slash_command_gets_no_restart_notice(tg_start, denied_cmd):
    """A command denied by _command_policy queued during a turn must NOT receive RESTART_NOTICE."""
    api, agent, stop = await tg_start(
        metadata={"admin_users": ["5"], "user_allowed_commands": ["status", "new"]}
    )
    try:
        api.say("slow turn", user=5, chat=5)
        await api.until(lambda: agent.calls == ["slow turn"])

        # User 6 is an allowed user, but denied /learn and /model by command policy.
        api.say(denied_cmd, user=6, chat=6)
        await asyncio.sleep(0.15)
        assert len(api.bot._unanswered) == 1

        assert await api.bot.drain(0.2) >= 1
        notices = [chat for chat, text in zip(api.chats, api.sent) if text == RESTART_NOTICE]
        assert notices == [5]
        assert api.bot._unanswered == {}
    finally:
        await stop()
