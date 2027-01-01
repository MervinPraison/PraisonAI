"""A chat is told when its message was lost because the gateway was killed."""
import asyncio
import os
import sqlite3
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest
from praisonaiagents.bots import BotConfig

from praisonai_bot.bots import _ingress
from praisonai_bot.bots._debounce import InboundDebouncer, join_burst
from praisonai_bot.bots._dlq import OutboundDLQ
from praisonai_bot.bots._ingress import InboundJournal
from praisonai_bot.bots._session import build_session_manager
from praisonai_bot.gateway.server import WebSocketGateway

# Works on one message and is killed, or ends in an ordinary way, before the answer.
TURN = """
import asyncio, os, sys, time
from praisonaiagents.bots import BotConfig
from praisonai_bot.bots._session import build_session_manager

class SlowAgent:
    chat_history = []
    def chat(self, prompt):
        if sys.argv[1] == "answer":
            return "done"
        print("working", flush=True)
        time.sleep(1 if sys.argv[1] == "cancel" else 60)

async def main():
    session = build_session_manager(BotConfig(token="token-1"), "telegram")
    turn = asyncio.create_task(session.chat(
        SlowAgent(), "7", "hello", chat_id="42", message_id="17", thread_id="3"))
    if sys.argv[1] == "cancel":
        await asyncio.sleep(0.5)
        turn.cancel()
    await asyncio.gather(turn, return_exceptions=True)

asyncio.run(main())
"""


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    return tmp_path


class Bot:
    """The parts of a channel adapter that the gateway uses here."""

    def __init__(self, token="token-1", connected=True):
        self._session = build_session_manager(BotConfig(token=token), "telegram")
        self.connected, self.sent = connected, []

    async def send_message(self, channel_id, content, reply_to=None, thread_id=None):
        if not self.connected:
            raise RuntimeError("Bot not started")
        self.sent.append((channel_id, content, reply_to, thread_id))


def run_turn(how):
    process = subprocess.Popen(
        [sys.executable, "-c", TURN, how], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        text=True, env=dict(os.environ),
    )
    try:
        if how == "kill":
            assert process.stdout.readline() == "working\n"
            process.kill()
        process.wait(timeout=50)
    finally:
        process.kill()
        process.stdout.close()
        process.wait()


def start_gateway_with(bot):
    WebSocketGateway._replay_inbound_journal(bot)
    return asyncio.run(WebSocketGateway._report_lost_messages(bot))


def test_a_killed_turn_is_reported_exactly_once():
    run_turn("kill")
    other, first, second = Bot(token="token-2"), Bot(), Bot()
    assert start_gateway_with(other) == 0
    assert start_gateway_with(first) == 1
    assert start_gateway_with(second) == 0
    [(chat, text, reply_to, thread)] = first.sent
    assert (chat, reply_to, thread) == ("42", "17", "3")
    assert "Please send it again" in text


@pytest.mark.parametrize("how", ["answer", "cancel"])
def test_nothing_is_reported_after_a_clean_stop(how):
    run_turn(how)
    assert start_gateway_with(Bot()) == 0


def test_the_notice_waits_until_the_channel_is_connected():
    run_turn("kill")
    assert start_gateway_with(Bot(connected=False)) == 0
    assert start_gateway_with(Bot()) == 1


def test_a_started_channel_is_checked_without_a_command(monkeypatch):
    run_turn("kill")
    bot, sleep = Bot(connected=False), asyncio.sleep
    waits = []

    async def no_wait(seconds):
        waits.append(seconds)
        if len(waits) == 3:
            bot.connected = True  # the second try, minutes later, finds the channel up
        await sleep(0)

    async def main():
        WebSocketGateway._schedule_outbound_recovery(object.__new__(WebSocketGateway), bot)
        await asyncio.gather(*(asyncio.all_tasks() - {asyncio.current_task()}))

    monkeypatch.setattr(asyncio, "sleep", no_wait)
    asyncio.run(main())
    assert len(bot.sent) == 1
    assert waits[-1] > 300


def test_a_message_that_the_platform_repeats_is_answered_and_not_reported():
    class Agent:
        chat_history = []

        def chat(self, prompt):
            return "answer to " + prompt

    run_turn("kill")
    bot = Bot()
    answer = asyncio.run(bot._session.chat(
        Agent(), "7", "hello", chat_id="42", message_id="17", thread_id="3"))
    assert answer == "answer to hello"
    assert start_gateway_with(bot) == 0



def _lost_claim(bot, message_id):
    session = bot._session
    journal = session._ingress_journal
    key = journal.receive("telegram", f"default:{session._bot_key}", "42", message_id, {"thread_id": "3"})
    journal._claim_entry(key)
    previous = f"{_ingress.socket.gethostname()}|{os.getpid()}|earlier"
    with sqlite3.connect(journal.path) as db:
        db.execute("UPDATE ingress_journal SET owner = ? WHERE message_id = ?", (previous, message_id))
    return key


@pytest.mark.parametrize("during_send", [False, True])
def test_reclaimed_message_keeps_its_active_claim(monkeypatch, during_send):
    bot = Bot()
    _lost_claim(bot, "17")
    reclaimed = _lost_claim(bot, "18")
    journal = bot._session._ingress_journal

    if during_send:
        original_send = bot.send_message

        async def send(*args, **kwargs):
            journal._claim_entry(reclaimed)
            await original_send(*args, **kwargs)

        monkeypatch.setattr(bot, "send_message", send)
    else:
        original_lost = bot._session.lost_messages

        def initial_lost_then_reclaim():
            snapshot = original_lost()
            journal._claim_entry(reclaimed)
            return snapshot

        monkeypatch.setattr(bot._session, "lost_messages", initial_lost_then_reclaim)

    assert asyncio.run(WebSocketGateway._report_lost_messages(bot)) == 1
    if not during_send:
        assert bot.sent[0][2] == "17"
    with sqlite3.connect(journal.path) as db:
        assert db.execute("SELECT status FROM ingress_journal ORDER BY id").fetchall() == [
            ("completed",), ("claimed",),
        ]


@pytest.mark.parametrize("outcome", ["adapter_error", "failed_result", "unrelated_parked", "matching_parked"])
def test_only_a_durably_accepted_notice_settles_the_message(home, monkeypatch, outcome):
    bot = Bot()
    _lost_claim(bot, "17")
    bot._outbound_dlq = OutboundDLQ(home / "outbound.sqlite")

    async def send(channel_id, content, reply_to=None, thread_id=None):
        if outcome == "adapter_error":
            return SimpleNamespace(metadata={"error": "send failed"})
        if outcome == "failed_result":
            return SimpleNamespace(ok=False, error="send failed")
        await bot._outbound_dlq.enqueue_outbound(
            platform="telegram",
            channel_id=channel_id if outcome == "matching_parked" else "99",
            reply_text=content,
            thread_id=thread_id,
            reply_to=reply_to,
            error="send failed",
        )
        raise RuntimeError("send failed")

    monkeypatch.setattr(bot, "send_message", send)
    accepted = outcome == "matching_parked"
    assert asyncio.run(WebSocketGateway._report_lost_messages(bot)) == int(accepted)
    assert len(bot._session._ingress_journal.lost()) == int(not accepted)


def lost_after(journal, owner):
    """Claim one entry, then change its owner."""
    key = journal.receive("telegram", "default", "42", "17", {})
    journal._claim_entry(key)
    with sqlite3.connect(journal.path) as db:
        db.execute("UPDATE ingress_journal SET owner = ?", (owner,))
    return [entry.message_id for entry in journal.lost()]


def test_which_owner_counts_as_gone(tmp_path):
    host, pid, me = _ingress.socket.gethostname(), os.getpid(), _ingress._PROCESS
    for number, (owner, lost) in enumerate([
        (f"{host}|{pid}|{me}", []),               # this process still works on it
        (f"{host}|{pid}|earlier", ["17"]),        # same number after a restart in a container
        (f"{host}|{os.getppid()}|other", []),     # another running process
        ("another-host|1|other", []),             # cannot be looked up, and the claim is new
        (None, []),                               # written by an earlier version
    ]):
        journal = InboundJournal(tmp_path / f"{number}.sqlite")
        assert lost_after(journal, owner) == lost, owner
    journal = InboundJournal(tmp_path / "old.sqlite", claim_timeout=-1)
    assert lost_after(journal, "another-host|1|other") == ["17"]


def test_a_journal_file_of_an_earlier_version_is_opened(tmp_path):
    path = tmp_path / "ingress.sqlite"
    InboundJournal(path).receive("telegram", "default", "42", "17", {})
    with sqlite3.connect(path) as db:
        db.execute("ALTER TABLE ingress_journal DROP COLUMN owner")
    journal = InboundJournal(path)
    assert journal.size() == 1
    assert journal.receive("telegram", "default", "42", "17", {}) is not None


def test_a_cancelled_turn_gives_up_its_claim_at_once():
    class SlowAgent:
        chat_history = []

        def chat(self, prompt):
            time.sleep(1)

    session = build_session_manager(BotConfig(token="token-1"), "telegram")
    owners = []

    async def main():
        turn = asyncio.create_task(session.chat(SlowAgent(), "7", "hello", chat_id="42", message_id="17"))
        await asyncio.sleep(0.3)
        turn.cancel()
        await asyncio.gather(turn, return_exceptions=True)
        with sqlite3.connect(session._ingress_journal.path) as db:  # while the process still runs
            owners.extend(db.execute("SELECT owner FROM ingress_journal").fetchall())

    asyncio.run(main())
    assert owners == [(None,)]


def test_a_removed_channel_reports_nothing(monkeypatch):
    run_turn("kill")
    bot, sleep = Bot(), asyncio.sleep

    async def no_wait(seconds):
        await sleep(0)

    async def main():
        gateway = object.__new__(WebSocketGateway)
        gateway._channel_bots = {}  # removed before the check ran
        gateway._schedule_outbound_recovery(bot)
        await asyncio.gather(*(asyncio.all_tasks() - {asyncio.current_task()}))

    monkeypatch.setattr(asyncio, "sleep", no_wait)
    asyncio.run(main())
    assert bot.sent == []


def test_a_lost_message_out_of_attempts_is_quarantined_not_reported(tmp_path):
    journal = InboundJournal(tmp_path / "poison.sqlite", claim_timeout=-1)
    assert lost_after(journal, "another-host|1|other") == ["17"]
    with sqlite3.connect(journal.path) as db:
        db.execute("UPDATE ingress_journal SET attempts = 99, ts = ts - 1000000")
    journal.replay(keep_lost=True)
    assert journal.lost() == []
    with sqlite3.connect(journal.path) as db:
        assert db.execute("SELECT status FROM ingress_journal").fetchall() == [("quarantined",)]


def test_a_parked_notice_to_an_unthreaded_chat_is_found(tmp_path):
    from praisonai_bot.bots._dlq import OutboundDLQ

    dlq = OutboundDLQ(path=tmp_path / "out.sqlite")
    asyncio.run(dlq.begin_outbound(
        platform="telegram", channel_id="42", reply_text="n", thread_id=None, reply_to="17"))

    assert dlq._has_parked("telegram", "42", "n", "", "17")


def test_tokenless_bots_on_same_platform_do_not_steal_lost_messages():
    class TokenlessBot:
        platform = "signal"

        def __init__(self, channel_name, metadata=None):
            self._session = build_session_manager(
                BotConfig(token="", metadata=metadata or {}), "signal"
            )
            WebSocketGateway._stamp_channel_account(self, channel_name)
            self.sent = []

        async def send_message(self, channel_id, content, reply_to=None, thread_id=None):
            self.sent.append((channel_id, content, reply_to, thread_id))

    sales = TokenlessBot("signal/sales")
    support = TokenlessBot("signal/support")
    default_bot = TokenlessBot("signal")

    # Lost entry recorded by the sales bot.
    entry = sales._session._journal_entry("u1", "chat-sales", "default", "m-sales")
    key = sales._session._ingress_journal.receive(**entry, payload={"user_id": "u1", "thread_id": ""})
    sales._session._ingress_journal._claim_entry(key)
    previous = f"{_ingress.socket.gethostname()}|{os.getpid()}|earlier"
    with sqlite3.connect(sales._session._ingress_journal.path) as db:
        db.execute("UPDATE ingress_journal SET owner = ? WHERE message_id = ?", (previous, "m-sales"))

    # Sibling tokenless bot and default bot must NOT steal sales's lost entry.
    assert start_gateway_with(support) == 0
    assert start_gateway_with(default_bot) == 0

    # A restarted sales bot (fresh instance, same channel name) recovers its own entry once.
    sales_restarted = TokenlessBot("signal/sales")
    assert start_gateway_with(sales_restarted) == 1
    assert sales_restarted.sent[0][0] == "chat-sales"
    assert start_gateway_with(TokenlessBot("signal/sales")) == 0

    # Backward compatibility: a legacy unscoped single-bot entry ("default") is
    # claimed only by the unscoped default bot, not by named sibling bots.
    legacy_key = default_bot._session._ingress_journal.receive(
        "signal", "default", "chat-default", "m-legacy", {"user_id": "u2", "thread_id": ""}
    )
    default_bot._session._ingress_journal._claim_entry(legacy_key)
    with sqlite3.connect(default_bot._session._ingress_journal.path) as db:
        db.execute("UPDATE ingress_journal SET owner = ? WHERE message_id = ?", (previous, "m-legacy"))

    assert start_gateway_with(sales_restarted) == 0
    assert start_gateway_with(support) == 0
    assert start_gateway_with(default_bot) == 1
    assert default_bot.sent[0][0] == "chat-default"


def test_tokenless_bots_scoped_by_config_metadata_are_isolated():
    a = build_session_manager(BotConfig(token="", metadata={"account": "alpha"}), "webhook")
    b = build_session_manager(BotConfig(token="", metadata={"account": "beta"}), "webhook")

    entry = a._journal_entry("u1", "c1", "default", "m-alpha")
    key = a._ingress_journal.receive(**entry, payload={"user_id": "u1", "thread_id": ""})
    a._ingress_journal._claim_entry(key)
    previous = f"{_ingress.socket.gethostname()}|{os.getpid()}|earlier"
    with sqlite3.connect(a._ingress_journal.path) as db:
        db.execute("UPDATE ingress_journal SET owner = ? WHERE message_id = ?", (previous, "m-alpha"))

    assert b.lost_messages() == {}
    assert len(a.lost_messages()) == 1


@pytest.mark.parametrize("connected", [True, False])
def test_report_lost_messages_scans_journal_once_across_many_chats(monkeypatch, connected):
    bot = Bot(connected=connected)
    session = bot._session
    journal = session._ingress_journal
    previous = f"{_ingress.socket.gethostname()}|{os.getpid()}|earlier"
    for idx in range(5):
        key = journal.receive(
            "telegram",
            f"default:{session._bot_key}",
            f"chat-{idx}",
            f"msg-{idx}",
            {"thread_id": "", "user_id": f"u-{idx}"},
        )
        journal._claim_entry(key)
    with sqlite3.connect(journal.path) as db:
        db.execute("UPDATE ingress_journal SET owner = ?", (previous,))

    lost_calls = 0
    original_lost = journal.lost

    def counted_lost():
        nonlocal lost_calls
        lost_calls += 1
        return original_lost()

    monkeypatch.setattr(journal, "lost", counted_lost)

    told = asyncio.run(WebSocketGateway._report_lost_messages(bot))
    assert told == (5 if connected else 0)
    assert lost_calls == 1


def test_mid_sweep_reclaim_in_later_chat_is_still_skipped_without_rescan(monkeypatch):
    bot = Bot()
    session = bot._session
    journal = session._ingress_journal
    previous = f"{_ingress.socket.gethostname()}|{os.getpid()}|earlier"
    key1 = journal.receive(
        "telegram", f"default:{session._bot_key}", "chat-1", "m1", {"thread_id": "", "user_id": "u1"}
    )
    key2 = journal.receive(
        "telegram", f"default:{session._bot_key}", "chat-2", "m2", {"thread_id": "", "user_id": "u2"}
    )
    journal._claim_entry(key1)
    journal._claim_entry(key2)
    with sqlite3.connect(journal.path) as db:
        db.execute("UPDATE ingress_journal SET owner = ?", (previous,))

    lost_calls = 0
    original_lost = journal.lost

    def counted_lost():
        nonlocal lost_calls
        lost_calls += 1
        return original_lost()

    monkeypatch.setattr(journal, "lost", counted_lost)

    original_send = bot.send_message

    async def send_and_reclaim_chat2(channel_id, content, reply_to=None, thread_id=None):
        await original_send(channel_id, content, reply_to=reply_to, thread_id=thread_id)
        if channel_id == "chat-1":
            journal._claim_entry(key2)

    monkeypatch.setattr(bot, "send_message", send_and_reclaim_chat2)

    assert asyncio.run(WebSocketGateway._report_lost_messages(bot)) == 1
    assert [chat for chat, *_ in bot.sent] == ["chat-1"]
    assert lost_calls == 1


def test_has_parked_recognizes_legacy_restart_notice_wording(tmp_path):
    dlq = OutboundDLQ(path=tmp_path / "out.sqlite")
    legacy_notice = "I was restarted before I could answer your message. Please send it again."
    current_notice = (
        "I was restarted before I could answer your message. Please send it again. "
        "Check first whether part of it was already done."
    )
    asyncio.run(dlq.enqueue_outbound(
        platform="telegram",
        channel_id="42",
        reply_text=legacy_notice,
        thread_id="3",
        reply_to="17",
        error="send failed",
    ))

    assert dlq._has_parked("telegram", "42", current_notice, "3", "17")
    assert not dlq._has_parked("telegram", "42", "unrelated reply", "3", "17")


@pytest.mark.parametrize("connected", [True, False])
def test_legacy_parked_restart_notice_settles_without_sending_twice(home, connected):
    bot = Bot(connected=connected)
    _lost_claim(bot, "17")
    bot._outbound_dlq = OutboundDLQ(home / "outbound.sqlite")
    legacy_notice = "I was restarted before I could answer your message. Please send it again."
    asyncio.run(bot._outbound_dlq.enqueue_outbound(
        platform="telegram",
        channel_id="42",
        reply_text=legacy_notice,
        thread_id="3",
        reply_to="17",
        error="send failed",
    ))

    assert asyncio.run(WebSocketGateway._report_lost_messages(bot)) == 1
    assert bot.sent == []
    assert bot._session._ingress_journal.lost() == []
    assert bot._outbound_dlq.size() == 1


def test_token_bot_journal_entry_keeps_default_account_when_stamped():
    """CodeRabbit #79: Token-authenticated bots must not replace 'default' with
    self._account in _journal_entry(), keeping journal identity stable across restarts."""
    bot = Bot(token="token-1")
    bot.platform = "telegram"
    WebSocketGateway._stamp_channel_account(bot, "telegram/prod")

    entry = bot._session._journal_entry("u1", "chat-1", "default", "m-1")
    assert entry["account"] == f"default:{bot._session._bot_key}"

    # An explicit non-default account argument is still preserved.
    explicit = bot._session._journal_entry("u1", "chat-1", "custom", "m-2")
    assert explicit["account"] == f"custom:{bot._session._bot_key}"


@pytest.mark.parametrize("completed", [True, False])
def test_token_bot_reuses_legacy_named_account_on_redelivery(home, completed):
    bot = Bot(token="token-1")
    bot.platform = "telegram"
    WebSocketGateway._stamp_channel_account(bot, "telegram/prod")
    session = bot._session
    journal = session._ingress_journal
    key = journal.receive("telegram", f"prod:{session._bot_key}", "chat-1", "m-legacy")
    if completed:
        journal.complete(key)

    entry = session._journal_entry("u1", "chat-1", "default", "m-legacy")
    assert journal.receive(**entry) == (None if completed else key)

    explicit = session._journal_entry("u1", "chat-1", "custom", "m-legacy")
    assert explicit["account"] == f"custom:{session._bot_key}"
    assert journal.receive(**explicit) is not None


@pytest.mark.asyncio
async def test_a_burst_settles_each_members_persisted_journal_identity():
    bot = Bot(token="token-1")
    bot.platform = "telegram"
    WebSocketGateway._stamp_channel_account(bot, "telegram/prod")
    session = bot._session
    journal = session._ingress_journal
    legacy_account = f"prod:{session._bot_key}"
    current_account = f"default:{session._bot_key}"
    assert journal.receive("telegram", legacy_account, "chat-1", "m-old") is not None

    debouncer = InboundDebouncer(debounce_ms=1000)
    debouncer._max_buffered = 2
    first, last = await asyncio.gather(
        join_burst(
            debouncer, session, ("u1", "chat-1"), "old", "first",
            user_id="u1", chat_id="chat-1", message_id="m-old",
        ),
        join_burst(
            debouncer, session, ("u1", "chat-1"), "new", "second",
            user_id="u1", chat_id="chat-1", message_id="m-new",
        ),
    )
    assert first is None
    assert last.final == "old\nnew"
    assert last.items == ("first", "second")

    final_key = journal.receive("telegram", current_account, "chat-1", "m-new")
    assert final_key is not None
    session._complete_journal(final_key)

    assert journal.is_handled("telegram", legacy_account, "chat-1", "m-old")
    assert not journal.is_handled("telegram", current_account, "chat-1", "m-old")
    assert journal.is_handled("telegram", current_account, "chat-1", "m-new")


def test_tokenless_bot_with_platform_named_account_matches_lost_messages():
    """CodeRabbit #80: A tokenless bot whose account equals its platform name
    normalizes effective_account to 'default' so writer and lost_messages() match."""
    class TokenlessBot:
        platform = "signal"

        def __init__(self, metadata=None):
            self._session = build_session_manager(
                BotConfig(token="", metadata=metadata or {}), "signal"
            )
            self.sent = []

        async def send_message(self, channel_id, content, reply_to=None, thread_id=None):
            self.sent.append((channel_id, content, reply_to, thread_id))

    bot = TokenlessBot(metadata={"account": "Signal"})
    entry = bot._session._journal_entry("u1", "chat-1", "default", "m-sig")
    assert entry["account"] == "default"
    # Direct platform-named account arg also normalizes to "default" when bot_key is empty.
    assert bot._session._journal_entry("u1", "chat-1", "signal", "m-sig-2")["account"] == "default"

    key = bot._session._ingress_journal.receive(**entry, payload={"user_id": "u1", "thread_id": ""})
    bot._session._ingress_journal._claim_entry(key)
    previous = f"{_ingress.socket.gethostname()}|{os.getpid()}|earlier"
    with sqlite3.connect(bot._session._ingress_journal.path) as db:
        db.execute("UPDATE ingress_journal SET owner = ? WHERE message_id = ?", (previous, "m-sig"))

    restarted = TokenlessBot(metadata={"account": "Signal"})
    assert len(restarted._session.lost_messages()) == 1
    assert start_gateway_with(restarted) == 1
    assert restarted.sent[0][0] == "chat-1"


def test_reclaim_during_has_parked_await_suppresses_false_lost_notice(home, monkeypatch):
    """CodeRabbit #88: Entries reclaimed while awaiting has_parked() must not
    trigger a false LOST_MESSAGE_NOTICE."""
    bot = Bot()
    reclaimed = _lost_claim(bot, "17")
    journal = bot._session._ingress_journal
    bot._outbound_dlq = OutboundDLQ(home / "outbound.sqlite")

    def has_parked_during_which_reclaim(*args, **kwargs):
        journal._claim_entry(reclaimed)
        return False

    monkeypatch.setattr(bot._outbound_dlq, "_has_parked", has_parked_during_which_reclaim)

    assert asyncio.run(WebSocketGateway._report_lost_messages(bot)) == 0
    assert bot.sent == []
    with sqlite3.connect(journal.path) as db:
        assert db.execute("SELECT status FROM ingress_journal").fetchall() == [("claimed",)]


def test_recheck_replacement_target_for_parked_lost_notice(home, monkeypatch):
    from praisonai_bot.bots._dlq import LOST_MESSAGE_NOTICE

    bot = Bot()
    _lost_claim(bot, "16")
    reclaimed = _lost_claim(bot, "17")
    journal = bot._session._ingress_journal
    bot._outbound_dlq = OutboundDLQ(home / "outbound.sqlite")
    asyncio.run(bot._outbound_dlq.enqueue_outbound(
        platform="telegram",
        channel_id="42",
        thread_id="3",
        reply_to="16",
        reply_text=LOST_MESSAGE_NOTICE,
        error="send failed",
    ))
    original_has_parked = bot._outbound_dlq._has_parked
    probes = []

    def has_parked(platform, chat_id, notice, thread_id, message_id):
        probes.append(message_id)
        if message_id == "17":
            journal._claim_entry(reclaimed)
        return original_has_parked(platform, chat_id, notice, thread_id, message_id)

    monkeypatch.setattr(bot._outbound_dlq, "_has_parked", has_parked)

    assert asyncio.run(WebSocketGateway._report_lost_messages(bot)) == 1
    assert probes == ["17", "16"]
    assert bot.sent == []
    assert journal.lost() == []
