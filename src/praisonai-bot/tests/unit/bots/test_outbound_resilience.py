"""Tests for the shared OutboundResilienceMixin used by all bot adapters.

Verifies that every adapter wrapping its raw send in ``deliver_outbound`` gets
the same durable behaviour Telegram has always had: transient failures are
retried with backoff and permanent failures are parked in the outbound DLQ
instead of silently dropping the agent's reply.
"""

from __future__ import annotations

import hashlib
from types import SimpleNamespace

import pytest

from praisonai_bot.bots._outbound_resilience import OutboundResilienceMixin
from praisonai_bot.bots._resilience import BackoffPolicy


@pytest.fixture(autouse=True)
def _isolate_praisonai_home(monkeypatch, tmp_path):
    """Keep the default outbound DLQ (#3446) off the real ``~/.praisonai``."""
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))


class _FakeAdapter(OutboundResilienceMixin):
    _outbound_platform = "slack"

    def __init__(self, config=None):
        self.config = config


def _resilience_config(dlq_path):
    """Duck-typed config enabling the outbound DLQ with fast backoff."""
    outbound = SimpleNamespace(
        enabled=True,
        initial_ms=1,
        max_ms=2,
        factor=1.0,
        max_attempts=3,
        jitter=0.0,
        dlq_path=str(dlq_path),
    )
    return SimpleNamespace(outbound_resilience=outbound)


@pytest.mark.asyncio
async def test_success_passes_through():
    adapter = _FakeAdapter()

    async def send():
        return "ok"

    result = await adapter.deliver_outbound(
        send, channel_id="c1", reply_text="hi"
    )
    assert result == "ok"


@pytest.mark.asyncio
async def test_transient_error_is_retried():
    """A transient error succeeds on a later attempt without raising."""
    adapter = _FakeAdapter()
    # Tight backoff so the test is fast.
    adapter._outbound_resilience_ready = True
    adapter._outbound_backoff = BackoffPolicy(initial_ms=1, max_ms=2, factor=1.0, max_attempts=3)
    adapter._outbound_dlq = None

    attempts = {"n": 0}

    async def flaky():
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise ConnectionError("connection reset by peer")
        return "delivered"

    result = await adapter.deliver_outbound(
        flaky, channel_id="c1", reply_text="hi"
    )
    assert result == "delivered"
    assert attempts["n"] == 3


@pytest.mark.asyncio
async def test_permanent_failure_parked_in_dlq(tmp_path):
    """A permanent failure parks the reply in the DLQ and re-raises."""
    from praisonai_bot.bots._dlq import OutboundDLQ

    dlq_path = tmp_path / "outbound_dlq.sqlite"
    adapter = _FakeAdapter(config=_resilience_config(dlq_path))

    async def always_fails():
        # ValueError is not in the recoverable patterns -> permanent.
        raise ValueError("invalid channel")

    with pytest.raises(ValueError):
        await adapter.deliver_outbound(
            always_fails, channel_id="c1", reply_text="hello world", thread_id="t1"
        )

    dlq = OutboundDLQ(path=dlq_path)
    entries = dlq.list()
    assert len(entries) == 1
    assert entries[0].platform == "slack"
    assert entries[0].channel_id == "c1"
    assert entries[0].reply_text == "hello world"
    assert entries[0].thread_id == "t1"


@pytest.mark.asyncio
async def test_exhausted_retries_parked_in_dlq(tmp_path):
    """Transient errors that never recover are parked after max attempts."""
    from praisonai_bot.bots._dlq import OutboundDLQ

    dlq_path = tmp_path / "outbound_dlq.sqlite"
    adapter = _FakeAdapter(config=_resilience_config(dlq_path))

    async def always_transient():
        raise ConnectionError("connection reset by peer")

    with pytest.raises(ConnectionError):
        await adapter.deliver_outbound(
            always_transient, channel_id="c2", reply_text="retry me"
        )

    dlq = OutboundDLQ(path=dlq_path)
    entries = dlq.list()
    assert len(entries) == 1
    assert entries[0].channel_id == "c2"
    assert entries[0].reply_text == "retry me"


@pytest.mark.asyncio
async def test_no_config_still_retries(monkeypatch, tmp_path):
    """Without resilience config, sends still retry with the default DLQ on."""
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    adapter = _FakeAdapter()

    async def fails_once():
        if not getattr(fails_once, "called", False):
            fails_once.called = True
            raise TimeoutError("timed out")
        return "ok"

    result = await adapter.deliver_outbound(
        fails_once, channel_id="c1", reply_text="hi"
    )
    assert result == "ok"


@pytest.mark.asyncio
async def test_default_dlq_on_without_config(monkeypatch, tmp_path):
    """Safe by default (#3446): a permanent failure parks even with no config.

    Mirrors the durable inbound journal — the outbound reply is a durable
    delivery obligation by default, so a permanently-failed send is parked at
    the canonical per-platform store path rather than silently dropped.
    """
    from praisonai_bot.bots._dlq import OutboundDLQ

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    adapter = _FakeAdapter()

    async def always_fails():
        raise ValueError("invalid channel")

    with pytest.raises(ValueError):
        await adapter.deliver_outbound(
            always_fails, channel_id="c1", reply_text="paid-for reply"
        )

    assert adapter._outbound_dlq is not None
    dlq_path = tmp_path / "state" / "slack" / "outbound_dlq.sqlite"
    assert dlq_path.exists()
    entries = OutboundDLQ(path=dlq_path).list()
    assert len(entries) == 1
    assert entries[0].reply_text == "paid-for reply"


@pytest.mark.asyncio
async def test_enabled_false_disables_default_dlq(monkeypatch, tmp_path):
    """Escape hatch: ``enabled=false`` turns the durable park off entirely."""
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    disabled = SimpleNamespace(outbound_resilience=SimpleNamespace(enabled=False))
    adapter = _FakeAdapter(config=disabled)

    async def fails_once():
        if not getattr(fails_once, "called", False):
            fails_once.called = True
            raise ValueError("invalid channel")
        return "ok"

    with pytest.raises(ValueError):
        await adapter.deliver_outbound(
            fails_once, channel_id="c1", reply_text="hi"
        )
    assert adapter._outbound_dlq is None


@pytest.mark.asyncio
async def test_transient_dlq_init_failure_recovers(monkeypatch, tmp_path):
    """A transient DLQ-init failure must not permanently disable parking (#3446).

    Regression: the first send fails to build the default DLQ (storage briefly
    unavailable) and degrades to retry-only, but the resilience state must NOT
    latch as ``ready``. Once storage recovers, a later send re-attempts init,
    parks the permanent failure, and the reply is durable again.
    """
    import praisonai_bot.bots._dlq as dlq_mod
    from praisonai_bot.bots._dlq import OutboundDLQ

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    adapter = _FakeAdapter()

    calls = {"n": 0}
    real_cls = dlq_mod.OutboundDLQ

    def flaky_dlq(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError("storage temporarily unavailable")
        return real_cls(*args, **kwargs)

    monkeypatch.setattr(dlq_mod, "OutboundDLQ", flaky_dlq)

    async def always_fails():
        raise ValueError("invalid channel")

    # First send: DLQ init fails -> retry-only, reply lost this turn, but state
    # must stay un-latched so it can recover.
    with pytest.raises(ValueError):
        await adapter.deliver_outbound(always_fails, channel_id="c1", reply_text="first")
    assert adapter._outbound_dlq is None
    assert getattr(adapter, "_outbound_resilience_ready", False) is False

    # Second send: storage recovered -> DLQ init succeeds and reply is parked.
    with pytest.raises(ValueError):
        await adapter.deliver_outbound(always_fails, channel_id="c1", reply_text="second")
    assert adapter._outbound_dlq is not None

    dlq_path = tmp_path / "state" / "slack" / "outbound_dlq.sqlite"
    entries = OutboundDLQ(path=dlq_path).list()
    assert [e.reply_text for e in entries] == ["second"]


@pytest.mark.asyncio
async def test_whatsapp_send_propagates_durable_failure():
    """WhatsApp must not swallow an exhausted/permanent durable failure.

    Regression for the partial-delivery bug: when ``deliver_outbound`` re-raises
    after parking/exhausting retries, ``send_message`` must propagate it rather
    than returning a success-looking ``BotMessage`` (parity with the other
    adapters). We bind the unbound ``send_message`` to a minimal stub so no
    network/aiohttp setup is required.
    """
    pytest.importorskip("aiohttp")
    from praisonai_bot.bots.whatsapp import WhatsAppBot

    class _RateLimiter:
        async def acquire(self, _to):
            return None

    class _Stub:
        config = SimpleNamespace(max_message_length=4096)
        _phone_number_id = "pid"
        _token = "tok"
        _http_session = None
        _graph_api_base = "https://graph.example"
        _bot_user = None
        _rate_limiter = _RateLimiter()

        async def deliver_outbound(self, *args, **kwargs):
            raise ConnectionError("connection reset by peer")

    stub = _Stub()
    with pytest.raises(ConnectionError):
        await WhatsAppBot.send_message(stub, to="c1", content="hello")


@pytest.mark.asyncio
async def test_reply_waiting_for_a_retry_is_parked_when_the_bot_stops(tmp_path):
    """A flood wait can last minutes: a restart meanwhile must not lose the reply."""
    import asyncio

    class _Flood(ConnectionError):
        retry_after = 600

    failed = asyncio.Event()

    async def send():
        failed.set()
        raise _Flood("429 too many requests")

    adapter = _FakeAdapter(_resilience_config(tmp_path / "dlq.sqlite"))
    sending = asyncio.create_task(
        adapter.deliver_outbound(send, channel_id="c1", reply_text="the answer", thread_id="t1")
    )
    await failed.wait()
    await asyncio.sleep(0.05)
    sending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await sending

    (parked,) = adapter._outbound_dlq.list()
    assert (parked.channel_id, parked.reply_text, parked.thread_id) == ("c1", "the answer", "t1")


@pytest.mark.asyncio
@pytest.mark.parametrize("later, resent", [
    (700, []),  # the sender still waits, and sends it itself
    (4300, ["the answer"]),  # long after the wait: its pid may be another program's
])
async def test_another_process_leaves_a_reply_that_waits_for_a_long_retry_after(
    monkeypatch, tmp_path, later, resent,
):
    import asyncio
    import os
    import time
    from types import SimpleNamespace

    from praisonai_bot.bots import _dlq

    class _Flood(ConnectionError):
        retry_after = 3600

    waiting = asyncio.Event()
    real_sleep = asyncio.sleep

    async def sleep(delay):
        if delay == 3600:
            waiting.set()
        await real_sleep(delay)

    async def send():
        raise _Flood("429 too many requests")

    monkeypatch.setattr(asyncio, "sleep", sleep)
    adapter = _FakeAdapter(_resilience_config(tmp_path / "dlq.sqlite"))
    sending = asyncio.create_task(adapter.deliver_outbound(send, channel_id="c1", reply_text="the answer"))
    await asyncio.wait_for(waiting.wait(), 10)

    replayed = []

    async def resend(entry):
        replayed.append(entry.reply_text)
        return True

    # As another gateway at its start: another pid, and nothing in ``_sending``.
    other_pid, now = os.getpid() + 1, time.time() + later
    with monkeypatch.context() as other:
        other.setattr(_dlq, "_sending", set())
        other.setattr(_dlq.os, "getpid", lambda: other_pid)
        other.setattr(_dlq, "time", SimpleNamespace(time=lambda: now))
        await _dlq.OutboundDLQ(path=tmp_path / "dlq.sqlite").replay(resend)
    assert replayed == resent

    sending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await sending


@pytest.mark.asyncio
async def test_reply_is_stored_while_it_is_sent(tmp_path):
    """A process killed during the send or a retry wait must find the reply again."""
    adapter = _FakeAdapter(_resilience_config(tmp_path / "dlq.sqlite"))
    stored = []

    async def send():
        stored.append([e.reply_text for e in adapter._outbound_dlq.list()])
        if len(stored) == 1:
            raise ConnectionError("connection reset by peer")
        return "ok"

    assert await adapter.deliver_outbound(send, channel_id="c1", reply_text="the answer") == "ok"
    assert stored == [["the answer"], ["the answer"]]
    assert adapter._outbound_dlq.size() == 0


@pytest.mark.asyncio
async def test_reply_is_kept_when_its_send_is_cancelled(tmp_path):
    import asyncio

    adapter = _FakeAdapter(_resilience_config(tmp_path / "dlq.sqlite"))
    started = asyncio.Event()

    async def send():
        started.set()
        await asyncio.Event().wait()

    sending = asyncio.create_task(adapter.deliver_outbound(send, channel_id="c1", reply_text="the answer"))
    await started.wait()
    sending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await sending

    (parked,) = adapter._outbound_dlq.list()
    assert parked.reply_text == "the answer"
    assert "CancelledError" in parked.error
    replayed = []

    async def resend(entry):
        replayed.append(entry.reply_text)

    assert await adapter._outbound_dlq.redeliver(resend) == 1  # no longer counts as being sent
    assert replayed == ["the answer"]


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["_enqueue_outbound_sync", "_finish_sync"])
async def test_store_error_never_stops_the_send(monkeypatch, tmp_path, method):
    import sqlite3

    from praisonai_bot.bots._dlq import OutboundDLQ

    def broken(self, *args, **kwargs):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(OutboundDLQ, method, broken)
    adapter = _FakeAdapter(_resilience_config(tmp_path / "dlq.sqlite"))
    sends = []

    async def send():
        sends.append(1)
        return "ok"

    assert await adapter.deliver_outbound(send, channel_id="c1", reply_text="hi") == "ok"
    assert sends == [1]


@pytest.mark.asyncio
@pytest.mark.parametrize("switch", ["_sending_preview", "_outbox_managed_send"])
async def test_previews_and_outbox_sends_are_not_stored(tmp_path, switch):
    from praisonai_bot.bots import _resilience

    adapter = _FakeAdapter(_resilience_config(tmp_path / "dlq.sqlite"))
    stored = []

    async def send():
        stored.append(adapter._outbound_dlq.size())

    token = getattr(_resilience, switch).set(True)
    try:
        await adapter.deliver_outbound(send, channel_id="c1", reply_text="hi")
    finally:
        getattr(_resilience, switch).reset(token)
    assert stored == [0]


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [True, False])
async def test_telegram_has_a_default_store(monkeypatch, tmp_path, enabled):
    from praisonaiagents.bots import BotConfig
    from praisonai_bot.bots.telegram import TelegramBot
    from praisonai_bot.gateway import pairing

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(pairing, "_DEFAULT_STORE_DIR", str(tmp_path / "pairing"))
    config = BotConfig(token="123:synthetic")
    if not enabled:
        config.outbound_resilience = SimpleNamespace(enabled=False)
    bot = TelegramBot(token="123:synthetic", config=config)
    account = hashlib.sha256(b"123").hexdigest()  # each bot has its own store
    path = tmp_path / "state" / "telegram" / account / "outbound_dlq.sqlite"
    assert not path.exists()  # opened on first use
    stored = []

    async def send_message(**kwargs):
        dlq = bot._outbound_dlq
        stored.append(None if dlq is None else [(e.channel_id, e.reply_text) for e in dlq.list()])
        return SimpleNamespace(message_id=1)

    bot._application = SimpleNamespace(bot=SimpleNamespace(send_message=send_message))
    await bot.send_message("42", "one")
    await bot._send_long_message(42, "two")

    assert stored == ([[("42", "one")], [("42", "two")]] if enabled else [None, None])
    assert path.exists() is enabled
    assert bot._outbound_backoff.max_attempts == 3
    if enabled:
        assert bot._outbound_dlq.size() == 0


def test_two_telegram_bots_do_not_share_a_store(monkeypatch, tmp_path):
    """Or the sweep of one bot would send the replies of the other."""
    from praisonai_bot.bots.telegram import TelegramBot

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    first, second, new_token = (TelegramBot(token=t) for t in ("1:a", "2:b", "1:c"))
    for bot in (first, second, new_token):
        bot._ensure_outbound_resilience()
    assert first._outbound_dlq.path != second._outbound_dlq.path
    assert first._outbound_dlq.path == new_token._outbound_dlq.path


@pytest.mark.asyncio
async def test_replies_started_together_are_sent_in_order(tmp_path):
    import asyncio

    adapter = _FakeAdapter(_resilience_config(tmp_path / "dlq.sqlite"))
    sent = []

    def sending(n):
        async def send():
            sent.append(n)

        return adapter.deliver_outbound(send, channel_id="c1", reply_text=str(n))

    await asyncio.gather(*(sending(n) for n in range(100)))
    assert sent == list(range(100))


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [RuntimeError("401"), {"commentCreate": {"success": False}}])
async def test_linear_keeps_a_reply_that_linear_did_not_take(monkeypatch, tmp_path, answer):
    from praisonaiagents.bots import BotConfig
    from praisonai_bot.bots.linear import LinearBot
    from praisonai_bot.gateway.server import WebSocketGateway

    config = BotConfig(token="lin_x", mode="webhook")
    config.outbound_resilience = SimpleNamespace(max_attempts=1, dlq_path=str(tmp_path / "dlq.sqlite"))
    bot = LinearBot(token="lin_x", config=config)

    async def query(*args, **kwargs):
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(bot, "_gql_query", query)
    assert "error" in (await bot.send_message("I1", "the answer")).metadata
    await WebSocketGateway._replay_outbound_dlq(bot)
    (row,) = bot._outbound_dlq.list()
    assert (row.reply_text, row.attempts) == ("the answer", 1)


def test_all_shipped_adapters_use_the_mixin():
    """Regression guard: every channel adapter mixes in durable delivery."""
    from praisonai_bot.bots.telegram import TelegramBot
    from praisonai_bot.bots.slack import SlackBot
    from praisonai_bot.bots.discord import DiscordBot
    from praisonai_bot.bots.whatsapp import WhatsAppBot
    from praisonai_bot.bots.signal import SignalBot
    from praisonai_bot.bots.email import EmailBot
    from praisonai_bot.bots.linear import LinearBot
    from praisonai_bot.bots.agentmail import AgentMailBot

    for bot_cls in (
        TelegramBot,
        SlackBot,
        DiscordBot,
        WhatsAppBot,
        SignalBot,
        EmailBot,
        LinearBot,
        AgentMailBot,
    ):
        assert issubclass(bot_cls, OutboundResilienceMixin), bot_cls.__name__
        assert getattr(bot_cls, "_outbound_platform", "")


@pytest.mark.asyncio
async def test_telegram_sends_through_deliver_outbound_and_tracks_sending(monkeypatch, tmp_path):
    """Telegram send_message and _send_long_message route through deliver_outbound.

    Using the shared OutboundResilienceMixin.deliver_outbound helper ensures
    in-flight sends (including retries) enter ``self._session.sending()`` so a
    graceful drain waits for them, matching every other channel adapter.
    """
    from praisonaiagents.bots import BotConfig
    from praisonai_bot.bots.telegram import TelegramBot
    from praisonai_bot.gateway import pairing

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(pairing, "_DEFAULT_STORE_DIR", str(tmp_path / "pairing"))

    config = BotConfig(token="123:synthetic", max_message_length=16)
    bot = TelegramBot(token="123:synthetic", config=config)

    deliver_calls = []
    orig_deliver_outbound = bot.deliver_outbound

    async def spy_deliver_outbound(send_func, **kwargs):
        deliver_calls.append(kwargs)
        return await orig_deliver_outbound(send_func, **kwargs)

    monkeypatch.setattr(bot, "deliver_outbound", spy_deliver_outbound)

    observed_sends = []
    observed_running = []
    sent_kwargs = []

    async def send_message(**kwargs):
        observed_sends.append(bot._session._sends)
        observed_running.append(bot._session.running_turns())
        sent_kwargs.append(kwargs)
        return SimpleNamespace(message_id=len(sent_kwargs))

    bot._application = SimpleNamespace(bot=SimpleNamespace(send_message=send_message))

    await bot.send_message("42", "hi", reply_to="7", thread_id="99")
    await bot._send_long_message(42, "short", reply_to=7, message_thread_id=99)
    await bot._send_long_message(42, "😀" * 12, reply_to=7, message_thread_id=99)

    assert len(deliver_calls) == len(sent_kwargs) >= 4
    assert all(s == 1 for s in observed_sends)
    assert all(r >= 1 for r in observed_running)
    assert bot._session._sends == 0
    # Chunked path preserves thread_id on every chunk and reply_to only on first.
    chunk_calls = sent_kwargs[2:]
    assert len(chunk_calls) >= 2
    assert chunk_calls[0].get("reply_to_message_id") == 7
    assert all("reply_to_message_id" not in c for c in chunk_calls[1:])
    assert all(c.get("message_thread_id") == 99 for c in chunk_calls)


@pytest.mark.asyncio
async def test_telegram_transient_failure_retries_via_deliver_outbound_and_replays_after_restart(
    monkeypatch, tmp_path
):
    """Failed Telegram replies retry via deliver_outbound, persist on disk, and replay on restart."""
    from praisonaiagents.bots import BotConfig
    from praisonai_bot.bots.telegram import TelegramBot
    from praisonai_bot.gateway import pairing
    from praisonai_bot.gateway.server import WebSocketGateway

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(pairing, "_DEFAULT_STORE_DIR", str(tmp_path / "pairing"))

    config = BotConfig(token="456:synthetic")
    config.outbound_resilience = SimpleNamespace(
        enabled=True, initial_ms=1, max_ms=2, factor=1.0, max_attempts=2, jitter=0.0,
    )
    bot = TelegramBot(token="456:synthetic", config=config)

    attempts = []

    async def always_transient(**kwargs):
        attempts.append((bot._session._sends, kwargs))
        raise ConnectionError("connection reset by peer")

    bot._application = SimpleNamespace(bot=SimpleNamespace(send_message=always_transient))

    with pytest.raises(ConnectionError):
        await bot._send_long_message(42, "unsent reply", reply_to=7, message_thread_id=88)

    assert len(attempts) == 2
    assert [sends for sends, _ in attempts] == [1, 1]
    assert bot._session._sends == 0
    assert bot._outbound_dlq is not None
    assert bot._outbound_dlq.size() == 1

    # Simulate gateway restart with a fresh TelegramBot instance for the same account.
    restarted = TelegramBot(token="456:synthetic", config=BotConfig(token="456:synthetic"))
    replayed = []

    async def replay_send(**kwargs):
        replayed.append(kwargs)
        return SimpleNamespace(message_id=99)

    restarted._application = SimpleNamespace(bot=SimpleNamespace(send_message=replay_send))
    await WebSocketGateway._replay_outbound_dlq(restarted)

    assert len(replayed) == 1
    assert replayed[0]["chat_id"] == 42
    assert replayed[0]["reply_to_message_id"] == 7
    assert replayed[0]["message_thread_id"] == 88
    assert "unsent reply" in replayed[0]["text"]
    assert restarted._outbound_dlq.size() == 0


@pytest.mark.asyncio
async def test_discord_splits_a_long_message_of_send_message(monkeypatch, tmp_path):
    """Discord refuses more than 2,000 characters, also for a reply no user message started."""
    from types import SimpleNamespace

    from praisonai_bot.bots.discord import DiscordBot
    from praisonai_bot.gateway import pairing

    monkeypatch.setattr(pairing, "_DEFAULT_STORE_DIR", str(tmp_path / "pairing"))

    sent = []

    async def send(text, **kwargs):
        sent.append((text, kwargs))
        return SimpleNamespace(id=len(sent))

    async def resolve(_channel_id):
        return SimpleNamespace(send=send)

    bot = DiscordBot(token="x")
    bot._client, bot._resolve_channel = object(), resolve
    text = "word " * 900

    message = await bot.send_message("1", text, reference="user message")

    assert len(sent) == 3 and max(len(part) for part, _ in sent) <= 2000
    assert "".join(part for part, _ in sent).split() == text.split()
    assert [kwargs for _, kwargs in sent] == [{"reference": "user message"}, {}, {}]
    assert message.content == text
