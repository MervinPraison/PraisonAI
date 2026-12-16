"""Resolve scheduled Telegram quotes from confirmed message IDs."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from praisonaiagents.bots import BotMessage
from praisonai_bot.bots import OutboundQueue
from praisonai_bot.bots._callback_store import SqliteCallbackPayloadStore
from praisonai_bot.bots._resilience import BackoffPolicy
from praisonai_bot.bots.telegram import TelegramBot, _resolve_delivery_quote
from praisonai_bot.gateway.server import WebSocketGateway

REPORT = "The weekly summary is ready."
ORDINARY = ""


def _update(*, message_id, text=REPORT, from_id="42", chat_id=555, quote_text=None):
    replied = SimpleNamespace(
        message_id=message_id, text=text, caption=None,
        from_user=SimpleNamespace(id=from_id),
    )
    quote = SimpleNamespace(text=quote_text) if quote_text is not None else None
    return SimpleNamespace(message=SimpleNamespace(
        reply_to_message=replied, quote=quote, chat=SimpleNamespace(id=chat_id),
    ))


def _bot(tmp_path, send=None, max_length=4096):
    bot = TelegramBot.__new__(TelegramBot)
    bot._bot_user = SimpleNamespace(user_id="42")
    bot._sent_messages = {}
    bot._delivery_sources = SqliteCallbackPayloadStore(tmp_path / "receipt.sqlite")
    bot._application = SimpleNamespace(bot=SimpleNamespace(send_message=send))
    bot._outbound_backoff = BackoffPolicy(max_attempts=1)
    bot._outbound_dlq = None
    bot.config = SimpleNamespace(max_message_length=max_length)
    return bot


def _resolve_quoted_ref(update, bot):
    return asyncio.run(_resolve_delivery_quote(update, bot))


def test_quote_identity_survives_restart(tmp_path):
    bot = _bot(tmp_path)
    asyncio.run(bot._record_delivery_source("555", "9", "scheduled"))
    restored_bot = _bot(tmp_path)

    ref = _resolve_quoted_ref(_update(message_id="9", quote_text="weekly summary"), restored_bot)
    out = BotMessage(content="thanks", quoted=ref).prompt_text
    assert out.startswith("[Replying to an earlier scheduled report")
    assert "weekly summary" in out
    assert out.endswith("\nthanks")

    # Identical text under a different confirmed ID, chat or author is ordinary.
    assert _resolve_quoted_ref(_update(message_id="10"), restored_bot).source == ORDINARY
    assert _resolve_quoted_ref(_update(message_id="9", chat_id=777), restored_bot).source == ORDINARY
    assert _resolve_quoted_ref(_update(message_id="9", from_id="7"), restored_bot).source == ORDINARY


def _delivery(channel, chat_id="555"):
    return SimpleNamespace(channel=channel, channel_id=chat_id, thread_id="4",
                           session_id="cron_job1", continuable=False)


@pytest.mark.parametrize(("channel", "target", "chat_id"), [
    ("telegram", "555", 555),
    ("work_tg", "-000555", -555),
])
def test_gateway_tags_each_confirmed_chunk(tmp_path, monkeypatch, channel, target, chat_id):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    sends = []

    async def send(**kwargs):
        sends.append(kwargs)
        return SimpleNamespace(message_id=100 + len(sends))

    bot = _bot(tmp_path, send, max_length=24)
    gateway = WebSocketGateway()
    gateway._channel_bots[channel] = bot
    gateway._scheduled_outbox = OutboundQueue(tmp_path / "outbox.sqlite")

    async def deliver_twice():
        assert await gateway._deliver_scheduled_result(_delivery(channel, target), REPORT * 3)
        count = len(sends)
        assert await gateway._deliver_scheduled_result(_delivery(channel, target), REPORT * 3)
        assert len(sends) == count

    asyncio.run(deliver_twice())
    assert len(sends) >= 2
    assert all(kwargs["message_thread_id"] == 4 for kwargs in sends)
    for index, chunk in enumerate(sends, 101):
        update = _update(message_id=index, text=chunk["text"], chat_id=chat_id)
        assert _resolve_quoted_ref(update, bot).source == "scheduled"


def test_pending_delivery_keeps_provenance_on_next_gateway(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    path = tmp_path / "outbox.sqlite"
    backoff = BackoffPolicy(initial_ms=0, jitter=0.0)
    delivery = _delivery("telegram")

    async def fail(**kwargs):
        raise RuntimeError("temporary test failure")

    async def succeed(**kwargs):
        return SimpleNamespace(message_id=12)

    first = WebSocketGateway()
    bot = _bot(tmp_path, fail)
    bot._outbound_dlq = SimpleNamespace(enqueue_outbound=AsyncMock())
    first._channel_bots["telegram"] = bot
    first._scheduled_outbox = OutboundQueue(path, backoff=backoff)
    assert not asyncio.run(first._deliver_scheduled_result(delivery, REPORT))
    bot._outbound_dlq.enqueue_outbound.assert_not_awaited()
    assert _resolve_quoted_ref(_update(message_id="12"), bot).source == ORDINARY

    second = WebSocketGateway()
    restored_bot = _bot(tmp_path, succeed)
    second._channel_bots["telegram"] = restored_bot
    second._scheduled_outbox = OutboundQueue(path, backoff=backoff)
    assert asyncio.run(second._deliver_scheduled_result(delivery, REPORT))
    assert _resolve_quoted_ref(_update(message_id="12"), restored_bot).source == "scheduled"
