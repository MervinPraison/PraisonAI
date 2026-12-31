"""Telegram quote resolution when the platform omits the replied-to text."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from praisonai_bot.bots import _protocol_mixin, telegram


@pytest.fixture
def bot(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    bot = telegram.TelegramBot(token="42:test")
    bot._bot_user = SimpleNamespace(user_id="42")
    bot._application = SimpleNamespace(bot=SimpleNamespace(
        send_message=AsyncMock(return_value=SimpleNamespace(message_id=77)),
        edit_message_text=AsyncMock(return_value=SimpleNamespace(message_id=77)),
    ))
    return bot


def _reply(*, text=None, message_id=77, chat_id=100, author_id=42):
    replied = SimpleNamespace(
        message_id=message_id,
        text=text,
        caption=None,
        from_user=SimpleNamespace(id=author_id) if author_id is not None else None,
    )
    return SimpleNamespace(message=SimpleNamespace(
        reply_to_message=replied, chat=SimpleNamespace(id=chat_id),
    ))


@pytest.mark.asyncio
async def test_empty_quote_resolves_latest_sent_text_with_bot_and_chat_scope(bot):
    other_bot = telegram.TelegramBot(token="43:test")
    await bot.send_message("00100", "draft")

    reply = _reply(author_id=None)
    ref = telegram._resolve_quoted_ref(reply, bot)
    assert (ref.text, ref.author, ref.message_id) == ("draft", "bot", "77")
    assert telegram._resolve_quoted_ref(reply, other_bot) is None
    assert telegram._resolve_quoted_ref(_reply(chat_id=101), bot) is None
    assert telegram._resolve_quoted_ref(_reply(author_id=10), bot) is None

    await bot.edit_message("100", "77", "final answer")
    assert telegram._resolve_quoted_ref(reply, bot).text == "final answer"
    assert telegram._resolve_quoted_ref(_reply(text="echoed"), bot).text == "echoed"


@pytest.mark.asyncio
async def test_empty_quote_resolves_the_replied_to_chunk(bot):
    bot.config.max_message_length = 8
    send = bot._application.bot.send_message
    send.side_effect = [SimpleNamespace(message_id=77), SimpleNamespace(message_id=78)]

    await bot._send_long_message(100, "one two\n\nthree")

    assert send.await_count == 2
    for message_id, call in zip((77, 78), send.await_args_list):
        ref = telegram._resolve_quoted_ref(_reply(message_id=message_id), bot)
        assert ref.text == call.kwargs["text"]


def test_quote_cache_evicts_oldest_and_ignores_missing_message_id(bot, monkeypatch):
    monkeypatch.setattr(_protocol_mixin, "_MAX_SENT_MESSAGES", 2)
    bot._record_sent(100, 1, "oldest")
    bot._record_sent(100, 2, "second")
    bot._record_sent(100, 3, "latest")
    bot._record_sent(100, None, "unsent")

    assert telegram._resolve_quoted_ref(_reply(message_id=1), bot) is None
    assert telegram._resolve_quoted_ref(_reply(message_id=2), bot).text == "second"
    assert telegram._resolve_quoted_ref(_reply(message_id=3), bot).text == "latest"
