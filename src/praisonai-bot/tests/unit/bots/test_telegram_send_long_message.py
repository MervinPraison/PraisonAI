"""Regression tests for TelegramBot._send_long_message (Issue #7002)."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

from praisonai_bot.bots.telegram import TelegramBot
from praisonai_bot.bots._chunk import _calculate_length
from praisonaiagents.bots import BotConfig


def _make_bot(max_message_length: int = 4096):
    bot = TelegramBot.__new__(TelegramBot)
    bot.config = BotConfig(token="123:synthetic", max_message_length=max_message_length)
    send_message = AsyncMock(return_value=SimpleNamespace(message_id=1))
    bot._application = SimpleNamespace(bot=SimpleNamespace(send_message=send_message))
    bot._outbound_backoff = None
    bot._outbound_dlq = None
    return bot, send_message


def test_send_long_message_short_text_reads_platform_capabilities_property():
    bot, send_message = _make_bot(max_message_length=4096)

    asyncio.run(bot._send_long_message(chat_id=42, text="hello world", reply_to=7))

    assert send_message.await_count == 1
    assert send_message.await_args.kwargs == {
        "chat_id": 42,
        "text": "hello world",
        "reply_to_message_id": 7,
    }


def test_send_long_message_chunks_emoji_text_using_utf16_length_unit():
    # Each 😀 is 1 Python codepoint but 2 UTF-16 code units:
    # 12 emojis = 24 UTF-16 units (> max_message_length=16), so UTF-16 length_unit must split.
    bot, send_message = _make_bot(max_message_length=16)
    emoji_text = "😀" * 12

    asyncio.run(bot._send_long_message(chat_id=99, text=emoji_text, reply_to=5))

    assert send_message.await_count >= 2
    sent_chunks = [call.kwargs["text"] for call in send_message.await_args_list]
    assert "".join(sent_chunks) == emoji_text
    assert all(_calculate_length(chunk, "utf16") <= 16 for chunk in sent_chunks)
    assert send_message.await_args_list[0].kwargs.get("reply_to_message_id") == 5
    for call in send_message.await_args_list[1:]:
        assert "reply_to_message_id" not in call.kwargs
