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
    for call in send_message.await_args_list:
        assert "message_thread_id" not in call.kwargs


def test_send_long_message_preserves_message_thread_id_across_all_chunks():
    bot, send_message = _make_bot(max_message_length=16)
    emoji_text = "😀" * 12

    asyncio.run(
        bot._send_long_message(
            chat_id=-100123,
            text=emoji_text,
            reply_to=5,
            message_thread_id=72,
        )
    )

    assert send_message.await_count >= 2
    assert send_message.await_args_list[0].kwargs.get("reply_to_message_id") == 5
    for call in send_message.await_args_list[1:]:
        assert "reply_to_message_id" not in call.kwargs
    for call in send_message.await_args_list:
        assert call.kwargs.get("message_thread_id") == 72


def test_send_long_message_preserves_message_thread_id_for_short_text():
    bot, send_message = _make_bot(max_message_length=4096)

    asyncio.run(
        bot._send_long_message(
            chat_id=-100123,
            text="hello topic",
            reply_to=7,
            message_thread_id=72,
        )
    )

    assert send_message.await_count == 1
    assert send_message.await_args.kwargs == {
        "chat_id": -100123,
        "text": "hello topic",
        "reply_to_message_id": 7,
        "message_thread_id": 72,
    }


def test_send_response_with_media_forwards_message_thread_id(tmp_path):
    bot, send_message = _make_bot(max_message_length=16)
    send_audio = AsyncMock(return_value=SimpleNamespace(message_id=2))
    bot._application.bot.send_audio = send_audio
    audio_file = tmp_path / "clip.mp3"
    audio_file.write_bytes(b"ID3fakeaudio")

    response = ("😀" * 12) + f"\nMEDIA:{audio_file}"
    asyncio.run(
        bot._send_response_with_media(
            chat_id=-100123,
            response=response,
            reply_to=9,
            message_thread_id=72,
        )
    )

    assert send_message.await_count >= 2
    assert all(
        call.kwargs.get("message_thread_id") == 72
        for call in send_message.await_args_list
    )
    assert send_audio.await_count == 1
    assert send_audio.await_args.kwargs.get("message_thread_id") == 72
