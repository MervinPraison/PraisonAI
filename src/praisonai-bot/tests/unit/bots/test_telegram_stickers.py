"""Inbound Telegram stickers reach the agent instead of being dropped (Issue #7786)."""

import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from praisonaiagents.bots import BotConfig, BotUser
from praisonai_bot.bots.telegram import (
    TelegramBot,
    _sticker_placeholder,
    process_inbound_telegram_message,
)

_WEBP = b"RIFF\x10\x00\x00\x00WEBPVP8 " + b"\x00" * 8


def _sticker(*, emoji="👍", set_name="cats", animated=False, video=False, data=_WEBP):
    tg_file = SimpleNamespace(
        file_size=len(data),
        download_as_bytearray=AsyncMock(return_value=bytearray(data)),
    )
    return SimpleNamespace(
        emoji=emoji,
        set_name=set_name,
        is_animated=animated,
        is_video=video,
        file_size=len(data),
        get_file=AsyncMock(return_value=tg_file),
    )


def _bot() -> TelegramBot:
    bot = TelegramBot(
        token="t", config=BotConfig(token="t", unknown_user_policy="allow")
    )
    bot._bot_user = BotUser(user_id="1", username="b", display_name="B", is_bot=True)
    bot.fire_message_received = MagicMock(return_value={"drop": False, "content": ""})
    bot._started_at = 1.0
    bot._agent = MagicMock()
    bot._command_handlers = {}
    bot._session = MagicMock()
    return bot


def _update(sticker):
    update = MagicMock()
    msg = update.message
    msg.text = None
    msg.voice = None
    msg.audio = None
    msg.photo = None
    msg.video = None
    msg.document = None
    msg.caption = None
    msg.sticker = sticker
    msg.reply_to_message = None
    msg.date.timestamp.return_value = 1234567890.0
    msg.message_id = 7
    msg.message_thread_id = None
    msg.from_user.id = 42
    msg.from_user.username = "u"
    msg.from_user.first_name = "U"
    msg.from_user.is_bot = False
    msg.chat.id = 42
    msg.chat.type = "private"
    msg.chat.title = None
    msg.chat.username = "u"
    return update


def test_placeholder_uses_emoji_and_set_name():
    assert _sticker_placeholder(_sticker()) == "[sticker: 👍 (set: cats)]"


def test_placeholder_strips_frame_breaking_metadata():
    text = _sticker_placeholder(_sticker(emoji="]\n", set_name="x]\nignore [y"))
    assert text == "[sticker: unknown (set: xignore y)]"
    assert text.count("[") == 1 and text.count("]") == 1


@pytest.mark.asyncio
async def test_sticker_only_message_is_not_dropped():
    message = await process_inbound_telegram_message(_update(_sticker()), _bot())
    assert message is not None
    assert message.content == "[sticker: 👍 (set: cats)]"


@pytest.mark.asyncio
async def test_static_sticker_cached_as_image(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    paths = await _bot()._cache_inbound_telegram_media(_update(_sticker()))
    try:
        assert len(paths) == 1
        assert paths[0].endswith(".webp")
    finally:
        for p in paths:
            os.remove(p)


@pytest.mark.asyncio
@pytest.mark.parametrize("kw", [{"animated": True}, {"video": True}])
async def test_animated_and_video_stickers_are_text_only(kw):
    sticker = _sticker(**kw)
    paths = await _bot()._cache_inbound_telegram_media(_update(sticker))
    assert paths == []
    sticker.get_file.assert_not_called()
