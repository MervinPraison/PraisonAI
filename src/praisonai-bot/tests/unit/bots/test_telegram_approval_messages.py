import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock
import pytest
from praisonaiagents.bots import BotConfig
from praisonai_bot.bots.telegram import TelegramBot


def test_pairing_request_reaches_the_owner(monkeypatch, tmp_path):
    pytest.importorskip("telegram")
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    bot = TelegramBot(token="1:x", config=BotConfig(token="1:x"))
    send = AsyncMock(return_value=SimpleNamespace(message_id=5))
    bot._application = SimpleNamespace(bot=SimpleNamespace(send_message=send))
    assert asyncio.run(bot.send_approval_dm("1", "john_doe", "ABCD1234", "telegram", "42")) == "5"
    message = send.await_args.kwargs
    assert message["text"].startswith("john_doe wants to chat") and not message.get("parse_mode")
    row = message["reply_markup"].to_dict()["inline_keyboard"][0]
    assert [b["callback_data"].split(":")[1] for b in row] == ["approve", "deny"]


@pytest.mark.parametrize("data", ["cmd:/approve abc allow", "pair:approve:telegram:42:CODE:sig"])
def test_a_tap_updates_a_message_with_markdown_characters(data, monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    bot = TelegramBot(token="1:x", config=BotConfig(token="1:x", allowed_users=["1"]))
    bot._approval_backend = SimpleNamespace(handle_callback=AsyncMock(return_value=True))
    pair = AsyncMock(return_value=SimpleNamespace(action="approved", message="✅ Approved"))
    bot._pairing_callback_handler = SimpleNamespace(handle_approval_callback=pair)
    edit = AsyncMock()
    query = SimpleNamespace(
        data=data, answer=AsyncMock(), from_user=SimpleNamespace(id=1, username="o"),
        message=SimpleNamespace(chat_id=1, message_id=5, text="path: my_file.txt"),
        edit_message_text=edit)
    asyncio.run(bot._handle_callback_query(SimpleNamespace(callback_query=query), None))
    edit.assert_awaited_once()
    assert edit.await_args.kwargs.keys() == {"text"}  # plain text, no parse_mode
    assert edit.await_args.kwargs["text"].startswith("path: my_file.txt\n\n✅ Approved")
