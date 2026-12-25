"""/new in a shared (``per_chat``) group clears that group's conversation."""
import asyncio

import pytest

from praisonaiagents.bots import BotChannel, BotMessage, BotUser
from praisonai_bot.bots.signal import SignalBot
from praisonai_bot.bots.whatsapp import WhatsAppBot


@pytest.mark.parametrize("make,chat", [
    (lambda: SignalBot(token="+15550001"), "group-abc"),
    (lambda: WhatsAppBot(token="x", phone_number_id="1"), "123-456@g.us"),
])
def test_new_clears_the_group_session(make, chat, monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    bot = make()
    session = getattr(bot, "_session_mgr", None) or bot._session
    session._session_scope = "per_chat"
    key = session._storage_key("ann", account="default", chat_id=chat)
    session._histories[key] = [{"role": "user", "content": "old topic"}]
    message = BotMessage(
        content="/new", sender=BotUser(user_id="bob"),
        channel=BotChannel(channel_id=chat, channel_type="group"),
    )
    asyncio.run(bot._command_handlers["new"](message))
    assert not session._histories.get(key)
