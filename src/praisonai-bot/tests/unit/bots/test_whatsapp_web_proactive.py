"""WhatsApp Web sends proactive messages over its own session, not the Cloud API."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest

from praisonai_bot.bots._dlq import OutboundDLQ
from praisonai_bot.bots._whatsapp_web_adapter import WhatsAppWebAdapter
from praisonai_bot.bots.delivery import DeliveryRouter
from praisonai_bot.bots.whatsapp import WhatsAppBot


@pytest.fixture(autouse=True)
def _state_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))  # the default outbound DLQ


def _web_bot(**send):
    bot = WhatsAppBot(mode="web")
    bot._rate_limiter = SimpleNamespace(acquire=AsyncMock())
    bot._http_session = Mock()  # the Cloud API
    bot._web_adapter = SimpleNamespace(is_connected=True, send_message=AsyncMock(**send))
    return bot


def test_send_message_uses_the_web_session():
    bot = _web_bot(return_value="id-1")
    message = asyncio.run(bot.send_message("15550100", "report"))
    bot._web_adapter.send_message.assert_awaited_once_with("15550100", "report")
    bot._http_session.post.assert_not_called()
    assert (message.message_id, message.content) == ("id-1", "report")


def test_router_delivers_and_splits_long_text():
    bot = _web_bot(return_value="id-1")
    bot.config.max_message_length = 4
    router = DeliveryRouter(SimpleNamespace(get_bot=lambda name: bot, list_bots=lambda: ["whatsapp"]))
    assert asyncio.run(router.deliver("whatsapp:15550100", "abcdefg")) is True
    assert [call.args[1] for call in bot._web_adapter.send_message.await_args_list] == ["abcd", "efg"]


@pytest.mark.parametrize("started", [True, False])
def test_unsent_message_is_reported(started):
    bot = _web_bot(return_value=None)
    if not started:
        bot._web_adapter = None
    with pytest.raises(RuntimeError, match="did not send"):
        asyncio.run(bot.send_message("15550100", "report"))
    bot._http_session.post.assert_not_called()


def test_failed_chunk_is_parked_without_the_sent_one(tmp_path):
    bot = _web_bot(side_effect=["id-1", None])
    bot.config.max_message_length = 4
    bot._ensure_outbound_resilience()
    bot._outbound_dlq = OutboundDLQ(path=tmp_path / "dlq.sqlite")
    with pytest.raises(RuntimeError, match="did not send"):
        asyncio.run(bot.send_message("15550100", "abcdefg"))
    assert [(e.channel_id, e.reply_text) for e in bot._outbound_dlq.list()] == [("15550100", "efg")]


class _Jid:
    """Prints like neonize's JID protobuf."""

    def __init__(self, user, server):
        self.User, self.Server = user, server

    def __str__(self):
        return (f'User: "{self.User}"\nRawAgent: 0\nDevice: 0\nIntegrator: 0\n'
                f'Server: "{self.Server}"\nIsEmpty: false\n')


@pytest.mark.parametrize("user, server", [
    ("120363012345678901", "g.us"), ("987654321", "lid"), ("15550100", "s.whatsapp.net")])
def test_chat_id_of_an_incoming_message_is_an_address(user, server):
    bot, chat = WhatsAppBot(mode="web", respond_to_all=True), _Jid(user, server)
    bot._agent, bot._session_mgr = object(), SimpleNamespace(chat=AsyncMock(return_value=""))

    async def connect():
        source = SimpleNamespace(Sender=chat, SenderAlt="", Chat=chat, IsFromMe=True, IsGroup=server == "g.us")
        await adapter.call_args.kwargs["on_message"](SimpleNamespace(
            Info=SimpleNamespace(MessageSource=source, ID="m", Timestamp=None),
            Message=SimpleNamespace(conversation="hi")))
        bot._is_running = False

    with patch("praisonai_bot.bots._whatsapp_web_adapter.WhatsAppWebAdapter") as adapter:
        adapter.return_value = SimpleNamespace(
            has_saved_session=lambda: True, connect=connect, disconnect=AsyncMock(),
            connected_at=0, is_connected=True)
        asyncio.run(bot._start_web_mode())
    assert bot._session_mgr.chat.await_args.kwargs["chat_id"] == f"{user}@{server}"
    # A field dump stored by an older version is not read as a phone number.
    assert WhatsAppWebAdapter._normalize_jid(str(chat)) == f"{user}@{server}"
