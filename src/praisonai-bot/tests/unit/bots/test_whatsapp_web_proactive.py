"""WhatsApp Web sends proactive messages over its own session, not the Cloud API."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from praisonai_bot.bots.delivery import DeliveryRouter
from praisonai_bot.bots.whatsapp import WhatsAppBot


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
