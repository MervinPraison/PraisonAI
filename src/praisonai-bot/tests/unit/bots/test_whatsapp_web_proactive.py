"""WhatsApp Web sends proactive messages over its own session, not the Cloud API."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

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


@pytest.mark.parametrize("server", ["g.us", "lid", "s.whatsapp.net"])
def test_stored_jid_field_dump_is_read_as_its_address(server):
    # Older versions stored str() of neonize's JID; its digits are no number.
    dump = f'User: "15550100"\nRawAgent: 0\nDevice: 0\nIntegrator: 0\nServer: "{server}"\nIsEmpty: false\n'
    assert WhatsAppWebAdapter._normalize_jid(dump) == f"15550100@{server}"


@pytest.mark.parametrize("account", [None, "work"])
def test_schedule_with_a_stored_jid_field_dump_is_delivered(tmp_path, account):
    from praisonai_bot.bots import OutboundQueue
    from praisonai_bot.gateway.server import WebSocketGateway
    from praisonaiagents.scheduler.models import DeliveryTarget

    bot, gateway = _web_bot(return_value="id-1"), WebSocketGateway()
    gateway._channel_bots[account or "whatsapp"] = bot
    gateway._scheduled_outbox = OutboundQueue(tmp_path / "outbox.sqlite")
    gateway._seed_continuable_session = Mock()
    dump = 'User: "15550100"\nRawAgent: 0\nDevice: 0\nIntegrator: 0\nServer: "s.whatsapp.net"\n'
    target = DeliveryTarget(channel="whatsapp", channel_id=dump, account=account)
    assert asyncio.run(gateway._deliver_scheduled_result(target, "report")) is True
    bot._web_adapter.send_message.assert_awaited_once_with("15550100@s.whatsapp.net", "report")
    # A reply is looked up under the address; the stored schedule is left alone.
    assert gateway._seed_continuable_session.call_args.args[0].channel_id == "15550100@s.whatsapp.net"
    assert target.channel_id == dump


@pytest.mark.parametrize("name", ["team-2024", "family", ""])
def test_a_name_is_not_sent_to_as_a_number(name):
    adapter = WhatsAppWebAdapter()
    adapter._client, adapter._is_connected = SimpleNamespace(send_message=AsyncMock()), True
    assert asyncio.run(adapter.send_message(name, "report")) is None
    adapter._client.send_message.assert_not_called()
