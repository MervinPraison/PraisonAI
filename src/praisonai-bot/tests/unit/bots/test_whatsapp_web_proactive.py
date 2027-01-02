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


@pytest.mark.asyncio
async def test_whatsapp_web_later_chunk_failure_marks_partial_delivery(tmp_path):
    """When chunk k > 0 fails in WhatsApp Web mode, the raised error is marked as partial delivery."""
    from praisonai_bot.bots._resilience import DeliveryOutcome, classify_send_outcome

    bot = _web_bot(side_effect=["id-1", ConnectionRefusedError("connection refused")])
    bot.config.max_message_length = 4
    bot._ensure_outbound_resilience()
    bot._outbound_backoff.max_attempts = 1
    bot._outbound_dlq = OutboundDLQ(path=tmp_path / "dlq.sqlite")

    with pytest.raises(ConnectionRefusedError) as exc_info:
        await bot.send_message("15550100", "abcdefg")

    assert getattr(exc_info.value, "_partial_delivery", False) is True
    assert classify_send_outcome(exc_info.value, "whatsapp") is DeliveryOutcome.UNCERTAIN


@pytest.mark.asyncio
async def test_whatsapp_cloud_later_chunk_failure_marks_partial_delivery(tmp_path):
    """When chunk k > 0 fails in WhatsApp Cloud mode, the raised error is marked as partial delivery."""
    from praisonai_bot.bots._resilience import DeliveryOutcome, classify_send_outcome

    bot = WhatsAppBot(token="tok", phone_number_id="pid", mode="cloud")
    bot.config.max_message_length = 4
    bot._rate_limiter = SimpleNamespace(acquire=AsyncMock())
    bot._ensure_outbound_resilience()
    bot._outbound_backoff.max_attempts = 1
    bot._outbound_dlq = OutboundDLQ(path=tmp_path / "dlq.sqlite")

    calls = 0

    class _FakeResp:
        def __init__(self, data):
            self._data = data

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def json(self):
            return self._data

    def fake_post(url, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return _FakeResp({"messages": [{"id": "m1"}]})
        raise ConnectionRefusedError("connection refused")

    bot._http_session = SimpleNamespace(post=fake_post)

    with pytest.raises(ConnectionRefusedError) as exc_info:
        await bot.send_message("15550100", "abcdefg")

    assert getattr(exc_info.value, "_partial_delivery", False) is True
    assert classify_send_outcome(exc_info.value, "whatsapp") is DeliveryOutcome.UNCERTAIN

    # First chunk failing must NOT be marked partial delivery.
    calls = 0

    def fail_first(url, **kwargs):
        raise ConnectionRefusedError("connection refused")

    bot._http_session = SimpleNamespace(post=fail_first)
    with pytest.raises(ConnectionRefusedError) as first_exc:
        await bot.send_message("15550100", "abcdefg")
    assert getattr(first_exc.value, "_partial_delivery", False) is False
    assert classify_send_outcome(first_exc.value, "whatsapp") is DeliveryOutcome.NEVER_SENT


@pytest.mark.asyncio
async def test_whatsapp_web_on_message_tracked_in_background_tasks_for_drain(monkeypatch, tmp_path):
    """_on_web_message must track its task in _background_tasks so drain() waits
    for the handler (including _web_send) before stop() disconnects _web_adapter."""
    import praisonai_bot.bots._whatsapp_web_adapter as wa_mod

    captured_on_message = {}
    hook_entered = asyncio.Event()
    release_hook = asyncio.Event()
    sent_messages = []

    class _FakeWebAdapter:
        def __init__(self, **kwargs):
            captured_on_message["cb"] = kwargs["on_message"]
            self.is_connected = True
            self.connected_at = 1.0

        def has_saved_session(self):
            return True

        async def connect(self):
            return None

        async def disconnect(self):
            self.is_connected = False

        async def send_message(self, to, text):
            sent_messages.append((to, text))
            return "sent-1"

    monkeypatch.setattr(wa_mod, "WhatsAppWebAdapter", _FakeWebAdapter)

    bot = WhatsAppBot(mode="web", agent=object(), respond_to_all=True)
    bot._session_mgr = SimpleNamespace(
        chat=AsyncMock(return_value="agent reply"),
        running_turns=lambda: 0,
    )

    async def slow_sending_hook(channel_id, text):
        hook_entered.set()
        await release_hook.wait()
        return {"cancel": False, "content": text}

    bot.afire_message_sending = slow_sending_hook

    start_task = asyncio.create_task(bot._start_web_mode())
    # Wait until adapter is created
    for _ in range(50):
        if "cb" in captured_on_message:
            break
        await asyncio.sleep(0.01)
    assert "cb" in captured_on_message

    event = SimpleNamespace(
        Info=SimpleNamespace(
            MessageSource=SimpleNamespace(
                Sender="15550100@s.whatsapp.net",
                Chat="15550100@s.whatsapp.net",
                IsFromMe=True,
                IsGroup=False,
            ),
            ID="msg-1",
            Timestamp=100.0,
        ),
        Message=SimpleNamespace(conversation="hello"),
    )

    msg_task = asyncio.create_task(captured_on_message["cb"](event))
    try:
        await asyncio.wait_for(hook_entered.wait(), timeout=2.0)
        # Task must be tracked in _background_tasks even when running_turns() == 0
        assert msg_task in bot._background_tasks

        drain_task = asyncio.create_task(bot.drain(2.0))
        await asyncio.sleep(0.1)
        assert not drain_task.done()

        release_hook.set()
        abandoned = await asyncio.wait_for(drain_task, timeout=2.0)
        assert abandoned == 0
        await asyncio.wait_for(msg_task, timeout=2.0)
        assert msg_task not in bot._background_tasks
        assert sent_messages == [("15550100@s.whatsapp.net", "agent reply")]
    finally:
        release_hook.set()
        bot._is_running = False
        start_task.cancel()
        await asyncio.gather(msg_task, start_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_whatsapp_chunked_failure_parks_full_unsent_remainder_in_dlq(tmp_path):
    """When chunk 1 of a 3-chunk WhatsApp Web or Cloud message fails, DLQ must
    retain chunks[1:] (chunks 1 and 2), not just chunk 1."""
    from praisonai_bot.bots._dlq import OutboundDLQ
    from praisonai_bot.bots._resilience import BackoffPolicy

    # WhatsApp Web mode
    dlq_web = OutboundDLQ(path=tmp_path / "wa_web.sqlite")
    bot_web = WhatsAppBot(mode="web", agent=object())
    bot_web.config.max_message_length = 4
    bot_web._ensure_outbound_resilience()
    bot_web._outbound_backoff = BackoffPolicy(initial_ms=1, max_ms=2, factor=1.0, max_attempts=1, jitter=0.0)
    bot_web._outbound_dlq = dlq_web

    web_sent = []

    async def web_send(to, text):
        if len(web_sent) == 1:
            raise ConnectionRefusedError("web down")
        web_sent.append(text)
        return f"id-{len(web_sent)}"

    bot_web._web_adapter = SimpleNamespace(send_message=web_send)
    with pytest.raises(ConnectionRefusedError) as exc_web:
        await bot_web.send_message("15550100", "AAAABBBBCCCC", reply_to="r1")
    assert getattr(exc_web.value, "_partial_delivery", False) is True
    assert web_sent == ["AAAA"]
    web_entries = dlq_web.list()
    assert len(web_entries) == 1
    assert web_entries[0].reply_text == "BBBBCCCC"
    assert web_entries[0].reply_to == ""

    # WhatsApp Cloud mode
    dlq_cloud = OutboundDLQ(path=tmp_path / "wa_cloud.sqlite")
    bot_cloud = WhatsAppBot(token="t", phone_number_id="p", agent=object())
    bot_cloud.config.max_message_length = 4
    bot_cloud._ensure_outbound_resilience()
    bot_cloud._outbound_backoff = BackoffPolicy(initial_ms=1, max_ms=2, factor=1.0, max_attempts=1, jitter=0.0)
    bot_cloud._outbound_dlq = dlq_cloud

    cloud_calls = []

    class _FakeResp:
        def __init__(self, idx):
            self._idx = idx

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def json(self):
            return {"messages": [{"id": f"c-{self._idx}"}]}

    def cloud_post(url, **kwargs):
        idx = len(cloud_calls)
        cloud_calls.append(kwargs["json"]["text"]["body"])
        if idx == 1:
            raise ConnectionRefusedError("cloud down")
        return _FakeResp(idx)

    bot_cloud._http_session = SimpleNamespace(post=cloud_post)
    with pytest.raises(ConnectionRefusedError) as exc_cloud:
        await bot_cloud.send_message("15550100", "AAAABBBBCCCC", reply_to="r2")
    assert getattr(exc_cloud.value, "_partial_delivery", False) is True
    cloud_entries = dlq_cloud.list()
    assert len(cloud_entries) == 1
    assert cloud_entries[0].reply_text == "BBBBCCCC"
    assert cloud_entries[0].reply_to == ""


