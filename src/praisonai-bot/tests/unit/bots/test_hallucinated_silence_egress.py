"""Narrated silence is dropped at the shared egress decision point (#7962)."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from praisonai_bot.bots._protocol_mixin import MessageHookMixin
from praisonai_bot.bots.delivery import DeliveryRouter


class _Cfg:
    silence_token = None


class _FakeBot(MessageHookMixin):
    platform = "telegram"

    def __init__(self, allow_silence=True, token=None):
        self._allow_silence = allow_silence
        self.config = _Cfg()
        self.config.silence_token = token

    def _get_hook_runner(self):
        return None


@pytest.mark.parametrize("text", ["*(silent)*", "🔇", ".", "(no response needed)", "NO_REPLY"])
def test_narrated_silence_is_cancelled(text):
    res = _FakeBot().fire_message_sending("chan", text)
    assert res["cancel"] is True
    assert res.get("silent") is True


def test_narrated_silence_cancelled_with_custom_token():
    bot = _FakeBot(token="<quiet>")
    assert bot.fire_message_sending("chan", "*(silent)*")["cancel"] is True
    assert bot.fire_message_sending("chan", "<quiet>")["cancel"] is True
    assert bot.fire_message_sending("chan", "[SILENT]")["cancel"] is False
    assert bot.fire_message_sending("chan", "NO_REPLY")["cancel"] is False


@pytest.mark.parametrize("text", ["done", "yes", "No comment"])
def test_terse_answers_are_delivered(text):
    res = _FakeBot().fire_message_sending("chan", text)
    assert res["cancel"] is False
    assert res["content"] == text


def test_silence_disabled_keeps_legacy_delivery():
    res = _FakeBot(allow_silence=False).fire_message_sending("chan", "*(silent)*")
    assert res["cancel"] is False
    assert res["content"] == "*(silent)*"


def _mail_bot(monkeypatch, tmp_path, platform, allow_silence=True):
    from praisonaiagents.bots import BotConfig
    from praisonai_bot.bots.agentmail import AgentMailBot
    from praisonai_bot.bots.email import EmailBot

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    config = BotConfig(
        token="unused", allow_silence=allow_silence, allowed_users=["reader@example.com"],
    )
    sent = []
    if platform == "email":
        bot = EmailBot(token="unused", config=config, email_address="agent@example.com")

        def record_smtp(msg, _recipients):
            sent.append(msg.get_payload(decode=True).decode(msg.get_content_charset() or "utf-8"))

        monkeypatch.setattr(bot, "_send_smtp", record_smtp)
    else:
        bot = AgentMailBot(token="unused", config=config)
        messages = SimpleNamespace(send=lambda _inbox, **kwargs: sent.append(kwargs["text"]))
        client = SimpleNamespace(inboxes=SimpleNamespace(messages=messages))
        monkeypatch.setattr(bot, "_get_client", lambda: client)
    return bot, sent


@pytest.mark.asyncio
@pytest.mark.parametrize("source", [None, "scheduled"])
@pytest.mark.parametrize("platform", ["email", "agentmail"])
async def test_proactive_email_delivers_terse_artifact(monkeypatch, tmp_path, source, platform):
    """Both standalone and gateway schedules use the router's adapter seam."""
    bot, sent = _mail_bot(monkeypatch, tmp_path, platform)

    class BotOS:
        def get_bot(self, requested_platform):
            assert requested_platform == platform
            return bot

    router = DeliveryRouter(BotOS())
    assert await router.deliver(f"{platform}:reader@example.com", ".", _delivery_source=source)
    assert sent == ["."]
    assert bot.fire_message_sending("reader@example.com", "NO_REPLY")["cancel"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("platform", ["email", "agentmail"])
@pytest.mark.parametrize("text", [".", "*(silent)*", "🔇"])
async def test_public_mail_send_preserves_literal_narration(monkeypatch, tmp_path, platform, text):
    bot, sent = _mail_bot(monkeypatch, tmp_path, platform)

    await bot.send_message("reader@example.com", text)
    explicit = await bot.send_message("reader@example.com", "NO_REPLY")

    assert sent == [text]
    assert explicit.metadata["silent"]


@pytest.mark.asyncio
@pytest.mark.parametrize("platform", ["email", "agentmail"])
@pytest.mark.parametrize(
    ("response", "allow_silence", "send_count"),
    [(".", True, 0), ("*(silent)*", True, 0), ("NO_REPLY", True, 0),
     ("Done.", True, 1), ("   ", True, 1), (".", False, 1)],
)
async def test_inbound_agent_replies_distinguish_silence_and_content(
    monkeypatch, tmp_path, platform, response, allow_silence, send_count,
):
    from praisonaiagents.bots import BotChannel, BotMessage, BotUser

    bot, sent = _mail_bot(monkeypatch, tmp_path, platform, allow_silence)
    bot.set_agent(SimpleNamespace())
    chat = AsyncMock(return_value=response)
    monkeypatch.setattr(bot._session, "chat", chat)
    sender = "reader@example.com"

    await bot._handle_message(BotMessage(
        content="What should we do?",
        sender=BotUser(user_id=sender),
        channel=BotChannel(channel_id=sender),
        metadata={"subject": "A question"},
    ))

    chat.assert_awaited_once()
    assert len(sent) == send_count
    if sent and response.strip():
        assert sent == [response]
    elif sent:
        assert sent[0].strip()


@pytest.fixture
def literal_email(monkeypatch, tmp_path):
    return _mail_bot(monkeypatch, tmp_path, "email")


def test_gateway_send_delivers_literal_operator_message(monkeypatch, tmp_path, literal_email):
    from typer.testing import CliRunner

    from praisonai_bot.cli.commands.gateway import app
    from praisonai_bot.gateway.server import WebSocketGateway

    bot, sent = literal_email
    monkeypatch.setattr(bot, "start", AsyncMock())
    monkeypatch.setattr(bot, "stop", AsyncMock())
    monkeypatch.setattr(WebSocketGateway, "_create_bot", lambda *_: bot)
    config = tmp_path / "gateway.yaml"
    config.write_text("channels:\n  email:\n    platform: email\n", encoding="utf-8")

    result = CliRunner().invoke(app, [
        "send", "--config", str(config), "--channel", "email",
        "--channel-id", "reader@example.com", "--message", ".",
    ])

    assert result.exit_code == 0, result.output
    assert sent == ["."]


@pytest.mark.asyncio
async def test_gateway_hook_fallback_delivers_literal_reply(literal_email):
    from praisonai_bot.gateway.server import WebSocketGateway

    bot, sent = literal_email
    gateway = SimpleNamespace(delivery_router=None, get_channel_bot=lambda name: bot)

    assert await WebSocketGateway._deliver_hook_reply(gateway, "email:reader@example.com", ".")
    assert sent == ["."]


@pytest.mark.asyncio
@pytest.mark.parametrize(("response", "sent"), [(".", False), ("Done.", True)])
async def test_signal_interactive_reply_still_uses_narration_filter(
    monkeypatch, tmp_path, response, sent,
):
    from praisonaiagents.bots import BotConfig
    from praisonai_bot.bots.signal import SignalBot

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    sender = "+12025550123"
    bot = SignalBot(
        agent=SimpleNamespace(),
        allowed_users=[sender],
        config=BotConfig(token="", allow_silence=True),
    )
    chat = AsyncMock(return_value=response)
    send = AsyncMock()
    monkeypatch.setattr(bot._session, "chat", chat)
    monkeypatch.setattr(bot, "send_message", send)

    await bot._handle_envelope({"source": sender, "dataMessage": {"message": "Hello"}})

    chat.assert_awaited_once()
    if sent:
        send.assert_awaited_once_with(sender, response, group=False)
    else:
        send.assert_not_awaited()
