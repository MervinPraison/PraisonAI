"""Built-in commands, reactions, typing and mail subjects of the smaller adapters."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from praisonai_bot.bots._protocol_mixin import ChatCommandMixin


def _adapter(name):
    from praisonaiagents.bots import BotConfig

    from praisonai_bot.bots.linear import LinearBot
    from praisonai_bot.bots.local import LocalBot
    from praisonai_bot.bots.signal import SignalBot
    from praisonai_bot.bots.whatsapp import WhatsAppBot

    classes = {"linear": LinearBot, "local": LocalBot, "signal": SignalBot, "whatsapp": WhatsAppBot}
    return classes[name](token="t", config=BotConfig(token="t"))


@pytest.mark.parametrize("name", ["linear", "local", "signal", "whatsapp"])
def test_help_lists_a_registered_command_and_stop_works(name):
    bot = _adapter(name)
    assert isinstance(bot, ChatCommandMixin)
    bot.register_command("ping", lambda message: "pong", description="Answer pong")
    message = SimpleNamespace(sender=SimpleNamespace(user_id="u1"))
    text = asyncio.run(bot._command_handlers["help"](message))
    assert "/ping - Answer pong" in text and text.count("/stop") == 1
    assert asyncio.run(bot._command_handlers["stop"](message))


@pytest.fixture
def discord_bot():
    """A bot whose client has not cached the channel, as for a new thread."""
    from praisonai_bot.bots.discord import DiscordBot

    class Channel:  # discord.py 2 has typing(), and no trigger_typing()
        def __init__(self):
            self.message = MagicMock(add_reaction=AsyncMock(), remove_reaction=AsyncMock())
            self.fetch_message = AsyncMock(return_value=self.message)
            self.typing = AsyncMock()

    bot = DiscordBot(token="t")
    channel = Channel()
    bot._client = MagicMock(fetch_channel=AsyncMock(return_value=channel))
    bot._client.get_channel.return_value = None
    return bot, channel


def test_discord_reactions_reach_a_channel_that_is_not_cached(discord_bot):
    bot, channel = discord_bot
    assert asyncio.run(bot.add_reaction("1", "2", "👍")) is True
    assert asyncio.run(bot.remove_reaction("1", "2", "👍")) is True
    channel.message.add_reaction.assert_awaited_once_with("👍")
    channel.message.remove_reaction.assert_awaited_once_with("👍", bot._client.user)


def test_discord_typing_uses_the_method_of_version_2(discord_bot):
    bot, channel = discord_bot
    asyncio.run(bot.send_typing("1"))
    channel.typing.assert_awaited_once_with()


def _mail_bot(name):
    from praisonaiagents.bots import BotConfig

    from praisonai_bot.bots.agentmail import AgentMailBot
    from praisonai_bot.bots.email import EmailBot

    cls = {"agentmail": AgentMailBot, "email": EmailBot}[name]
    bot = cls(token="t", agent=MagicMock(), config=BotConfig(token="t", unknown_user_policy="allow"))
    bot._session = bot._session_mgr = MagicMock(chat=AsyncMock(return_value="answer"))
    bot.send_message = AsyncMock()
    return bot


def _mail(subject):
    return SimpleNamespace(
        message_id="m1", content="hello", text="hello", thread_id=None, metadata={"subject": subject},
        sender=SimpleNamespace(user_id="ada@example.com", username="ada", display_name="Ada"),
        channel=SimpleNamespace(channel_id="inbox", name="inbox"),
    )


@pytest.mark.parametrize("name", ["agentmail", "email"])
@pytest.mark.parametrize("subject, reply", [
    ("Order", "Re: Order"), ("", "Re: Your message"), ("/", "Re: /"),
])
def test_reply_subject(name, subject, reply):
    bot = _mail_bot(name)
    asyncio.run(bot._handle_message(_mail(subject)))
    assert bot.send_message.await_args.kwargs["content"] == {"subject": reply, "body": "answer"}


def test_agentmail_webhook_with_null_fields_is_answered():
    bot = _mail_bot("agentmail")
    asyncio.run(bot._process_webhook_payload({"data": {
        "message_id": "m1", "from": "ada@example.com", "headers": None, "subject": None,
        "extracted_text": None, "text": "hello",
    }}))
    assert bot.send_message.await_args.kwargs["content"]["subject"] == "Re: Your message"
