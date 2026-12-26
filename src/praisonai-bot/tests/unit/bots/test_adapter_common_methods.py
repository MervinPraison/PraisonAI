"""What every chat adapter offers in common, and the built-in commands."""

from __future__ import annotations

import asyncio
import importlib
from types import SimpleNamespace

import pytest

ADAPTERS = {
    "agentmail": ("AgentMailBot", {"token": "t"}),
    "discord": ("DiscordBot", {"token": "t"}),
    "email": ("EmailBot", {"token": "t", "email_address": "bot@example.com"}),
    "linear": ("LinearBot", {"token": "t"}),
    "local": ("LocalBot", {}),
    "signal": ("SignalBot", {"account": "+15550001"}),
    "slack": ("SlackBot", {"token": "t"}),
    "telegram": ("TelegramBot", {"token": "t"}),
    "whatsapp": ("WhatsAppBot", {"token": "t", "phone_number_id": "1"}),
}


def _adapter(platform):
    name, kwargs = ADAPTERS[platform]
    module = importlib.import_module(f"praisonai_bot.bots.{platform}")
    return getattr(module, name)(**kwargs)


@pytest.mark.parametrize("platform", ADAPTERS)
def test_state_and_agent(platform):
    bot = _adapter(platform)
    assert bot.is_running is False
    bot._is_running, bot._bot_user = True, "me"
    assert (bot.is_running, bot.bot_user) == (True, "me")
    for name in ("is_running", "bot_user"):
        with pytest.raises(AttributeError):
            setattr(bot, name, None)
    agent = object()
    bot.set_agent(agent)
    assert bot.get_agent() is bot._agent is agent


@pytest.mark.parametrize("platform", [p for p in ADAPTERS if p != "linear"])
def test_handler_decorators(platform):
    bot = _adapter(platform)

    def handler(message):
        return None

    assert bot.on_message(handler) is handler
    assert bot._message_handlers == [handler]
    assert bot.on_command("Ping")(handler) is handler
    key = "ping" if platform in ("email", "agentmail") else "Ping"
    assert bot._command_handlers[key] is handler
    listed = "Ping" in [info.name for info in bot.list_commands()]
    assert listed is (platform in ("local", "signal", "whatsapp"))


def test_linear_offers_no_handler_decorators():
    """The gateway looks for ``on_message`` to decide how it routes a channel."""
    bot = _adapter("linear")
    assert not hasattr(bot, "on_message")
    assert not hasattr(bot, "on_command")


@pytest.mark.parametrize("platform", ["linear", "local", "signal", "whatsapp"])
def test_builtin_commands(platform, monkeypatch):
    bot = _adapter(platform)
    calls = []
    session = SimpleNamespace(
        reset=lambda user_id, **route: calls.append(("reset", user_id, route)),
        cancel_run=lambda user_id, _reason: calls.append(("stop", user_id)) or True,
    )
    monkeypatch.setattr(
        bot, "_session_mgr" if platform in ("linear", "whatsapp") else "_session", session
    )
    names = ["status", "new", "help"] + ([] if platform == "linear" else ["stop"])
    assert list(bot._command_handlers) == names

    def run(name, sender=SimpleNamespace(user_id="u1")):
        message = SimpleNamespace(sender=sender, channel=SimpleNamespace(channel_id="c1", channel_type="group"))
        return asyncio.run(bot._command_handlers[name](message))

    assert f"Platform: {platform}" in run("status")
    assert "/help" in run("help")
    assert run("new") == "Session reset. Send a message to start a new conversation."
    run("new", sender=None)
    user, nobody = ("u1", "unknown")
    if platform == "local":
        user = nobody = "local-operator"
    route = {}
    if platform in ("signal", "whatsapp"):  # a shared group session is reset as a whole
        route = {"account": "default", "chat_id": "c1", "chat_type": "group"}
    assert calls == [("reset", user, route), ("reset", nobody, route)]
    if platform != "linear":
        assert run("stop").startswith("✅ Current task cancelled.")
        assert calls[-1] == ("stop", user)


@pytest.mark.parametrize("platform", ["linear", "local", "signal", "whatsapp"])
def test_help_lists_a_custom_command(platform):
    bot = _adapter(platform)
    bot.register_command("ping", lambda msg: None, description="Answer pong")
    reply = asyncio.run(bot._command_handlers["help"](SimpleNamespace(sender=None)))
    assert "/ping - Answer pong" in reply
    assert reply.count("/status") == 1
