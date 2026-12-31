"""On Slack and Discord a text does not overtake the voice note that was sent before it."""

import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from praisonaiagents.bots import BotConfig


class _Registry:
    """Stands for the Slack app and the Discord client: keeps the handlers."""

    def __init__(self, handlers):
        self.handlers = handlers
        self.user = SimpleNamespace(id=1, mentioned_in=lambda _m: False)
        self.start = AsyncMock()

    def __call__(self, *_, **__):
        return self

    def event(self, name):
        if callable(name):  # Discord: @client.event
            self.handlers[name.__name__] = name
            return name
        return lambda fn: self.handlers.setdefault(name, fn)

    def command(self, _name):
        return lambda fn: fn

    action = command

    async def auth_test(self):
        return {"user_id": "UBOT", "user": "bot"}


def _discord(monkeypatch, handlers):
    from praisonai_bot.bots.discord import DiscordBot

    app = _Registry(handlers)
    commands = SimpleNamespace(Bot=app)
    monkeypatch.setitem(sys.modules, "discord", MagicMock())
    monkeypatch.setitem(sys.modules, "discord.ext", SimpleNamespace(commands=commands))
    bot = DiscordBot(token="t", agent=MagicMock(), config=BotConfig(
        token="t", allowed_users=["7", "8"], typing_indicator=False))
    bot._send_long_message = AsyncMock()
    ids = iter(range(100, 200))

    def message(text="", voice=False, user=7, chat=5):
        attachments = [SimpleNamespace(content_type="audio/ogg")] if voice else []
        return handlers["on_message"](SimpleNamespace(
            id=next(ids), content=text, attachments=attachments, guild=None, reference=None,
            author=SimpleNamespace(id=user, name="p", display_name="P", bot=False),
            channel=SimpleNamespace(id=chat, name="c"), created_at=None, mentions=[],
            reply=AsyncMock(), add_reaction=AsyncMock(), remove_reaction=AsyncMock()))
    return bot, message


def _slack(monkeypatch, handlers):
    from praisonai_bot.bots.slack import SlackBot

    app = _Registry(handlers)
    for name in ("slack_bolt", "slack_bolt.adapter", "slack_bolt.adapter.socket_mode",
                 "slack_bolt.adapter.socket_mode.async_handler", "slack_sdk", "slack_sdk.web"):
        monkeypatch.setitem(sys.modules, name, MagicMock())
    monkeypatch.setitem(sys.modules, "slack_bolt.async_app", SimpleNamespace(AsyncApp=app))
    monkeypatch.setitem(sys.modules, "slack_sdk.web.async_client", SimpleNamespace(AsyncWebClient=app))
    bot = SlackBot(token="t", agent=MagicMock(), config=BotConfig(token="t", allowed_users=["7", "8"]))
    bot._send_response_with_media = AsyncMock()
    ids = iter(range(100, 200))

    def message(text="", voice=False, user=7, chat=5):
        files = [{"mimetype": "audio/ogg"}] if voice else []
        return handlers["message"]({
            "user": str(user), "channel": str(chat), "channel_type": "im", "ts": str(next(ids)),
            "text": text, "files": files}, AsyncMock())
    return bot, message


@pytest.fixture(params=[_slack, _discord], ids=["slack", "discord"])
def chat(request, monkeypatch):
    """The bot after ``start()``. ``turns`` gets each text that reaches the agent."""
    turns = []
    bot, message = request.param(monkeypatch, {})
    asyncio.run(bot.start())
    bot._ack = SimpleNamespace(enabled=False)
    bot._streaming_config = None
    bot._debouncer.debounce = AsyncMock(side_effect=lambda _key, text: SimpleNamespace(final=text))

    async def answer(_agent, _user, text, **_):
        turns.append(text)
        return "ok"

    async def transcribe(_message):
        await asyncio.sleep(0.2)
        return "voice"

    bot._session = SimpleNamespace(chat=answer, cancel_run=lambda *_, **__: turns.append("stopped") or True)
    bot._transcribe_audio = transcribe
    bot._maybe_send_voice_reply = AsyncMock()
    return SimpleNamespace(bot=bot, message=message, turns=turns)


def _arrive(*messages):
    async def main():
        await asyncio.gather(*messages)
    asyncio.run(main())


def test_text_waits_for_the_voice_note(chat):
    _arrive(chat.message(voice=True), chat.message("text"))
    assert chat.turns == ["voice", "text"]


def test_stop_does_not_wait(chat):
    _arrive(chat.message(voice=True), chat.message("/stop"))
    assert chat.turns == ["stopped", "voice"]


@pytest.mark.parametrize("other", [{"user": 8}, {"chat": 6}])
def test_other_people_and_chats_do_not_wait(chat, other):
    _arrive(chat.message(voice=True), chat.message("text", **other))
    assert chat.turns == ["text", "voice"]


def test_a_failed_turn_lets_the_next_one_run(chat):
    async def fail(_message):
        raise RuntimeError("no transcript")

    chat.bot._transcribe_audio = fail

    async def main():
        await asyncio.gather(chat.message(voice=True), chat.message("text"), return_exceptions=True)
    asyncio.run(main())
    assert chat.turns == ["text"]


def test_a_conversation_with_nobody_waiting_is_forgotten():
    from praisonai_bot.bots._debounce import ArrivalOrders

    async def scenario():
        orders = ArrivalOrders()
        first, second = orders.join("a"), orders.join("a")
        first.leave()
        await asyncio.sleep(0)
        assert "a" in orders._orders  # the second is still in
        second.leave()
        await asyncio.sleep(0.01)
        assert orders._orders == {}

    asyncio.run(scenario())
