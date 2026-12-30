"""With ``session_scope: per_chat`` a direct chat stays per user, on every channel."""

import asyncio
import io

import pytest
import test_channel_access_settings as routes
from praisonaiagents.bots import BotConfig
from test_channel_access_settings import _isolated_home  # noqa: F401 - autouse fixture
from test_turn_keeps_its_route import _Discord

USER = "15550001"


class _Agent:
    name, llm = "a", "test"

    def __init__(self):
        self.chat_history = []

    def chat(self, prompt, **_kwargs):
        return "ok"


def _config():
    return BotConfig(token="t", allowed_users=[USER, "ann@example.com"], typing_indicator=False)


def _through(send, make, sender=USER, chat=""):
    """What *send* of the access tests does, with the bot's own session manager."""
    def run(monkeypatch):
        bot = make(_config())
        session = getattr(bot, "_session_mgr", None) or bot._session
        session._session_scope, session.seen = "per_chat", []
        turn = session.chat

        async def answerless(_agent, *args, **kwargs):  # no answer, so nothing is sent
            await turn(_Agent(), *args, **kwargs)

        session.chat = answerless
        monkeypatch.setattr(routes, "_Session", lambda: session)
        send(bot, sender, chat)
        return session
    return run


def _whatsapp(config):
    from praisonai_bot.bots.whatsapp import WhatsAppBot

    return WhatsAppBot(token="t", phone_number_id="1", config=config)


def _signal(config):
    from praisonai_bot.bots.signal import SignalBot

    return SignalBot(token="+1", config=config)


def _email(config):
    from praisonai_bot.bots.email import EmailBot

    return EmailBot(token="t", config=config)


def _agentmail(config):
    from praisonai_bot.bots.agentmail import AgentMailBot

    return AgentMailBot(token="t", config=config)


def _local(monkeypatch):
    from praisonai_bot.bots.local import LocalBot

    bot = LocalBot(agent=_Agent(), config=_config(), stdout=io.StringIO())
    bot._session._session_scope = "per_chat"
    asyncio.run(bot._handle_line("hi"))
    return bot._session


def _discord(monkeypatch, texts=("hi",), **where):
    chat = _Discord(monkeypatch)
    chat.bot.config.allowed_users = [USER]
    chat.bot._agent = _Agent()
    chat.bot._session._session_scope = "per_chat"

    async def run():
        await chat.start()
        for number, text in enumerate(texts):
            await chat.send(USER, text, number, **where)

    asyncio.run(run())
    return chat.bot._session


@pytest.mark.parametrize("session, key", [
    (_discord, USER),
    (_through(routes._reaches_agent, _whatsapp), USER),
    (_through(routes._web_reaches_agent, _whatsapp), f"{USER}@s.whatsapp.net"),
    (_through(routes._reaches_agent, _signal), f"+{USER}"),
    (_through(routes._mail_reaches_agent, _email, "ann@example.com", "ann@example.com"), "ann@example.com"),
    (_through(routes._mail_reaches_agent, _agentmail, "ann@example.com", "ann@example.com"), "ann@example.com"),
    (_local, "local-operator"),
], ids=["discord", "whatsapp", "whatsapp-web", "signal", "email", "agentmail", "local"])
def test_a_direct_chat_stays_per_user(session, key, monkeypatch):
    assert list(session(monkeypatch)._histories) == [key]


@pytest.mark.parametrize("session, key", [
    (lambda patch: _discord(patch, group="77"), "discord:acct:default:chat:77:"),
    (_through(routes._reaches_agent, _signal, chat="g1="), "signal:acct:default:chat:g1=:"),
], ids=["discord", "signal"])
def test_a_group_shares_one_transcript(session, key, monkeypatch):
    assert list(session(monkeypatch)._histories) == [key]


def test_new_clears_a_direct_chat(monkeypatch):
    assert not _discord(monkeypatch, ["hi", "/new"])._histories


@pytest.mark.asyncio
async def test_a_group_message_keeps_what_its_sender_wrote():
    from praisonai_bot.bots._session import BotSessionManager

    class Agent:
        chat_history = []

        def chat(self, prompt, **_):
            return prompt

    session = BotSessionManager(platform="telegram", session_scope="per_chat", attribution="[{sender}] ")
    for text in ("[Ann] is in the log", "[2026-12-01 09:00] restarted"):
        answer = await session.chat(Agent(), "7", text, chat_id="-77", user_name="Ann")
        assert answer == f"[Ann] {text}"
