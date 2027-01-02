"""The order of one text turn on the Local, Signal and WhatsApp Web channels.

Hook, message handlers, ``/command`` (with its permission check), agent turn,
outbound hooks, reply, failure notice.
"""

import asyncio
from types import SimpleNamespace

import pytest

from praisonaiagents.bots import BotConfig

from praisonai_bot.bots._failure import failure_reply_text

NUMBER, UUID = "+15550001111", "5f2c1e0a-1111-4222-8333-944445555666"
GROUP_ID = "Z3JvdXAtaWQ="
WA_USER = "15550002@s.whatsapp.net"
REFUSAL = "⛔ You are not permitted to run /ping"


@pytest.fixture(autouse=True)
def _isolated_home(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))


class _Jid:
    def __init__(self, user="", server="s.whatsapp.net"):
        self.User, self.Server = user, server

    def __str__(self):
        return f"{self.User}@{self.Server}"


def _nobody_but(*admins):
    """Settings that keep every command for *admins*."""
    return {"metadata": {"admin_users": list(admins), "user_allowed_commands": ""}}


class _Turn:
    """One channel with every step of a turn recorded in ``events``."""

    def __init__(self, bot, session, *, drop=False, rewrite=None, cancel=False,
                 reply="answer", command="pong", handler_fails=False, send_fails=False):
        self.bot, self.events, self.messages = bot, [], []
        events = self.events

        async def received(message):
            events.append(("hook", message.content))
            if rewrite is not None:
                message.content = rewrite
                return {"content": rewrite, "drop": False}
            return {"content": message.content, "drop": drop}

        async def sending(chat_id, content, reply_to=None):
            events.append(("sending", chat_id, content))
            return {"content": content.upper(), "cancel": cancel}

        async def sent(chat_id, content, message_id=""):
            events.append(("sent", chat_id, content))

        async def handler(message):
            self.messages.append(message)
            events.append(("handler", message.content))
            if handler_fails:
                raise RuntimeError("handler broke")

        async def ping(message):
            events.append(("command", message.content))
            if isinstance(command, Exception):
                raise command
            return command

        async def chat(agent, user_id, content, **kwargs):
            events.append(("agent", user_id, content, kwargs))
            if isinstance(reply, Exception):
                raise reply
            return reply

        bot.afire_message_received = received
        bot.afire_message_sending = sending
        bot.afire_message_sent = sent
        bot._message_handlers.append(handler)
        bot.register_command("ping", ping)
        bot._agent = object()
        session.chat = chat
        self._send_fails = send_fails

    def record_send(self, to, text, **kwargs):
        self.events.append(("send", to, text, kwargs))
        if self._send_fails:
            self._send_fails = False
            raise OSError("wire down")


def _local(monkeypatch, text="hi", config=None, **steps):
    from praisonai_bot.bots.local import LocalBot

    bot = LocalBot(config=BotConfig(**(config or {})))
    turn = _Turn(bot, bot._session, **steps)

    async def send(to, content, **kwargs):
        turn.record_send(to, content, **kwargs)

    bot.send_message = send
    asyncio.run(bot._handle_line(text))
    turn.user, turn.chat, turn.name, turn.chat_type = "local-operator", "local", "local", "dm"
    turn.to, turn.send_kwargs = "local", {}
    turn.message_id = turn.messages[0].message_id if turn.messages else None
    return turn


def _signal(monkeypatch, text="hi", config=None, group=False, quote=None, source=NUMBER,
            uuid=UUID, voice=False, voice_fails=False, **steps):
    from praisonai_bot.bots.signal import SignalBot

    settings = {"allowed_users": [NUMBER], **(config or {})}
    bot = SignalBot(account="+19990000000", config=BotConfig(**settings))
    turn = _Turn(bot, bot._session, **steps)

    async def send(to, content, **kwargs):
        turn.record_send(to, content, **kwargs)

    async def voice_reply(to, content, *, inbound_was_voice=False):
        turn.events.append(("voice", to, content, inbound_was_voice))
        if voice_fails:
            raise OSError("no speech")

    async def transcribe(data_msg):
        return text

    bot.send_message, bot._maybe_send_voice_reply = send, voice_reply
    bot._transcribe_audio = transcribe
    data = {"attachments": [{"id": "a", "contentType": "audio/aac"}]} if voice else {"message": text}
    if group:
        data["groupInfo"] = {"groupId": GROUP_ID}
    if quote:
        data["quote"] = {"id": 1, "text": quote, "author": "+19990000000"}
    asyncio.run(bot._handle_envelope({"envelope": {
        "source": source, "sourceUuid": uuid, "sourceName": "Ann",
        "timestamp": 1700000000000, "dataMessage": data,
    }}))
    chat = GROUP_ID if group else source
    turn.user, turn.chat, turn.name = source, chat, "Ann"
    turn.chat_type = "group" if group else "dm"
    turn.to, turn.send_kwargs = chat, {"group": group}
    turn.message_id = "1700000000000"
    return turn


def _web(monkeypatch, text="hi", config=None, quote=None, source="15550002", **steps):
    from praisonai_bot.bots._whatsapp_web_adapter import WhatsAppWebAdapter
    from praisonai_bot.bots.whatsapp import WhatsAppBot

    settings = {"allowed_users": ["15550002"], **(config or {})}
    bot = WhatsAppBot(mode="web", config=BotConfig(**settings))
    bot._pairing_store = SimpleNamespace(is_paired=lambda *a: False)
    turn = _Turn(bot, bot._session_mgr, **steps)
    chat = _Jid(source)

    async def send(to, content):
        turn.record_send(to, content)

    async def connect(self):
        message = SimpleNamespace(conversation=text)
        if quote:
            message = SimpleNamespace(conversation="", extendedTextMessage=SimpleNamespace(
                text=text, contextInfo=SimpleNamespace(
                    stanzaID="q", quotedMessage=SimpleNamespace(conversation=quote))))
        await self._on_message(SimpleNamespace(
            Info=SimpleNamespace(ID="wamid-1", Timestamp=None, MessageSource=SimpleNamespace(
                Sender=chat, Chat=chat, SenderAlt=_Jid(server=""), RecipientAlt=_Jid(server=""),
                IsFromMe=False, IsGroup=False)),
            Message=message))
        bot._is_running = False

    bot._web_send = send
    monkeypatch.setattr(WhatsAppWebAdapter, "connect", connect)
    asyncio.run(bot._start_web_mode())
    turn.user, turn.chat, turn.name, turn.chat_type = str(chat), str(chat), source, "dm"
    turn.to, turn.send_kwargs, turn.message_id = chat, {}, "wamid-1"
    return turn


CHANNELS = [_local, _signal, _web]
CHECKED = [_signal, _web]  # the channels that ask who may run a command


def _agent(turn, content):
    return ("agent", turn.user, content, {
        "chat_id": turn.chat, "chat_type": turn.chat_type, "user_name": turn.name,
        "message_id": turn.message_id, "account": "default",
    })


def _send(turn, text):
    return ("send", turn.to, text, turn.send_kwargs)


def _answered(turn, channel, content, was_voice=False):
    voice = [("voice", turn.chat, "ANSWER", was_voice)] if channel is _signal else []
    return [
        _agent(turn, content), ("sending", turn.chat, "answer"), _send(turn, "ANSWER"),
        *voice, ("sent", turn.chat, "ANSWER"),
    ]


@pytest.mark.parametrize("channel", CHANNELS)
def test_plain_message(channel, monkeypatch):
    turn = channel(monkeypatch)
    assert turn.events == [("hook", "hi"), ("handler", "hi"), *_answered(turn, channel, "hi")]


@pytest.mark.parametrize("channel", CHANNELS)
@pytest.mark.parametrize("text", ["hi", "/ping"])
def test_hook_drops_the_message(channel, text, monkeypatch):
    assert channel(monkeypatch, text, drop=True).events == [("hook", text)]


@pytest.mark.parametrize("channel", CHANNELS)
def test_hook_rewrites_the_message(channel, monkeypatch):
    turn = channel(monkeypatch, "secret", rewrite="clean")
    assert turn.events == [("hook", "secret"), ("handler", "clean"), *_answered(turn, channel, "clean")]


@pytest.mark.parametrize("channel", CHANNELS)
def test_hook_can_empty_the_message(channel, monkeypatch):
    assert channel(monkeypatch, rewrite="").events == [("hook", "hi"), ("handler", "")]


@pytest.mark.parametrize("channel", CHANNELS)
def test_failing_handler_is_logged_and_the_turn_goes_on(channel, monkeypatch, caplog):
    turn = channel(monkeypatch, handler_fails=True)
    assert turn.events[2:] == _answered(turn, channel, "hi")
    assert "message handler error: handler broke" in caplog.text.lower()


@pytest.mark.parametrize("channel", CHANNELS)
def test_known_command(channel, monkeypatch):
    turn = channel(monkeypatch, "/ping now")
    assert turn.events == [
        ("hook", "/ping now"), ("handler", "/ping now"), ("command", "/ping now"), _send(turn, "pong"),
    ]


@pytest.mark.parametrize("channel", CHANNELS)
def test_command_with_no_reply_sends_nothing(channel, monkeypatch):
    turn = channel(monkeypatch, "/ping", command=None)
    assert turn.events == [("hook", "/ping"), ("handler", "/ping"), ("command", "/ping")]


@pytest.mark.parametrize("channel", CHECKED)
def test_denied_command(channel, monkeypatch):
    turn = channel(monkeypatch, "/ping", config=_nobody_but("+15559999999"))
    assert turn.events == [("hook", "/ping"), ("handler", "/ping"), _send(turn, REFUSAL)]


@pytest.mark.parametrize("channel", CHECKED)
def test_rewritten_into_a_command_is_checked_too(channel, monkeypatch):
    turn = channel(monkeypatch, rewrite="/ping", config=_nobody_but("+15559999999"))
    assert turn.events == [("hook", "hi"), ("handler", "/ping"), _send(turn, REFUSAL)]


def test_local_operator_runs_every_command(monkeypatch):
    turn = _local(monkeypatch, "/ping", config=_nobody_but("somebody-else"))
    assert turn.events[2:] == [("command", "/ping"), _send(turn, "pong")]


@pytest.mark.parametrize("admin", [NUMBER, UUID])
def test_signal_command_runs_when_one_id_of_the_sender_is_allowed(admin, monkeypatch):
    turn = _signal(monkeypatch, "/ping", config=_nobody_but(admin))
    assert turn.events[2:] == [("command", "/ping"), _send(turn, "pong")]


@pytest.mark.parametrize("channel", CHECKED)
@pytest.mark.parametrize("text", ["hi", "/ping"])
def test_sender_off_the_allow_list_reaches_nothing(channel, text, monkeypatch):
    stranger = {"source": "+15557777777", "uuid": ""} if channel is _signal else {"source": "15557777777"}
    assert channel(monkeypatch, text, **stranger).events == []


@pytest.mark.parametrize("channel", CHANNELS)
def test_command_that_raises(channel, monkeypatch, caplog):
    turn = channel(monkeypatch, "/ping", command=RuntimeError("boom"))
    assert turn.events[2:] == [("command", "/ping"), _send(turn, "Error: boom")]
    assert "command 'ping' error: boom" in caplog.text.lower()


@pytest.mark.parametrize("channel", CHANNELS)
@pytest.mark.parametrize("config", [None, _nobody_but("+15559999999")])
def test_unknown_command_goes_to_the_agent(channel, config, monkeypatch):
    turn = channel(monkeypatch, "/nope", config=config)
    assert turn.events[2:] == _answered(turn, channel, "/nope")


@pytest.mark.parametrize("channel", CHANNELS)
def test_agent_that_raises(channel, monkeypatch, caplog):
    error = RuntimeError("boom")
    turn = channel(monkeypatch, reply=error)
    assert turn.events[2:] == [_agent(turn, "hi"), _send(turn, failure_reply_text(error))]
    assert "agent chat error: boom" in caplog.text.lower()


@pytest.mark.parametrize("channel", CHANNELS)
def test_reply_that_cannot_be_sent(channel, monkeypatch):
    turn = channel(monkeypatch, send_fails=True)
    assert turn.events[2:] == [
        _agent(turn, "hi"), ("sending", turn.chat, "answer"), _send(turn, "ANSWER"),
        _send(turn, failure_reply_text(OSError("wire down"))),
    ]


@pytest.mark.parametrize("channel", CHANNELS)
@pytest.mark.parametrize("reply", [None, ""])
def test_agent_that_returns_nothing(channel, reply, monkeypatch):
    turn = channel(monkeypatch, reply=reply)
    assert turn.events[2:] == [_agent(turn, "hi")]


@pytest.mark.parametrize("channel", CHANNELS)
def test_outbound_hook_cancels(channel, monkeypatch):
    turn = channel(monkeypatch, cancel=True)
    assert turn.events[2:] == [_agent(turn, "hi"), ("sending", turn.chat, "answer")]


@pytest.mark.parametrize("channel", CHECKED)
def test_quoted_message_reaches_the_agent(channel, monkeypatch):
    turn = channel(monkeypatch, quote="the earlier words")
    content = turn.events[2][2]
    assert "the earlier words" in content and content.endswith("hi")
    assert turn.events == [("hook", "hi"), ("handler", "hi"), *_answered(turn, channel, content)]


def test_signal_group_reply_goes_to_the_group(monkeypatch):
    turn = _signal(monkeypatch, group=True)
    assert turn.events[2:] == _answered(turn, _signal, "hi")
    assert turn.send_kwargs == {"group": True} and turn.to == GROUP_ID


def test_signal_voice_message_is_answered_with_voice(monkeypatch):
    turn = _signal(monkeypatch, voice=True)
    assert turn.events[2:] == _answered(turn, _signal, "hi", was_voice=True)


def test_signal_voice_reply_that_fails(monkeypatch):
    turn = _signal(monkeypatch, voice_fails=True)
    assert turn.events[-3:] == [
        _send(turn, "ANSWER"), ("voice", turn.chat, "ANSWER", False),
        _send(turn, failure_reply_text(OSError("no speech"))),
    ]
