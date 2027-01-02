"""Both email channels take a received mail through the same steps.

Hook, sender allow-list, command in the subject, message handlers, agent turn,
reply, and (AgentMail) the three ways a mail arrives: websocket, webhook, poll.
"""

import asyncio
import logging
from types import SimpleNamespace

import pytest

from praisonaiagents.bots import BotChannel, BotConfig, BotMessage, BotUser, MessageType

BOSS, ADMIN, STRANGER = "boss@corp.example", "admin@corp.example", "stranger@foreign.example"
INBOX = "bot@agentmail.to"


@pytest.fixture(autouse=True)
def _isolated_home(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))


class Session:
    def __init__(self, answer="the answer"):
        self.answer, self.calls = answer, []

    async def chat(self, agent, user_id, body, **kwargs):
        self.calls.append((agent, user_id, body, kwargs))
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def _wire(bot, answer="the answer"):
    bot._session = Session(answer)
    bot.sent = []

    async def send_message(**kwargs):
        bot.sent.append(kwargs)

    bot.send_message = send_message
    return bot


def _config(**kwargs):
    kwargs.setdefault("allowed_users", [BOSS, ADMIN])
    metadata = {}
    if "admin_users" in kwargs:  # admins run any command, others only those listed
        metadata = {"admin_users": kwargs.pop("admin_users"), "user_allowed_commands": ""}
    return BotConfig(token="x", metadata=metadata, **kwargs)


def _email_bot(**config):
    from praisonai_bot.bots.email import EmailBot

    return _wire(EmailBot(token="x", agent="AGENT", config=_config(**config), email_address=INBOX))


def _agentmail_bot(**config):
    from praisonai_bot.bots.agentmail import AgentMailBot

    return _wire(AgentMailBot(token="x", agent="AGENT", config=_config(**config), inbox_id=INBOX))


BOTS = pytest.mark.parametrize("factory", [_email_bot, _agentmail_bot], ids=["email", "agentmail"])


def _mail(sender=BOSS, subject="hi", body="body", display_name="The Boss"):
    # The two ids differ, to show which one each channel answers to.
    return BotMessage(
        message_id="object-id", content=body, message_type=MessageType.TEXT,
        sender=BotUser(user_id=sender, username=sender, display_name=display_name),
        channel=BotChannel(channel_id=sender, name=sender, channel_type="dm"),
        thread_id="thread-1",
        metadata={"subject": subject, "message_id": "metadata-id"},
    )


def _reply_id(factory):
    return "object-id" if factory is _email_bot else "metadata-id"


def _answer(factory, subject, body, to=BOSS):
    return {
        "channel_id": to,
        "content": {"subject": subject, "body": body},
        "reply_to": _reply_id(factory),
        "thread_id": "thread-1",
    }


def _run(bot, message):
    asyncio.run(bot._handle_message(message))


@BOTS
@pytest.mark.parametrize("subject, reply_subject", [
    ("hi", "Re: hi"), ("", "Re: Your message"), (None, "Re: Your message"),
])
def test_allowed_sender_is_answered(factory, subject, reply_subject, request):
    if factory is _email_bot and subject is None:
        request.applymarker(pytest.mark.xfail(strict=True, reason="only AgentMail takes a null subject"))
    bot = factory()
    _run(bot, _mail(subject=subject))
    assert bot._session.calls == [("AGENT", BOSS, "body", {
        "chat_id": BOSS, "chat_type": "dm", "user_name": "The Boss",
        "message_id": "object-id", "account": "default",
    })]
    assert bot.sent == [_answer(factory, reply_subject, "the answer")]


@BOTS
def test_sender_without_a_display_name(factory, request):
    if factory is _agentmail_bot:
        request.applymarker(pytest.mark.xfail(strict=True, reason="AgentMail passes the null name on"))
    bot = factory()
    _run(bot, _mail(display_name=None))
    assert bot._session.calls[0][3]["user_name"] == ""


def test_only_the_imap_body_loses_its_subject_line():
    full = "Subject: hi\n\nfirst\n\nsecond"
    for factory, seen in [(_email_bot, "first\n\nsecond"), (_agentmail_bot, full)]:
        bot = factory()
        _run(bot, _mail(body=full))
        assert bot._session.calls[0][2] == seen
        assert bot.sent == [_answer(factory, "Re: hi", "the answer")]


def _watch(bot):
    """Register a command and a message handler, and record what runs."""
    ran = []
    bot.on_command("status")(_async_note(ran, "command"))
    bot.on_message(lambda message: ran.append("handler"))
    return ran


def _async_note(ran, label):
    async def note(message):
        ran.append(label)

    return note


@BOTS
@pytest.mark.parametrize("policy", ["deny", "pair"])
@pytest.mark.parametrize("subject", ["hi", "/status"])
def test_unknown_sender_reaches_nothing(factory, policy, subject, caplog):
    bot = factory(unknown_user_policy=policy, admin_users=ADMIN)
    ran = _watch(bot)
    with caplog.at_level(logging.WARNING):
        _run(bot, _mail(sender=STRANGER, subject=subject))
    assert ran == [] and bot._session.calls == [] and bot.sent == []
    module = type(bot).__module__
    assert (module, logging.WARNING, f"Dropped email from {STRANGER}: sender not allowed") in caplog.record_tuples


@BOTS
def test_unknown_sender_policy_allow(factory):
    bot = factory(unknown_user_policy="allow")
    _run(bot, _mail(sender=STRANGER))
    assert bot.sent == [_answer(factory, "Re: hi", "the answer", to=STRANGER)]


@BOTS
def test_hook_drops_a_message_before_the_sender_check(factory, caplog):
    bot = factory()
    ran = _watch(bot)

    async def drop(message):
        return {"drop": True}

    bot.afire_message_received = drop
    with caplog.at_level(logging.WARNING):
        _run(bot, _mail(sender=STRANGER, subject="/status"))
        _run(bot, _mail(subject="/status"))
    assert ran == [] and bot._session.calls == [] and bot.sent == []
    assert "sender not allowed" not in caplog.text


@BOTS
@pytest.mark.parametrize("subject", ["/status", "/STATUS now please"])
def test_command_in_the_subject(factory, subject):
    bot = factory()
    ran = _watch(bot)
    _run(bot, _mail(subject=subject))
    assert ran == ["command"] and bot._session.calls == [] and bot.sent == []


@BOTS
def test_denied_command(factory):
    bot = factory(admin_users=ADMIN)
    ran = _watch(bot)
    _run(bot, _mail(subject="/status"))
    assert ran == [] and bot._session.calls == []
    assert bot.sent == [_answer(factory, "Re: /status", "\u26d4 You are not permitted to run /status")]


@BOTS
@pytest.mark.parametrize("subject", ["/unknown", "/", "/   "])
def test_unknown_command_is_an_ordinary_mail(factory, subject):
    bot = factory()
    ran = _watch(bot)
    _run(bot, _mail(subject=subject))
    assert ran == ["handler"]
    assert bot.sent == [_answer(factory, f"Re: {subject}", "the answer")]


@BOTS
def test_command_handler_that_raises(factory, caplog):
    bot = factory()
    ran = _watch(bot)

    async def broken(message):
        raise RuntimeError("boom")

    bot.on_command("status")(broken)
    _run(bot, _mail(subject="/status"))
    assert ran == [] and bot._session.calls == [] and bot.sent == []
    assert (type(bot).__module__, logging.ERROR, "Command handler error: boom") in caplog.record_tuples


@BOTS
def test_message_handlers(factory, caplog):
    bot = factory()
    ran = []

    def broken(message):
        raise RuntimeError("boom")

    bot.on_message(broken)
    bot.on_message(lambda message: ran.append("sync"))
    bot.on_message(_async_note(ran, "async"))
    _run(bot, _mail())
    assert ran == ["sync", "async"] and len(bot.sent) == 1
    assert (type(bot).__module__, logging.ERROR, "Message handler error: boom") in caplog.record_tuples


@BOTS
@pytest.mark.parametrize("answer", [None, ""])
def test_agent_returns_nothing(factory, answer):
    bot = factory()
    bot._session = Session(answer)
    _run(bot, _mail())
    assert len(bot._session.calls) == 1 and bot.sent == []


@BOTS
def test_agent_that_raises(factory, caplog):
    bot = factory()
    bot._session = Session(RuntimeError("boom"))
    _run(bot, _mail())
    assert bot.sent == []
    assert (type(bot).__module__, logging.ERROR, "Agent processing error: boom") in caplog.record_tuples


# ── AgentMail: websocket, webhook and poll ──────────────────────────────────

PATHS = ["websocket", "webhook", "poll"]


def _fields(**changes):
    fields = {
        "message_id": "m1", "from_": f"The Boss <{BOSS}>", "headers": {"X-Other": "1"},
        "subject": "hi", "text": "body", "extracted_text": None,
        "thread_id": "t1", "in_reply_to": "m0",
    }
    fields.update(changes)
    return {name: value for name, value in fields.items() if value is not _MISSING}


_MISSING = object()


def _deliver(bot, path, fields):
    if path == "websocket":
        asyncio.run(bot._handle_ws_event(SimpleNamespace(**fields)))
    elif path == "webhook":
        data = {("from" if name == "from_" else name): value for name, value in fields.items()}
        asyncio.run(bot._process_webhook_payload({"type": "message.received", "data": data}))
    else:
        page = SimpleNamespace(messages=[SimpleNamespace(**fields)])
        bot._client = SimpleNamespace(
            inboxes=SimpleNamespace(messages=SimpleNamespace(list=lambda inbox_id: page))
        )
        asyncio.run(bot._check_new_messages())


def _received(path, fields, **config):
    """The BotMessages that one path hands to ``_handle_message``."""
    bot = _agentmail_bot(**config)
    messages = []

    async def handle(message):
        messages.append(message)

    bot._handle_message = handle
    _deliver(bot, path, fields)
    return messages


def _plain(message):
    data = message.to_dict()
    data.pop("timestamp", None)
    data["metadata"] = {k: v for k, v in data["metadata"].items() if k != "source"}
    return data


def test_the_three_paths_build_the_same_message():
    built = {path: _received(path, _fields()) for path in PATHS}
    assert [len(messages) for messages in built.values()] == [1, 1, 1]
    websocket, webhook, poll = (built[path][0] for path in PATHS)
    assert _plain(websocket) == _plain(webhook) == _plain(poll)
    assert websocket.metadata["source"] == "websocket"
    assert webhook.metadata["source"] == "webhook"
    assert "source" not in poll.metadata
    assert poll.content == "body" and poll.thread_id == "t1"
    assert poll.sender.user_id == BOSS and poll.sender.display_name == "boss"
    assert poll.channel.channel_id == INBOX and poll.channel.name == INBOX
    assert _plain(poll)["metadata"] == {"subject": "hi", "message_id": "m1", "in_reply_to": "m0"}


@pytest.mark.parametrize("path", PATHS)
def test_extracted_text_wins(path):
    assert _received(path, _fields(extracted_text="new part"))[0].content == "new part"


@pytest.mark.parametrize("value", [_MISSING, None], ids=["missing", "null"])
@pytest.mark.parametrize("path", PATHS)
def test_absent_fields(path, value):
    fields = _fields(subject=value, text=value, extracted_text=value, headers=value,
                     thread_id=value, in_reply_to=value)
    (message,) = _received(path, fields)
    assert message.content == "" and message.thread_id is None
    # A field that is missing gives "", one that is null stays None.
    expected = "" if value is _MISSING else None
    assert message.metadata["subject"] == expected
    assert message.metadata["in_reply_to"] == expected


@pytest.mark.parametrize("path", PATHS)
def test_same_id_twice(path):
    bot = _agentmail_bot()
    _deliver(bot, path, _fields())
    _deliver(bot, path, _fields())
    assert len(bot.sent) == 1


@pytest.mark.parametrize("changes", [
    {"headers": {"Auto-Submitted": "auto-replied"}}, {"from_": "noreply@corp.example"},
], ids=["auto-reply", "blocked-sender"])
@pytest.mark.parametrize("path", PATHS)
def test_skipped_mail_is_looked_at_once(path, changes):
    bot = _agentmail_bot(unknown_user_policy="allow")
    _deliver(bot, path, _fields(**changes))
    assert bot._session.calls == [] and bot.sent == []
    assert "m1" in bot._processed_ids


@pytest.mark.parametrize("subject", ["hi", "/status"])
@pytest.mark.parametrize("sender", [STRANGER, f"{BOSS} <{STRANGER}>", "", None])
@pytest.mark.parametrize("path", PATHS)
def test_unlisted_sender_is_dropped_on_every_path(path, sender, subject):
    bot = _agentmail_bot(admin_users=ADMIN)
    ran = _watch(bot)
    _deliver(bot, path, _fields(from_=sender, subject=subject))
    assert ran == [] and bot._session.calls == [] and bot.sent == []


def test_webhook_sender_under_either_name():
    bot = _agentmail_bot()
    asyncio.run(bot._process_webhook_payload(
        {"data": {"message_id": "m2", "from": "", "from_": BOSS, "subject": "hi", "text": "body"}}
    ))
    assert [call[1] for call in bot._session.calls] == [BOSS]
