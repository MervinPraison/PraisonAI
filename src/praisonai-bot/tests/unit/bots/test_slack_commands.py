"""Slack commands: registered slash commands, and built-in ones in a mention."""

import asyncio
import inspect
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from praisonaiagents.bots import BotConfig

from praisonai_bot.bots._commands import CommandAccessPolicy
from praisonai_bot.bots.slack import SlackBot


def _start(monkeypatch, handlers=None, **settings):
    monkeypatch.setenv("PRAISONAI_HOME", tempfile.mkdtemp())  # no session or pairing store of this machine
    """Start a SlackBot on a stand-in for slack_bolt. Returns the bot and its listeners."""
    listeners = {}

    class App:
        def __init__(self, **kwargs):
            pass

        def event(self, name):
            return lambda listener: listeners.setdefault(name, listener)

        command = event

        def action(self, pattern):
            return lambda listener: listener

    client = MagicMock()
    client.auth_test = AsyncMock(return_value={"user_id": "UBOT", "user": "bot"})
    handler = SimpleNamespace(AsyncSocketModeHandler=MagicMock())
    for name, module in {
        "slack_bolt": MagicMock(),
        "slack_bolt.async_app": SimpleNamespace(AsyncApp=App),
        "slack_bolt.adapter": MagicMock(),
        "slack_bolt.adapter.socket_mode": MagicMock(),
        "slack_bolt.adapter.socket_mode.async_handler": handler,
        "slack_sdk": MagicMock(),
        "slack_sdk.web": MagicMock(),
        "slack_sdk.web.async_client": SimpleNamespace(AsyncWebClient=lambda **kwargs: client),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)

    config = BotConfig(token="t", **{"allowed_users": ["U1"], **settings})
    bot = SlackBot(token="t", agent=MagicMock(), config=config)
    for name, function in (handlers or {}).items():
        bot.on_command(name)(function)
    asyncio.run(bot.start())
    bot._session = MagicMock()
    bot._session.chat = AsyncMock(return_value="answer")
    bot._maybe_stream_reply = AsyncMock(return_value=None)
    bot._send_response_with_media = AsyncMock()
    bot._format_status = lambda: "all fine"
    return bot, listeners


def _run_command(listener, name="report", **payload):
    """Call a listener as Slack Bolt does: by argument name, None for unknown names."""
    respond = AsyncMock()
    body = {"command": f"/{name}", "text": "today", "user_id": "U1", "channel_id": "C1", **payload}
    known = {"ack": AsyncMock(), "respond": respond, "command": body, "body": body, "payload": body}
    asyncio.run(listener(**{arg: known.get(arg) for arg in inspect.signature(listener).parameters}))
    return [call.args[0] for call in respond.await_args_list]


def test_each_registered_command_reaches_its_own_handler(monkeypatch):
    calls = []

    async def report(message):
        calls.append(("report", message.content, message.channel.channel_id))

    def deploy(message):
        calls.append(("deploy", message.content, message.sender.user_id))

    _, listeners = _start(monkeypatch, {"report": report, "deploy": deploy})
    assert _run_command(listeners["/report"]) == []
    assert _run_command(listeners["/deploy"], "deploy", text="prod") == []
    assert calls == [("report", "today", "C1"), ("deploy", "prod", "U1")]


def test_registered_command_refuses_unknown_and_unprivileged_users(monkeypatch):
    calls = []
    bot, listeners = _start(monkeypatch, {"report": calls.append}, allowed_users=["U1", "U2"])
    bot._command_policy = CommandAccessPolicy(admin_users={"U1"}, user_allowed_commands={"help"})
    assert _run_command(listeners["/report"], user_id="U9") == ["⛔ You are not permitted to use this bot"]
    assert _run_command(listeners["/report"], user_id="U2") == ["⛔ You are not permitted to run /report"]
    assert calls == []


def _event(text, **changes):
    return {"user": "U1", "channel": "C1", "channel_type": "channel", "ts": "1.0", "text": text, **changes}


def _send(listeners, event, *names):
    say = AsyncMock()
    for name in names:
        asyncio.run(listeners[name](dict(event), say))
    return [call.kwargs["text"] for call in say.await_args_list]


@pytest.mark.parametrize("policy", ["mention_only", "command_only", "respond_all", "observe"])
@pytest.mark.parametrize("order", [("message", "app_mention"), ("app_mention", "message"), ("app_mention",)])
@pytest.mark.parametrize("text", ["<@UBOT> /status", "<@UBOT> /status please", "<@UBOT> /STATUS"])
def test_command_in_a_mention_is_answered_once(monkeypatch, policy, order, text):
    bot, listeners = _start(monkeypatch, group_policy=policy)
    assert _send(listeners, _event(text), *order) == ["all fine"]
    bot._session.chat.assert_not_awaited()


def test_command_argument_in_a_mention(monkeypatch):
    bot, listeners = _start(monkeypatch)
    seen = []
    monkeypatch.setattr(
        "praisonai_bot.bots.slack.handle_queue_command",
        lambda session, user, text, **_kw: seen.append((user, text)) or "queued",
    )
    assert _send(listeners, _event("<@UBOT> /queue call Ada"), "app_mention") == ["queued"]
    assert seen == [("U1", "call Ada")]


def test_mentioned_command_checks_the_sender(monkeypatch):
    bot, listeners = _start(monkeypatch, allowed_users=["U1", "U2"])
    bot._command_policy = CommandAccessPolicy(admin_users={"U1"}, user_allowed_commands={"help"})
    both = ("message", "app_mention")
    assert _send(listeners, _event("<@UBOT> /status", user="U9"), *both) == []
    refused = _send(listeners, _event("<@UBOT> /status", user="U2", ts="2.0"), *both)
    assert refused == ["⛔ You are not permitted to run /status"]
    bot._session.chat.assert_not_awaited()


def test_unknown_command_in_a_mention_goes_to_the_agent(monkeypatch):
    bot, listeners = _start(monkeypatch)
    assert _send(listeners, _event("<@UBOT> /translate hello"), "app_mention") == []
    assert bot._session.chat.await_args.args[2] == "/translate hello"


def test_reply_to_a_mention_fires_the_sent_hook(monkeypatch):
    bot, listeners = _start(monkeypatch)
    bot.afire_message_sent = AsyncMock()
    _send(listeners, _event("<@UBOT> hello"), "app_mention")
    bot.afire_message_sent.assert_awaited_once_with("C1", "answer")


def test_a_built_in_command_acts_on_the_routed_agent(monkeypatch):
    bot, _ = _start(monkeypatch)
    order = []
    bot.route_turn = AsyncMock(side_effect=lambda message: order.append("route"))
    bot._format_status = lambda: order.append("status") or "all fine"
    assert asyncio.run(bot._run_text_command("/status", _event("/status"), AsyncMock(), MagicMock()))
    assert order == ["route", "status"]
