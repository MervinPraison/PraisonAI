"""A gateway that is killed while it sends a chat answer sends the rest after its restart.

Each case runs the real handler of an adapter in a process that ends inside one
call to the platform. ``_replay_outbound_dlq`` then sends what is still stored.
"""
import asyncio
import json
import os
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from praisonaiagents import Agent
from praisonaiagents.bots import BotConfig

ANSWER = "a" * 3500 + "\n\n" + "b" * 3500 + "\n\n" + "c" * 3500  # three parts or more
SHORT = "the answer"
CONFIG = dict(allowed_users=["7"], typing_indicator=False, ack_emoji="")


class EchoAgent(Agent):
    answer = SHORT

    def chat(self, prompt, **kwargs):
        return self.answer

    async def astart(self, prompt, **kwargs):
        return self.answer

    def clone_for_channel(self):
        return self


class Platform:
    """Prints each text that the platform takes, and ends the process in place of number ``last``."""

    def __init__(self, last):
        self.last = last

    def take(self, text):
        if text.startswith("\U0001f914"):  # the placeholder of a streamed answer
            return
        if not self.last:
            os._exit(9)
        self.last -= 1
        print(json.dumps(text), flush=True)


class App:
    """Stands for the Slack app and the Discord client: keeps the handlers."""

    def __init__(self, platform):
        self.handlers = {}
        self.platform = platform
        self.user = SimpleNamespace(id=1, mentioned_in=lambda _m: False)
        self.start = AsyncMock()
        self.id = 5
        self.name = "c"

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

    # Slack
    async def auth_test(self):
        return {"user_id": "UBOT", "user": "bot"}

    async def chat_postMessage(self, text="", **_):
        self.platform.take(text)
        return {"ts": "9"}

    async def chat_update(self, text="", **_):
        self.platform.take(text)

    # Discord, where this is the channel and the message too
    def get_channel(self, _id):
        return self

    async def fetch_message(self, _id):
        return self

    async def send(self, text, **_):
        self.platform.take(text)
        return self

    async def edit(self, content):
        self.platform.take(content)


def bot_for(kind, token, **config):
    """The adapter of *kind*; config and agent as in a gateway."""
    if kind == "slack":
        from praisonai_bot.bots.slack import SlackBot as Bot
    elif kind == "discord":
        from praisonai_bot.bots.discord import DiscordBot as Bot
    else:
        from praisonai_bot.bots.telegram import TelegramBot as Bot
    return Bot(token=token, agent=EchoAgent(instructions="hi"), config=BotConfig(token=token, **CONFIG, **config))


async def slack(platform, text, config):
    app = App(platform)
    for name in ("slack_bolt", "slack_bolt.adapter", "slack_bolt.adapter.socket_mode",
                 "slack_bolt.adapter.socket_mode.async_handler", "slack_sdk", "slack_sdk.web"):
        sys.modules[name] = MagicMock()
    sys.modules["slack_bolt.async_app"] = SimpleNamespace(AsyncApp=app)
    sys.modules["slack_sdk.web.async_client"] = SimpleNamespace(AsyncWebClient=app)
    bot = bot_for("slack", TOKENS["slack"], **config)
    await bot.start()
    mention = text.startswith("<@")
    await app.handlers["app_mention" if mention else "message"]({
        "user": "7", "channel": "5", "channel_type": "im", "ts": "100.1", "text": text,
    }, app.chat_postMessage)


async def discord(platform, text, config):
    app = App(platform)
    sys.modules["discord"] = MagicMock()
    sys.modules["discord.ext"] = SimpleNamespace(commands=SimpleNamespace(Bot=app))
    bot = bot_for("discord", TOKENS["discord"], **config)
    await bot.start()
    await app.handlers["on_message"](SimpleNamespace(
        id=100, content=text, attachments=[], guild=None, reference=None,
        author=SimpleNamespace(id=7, name="p", display_name="P", bot=False),
        channel=app, created_at=None, mentions=[], reply=app.send,
        to_reference=lambda **_: None, add_reaction=AsyncMock(), remove_reaction=AsyncMock()))


async def telegram(platform, text, config, gateway=False):
    from telegram.ext import Application
    from telegram.request import BaseRequest

    message = {"message_id": 17, "date": 1893456000, "text": text, "chat": {"id": 7, "type": "private"},
               "from": {"id": 7, "is_bot": False, "first_name": "P"}}

    class Network(BaseRequest):
        read_timeout = 1
        updates = [{"update_id": 5, "message": message}]

        async def initialize(self):
            pass

        async def shutdown(self):
            pass

        async def do_request(self, url, method, request_data=None, **kwargs):
            call, result = url.rsplit("/", 1)[1], True
            if call == "getMe":
                result = {"id": 1, "is_bot": True, "first_name": "b", "username": "b"}
            elif call == "getUpdates":
                await asyncio.sleep(0.05)
                result, self.updates = self.updates, []
            elif call in ("sendMessage", "editMessageText"):
                platform.take(request_data.parameters["text"])
                result = {"message_id": 18, "date": 1, "text": "x", "chat": {"id": 7, "type": "private"}}
            return 200, json.dumps({"ok": True, "result": result}).encode()

    builder, network = Application.builder, Network()
    Application.builder = staticmethod(lambda: builder().request(network).get_updates_request(network))
    if gateway:
        from praisonai_bot.gateway.server import WebSocketGateway

        server = WebSocketGateway()
        server._agents["a"] = EchoAgent(instructions="hi")
        server._is_running = True
        await server.start_channels({"telegram": {
            "token": TOKENS["telegram"], "routes": {"default": "a"}, "allowed_users": ["7"],
            "streaming": {"mode": "draft" if config else "off"}}})
        await asyncio.sleep(60)
    await bot_for("telegram", TOKENS["telegram"], polling_interval=0.0, **config).start()


TOKENS = {"slack": "xoxb-1-2-secret", "discord": "MQ.a.b", "telegram": "1:a"}
STREAM = {"streaming": True}


def main():
    kind, text, config, last, answer = json.loads(sys.argv[1])
    EchoAgent.answer = answer
    run = {"slack": slack, "discord": discord, "telegram": telegram,
           "gateway": lambda *args: telegram(*args, gateway=True)}[kind]
    asyncio.run(asyncio.wait_for(run(Platform(last), text, config), 30))


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    for name in ("PRAISONAI_HOME", "HOME"):
        monkeypatch.setenv(name, str(tmp_path))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(path for path in sys.path if path))
    monkeypatch.chdir(tmp_path)


def kill_during_send(kind, text="hello", config=None, last=0, answer=SHORT):
    """Run one turn in a process that ends in send number ``last``; return what was sent before."""
    process = subprocess.run(
        [sys.executable, __file__, json.dumps([kind, text, config or {}, last, answer])],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=60,
    )
    assert process.returncode == 9, process.stderr[-2000:]
    return [json.loads(line) for line in process.stdout.splitlines() if line.startswith('"')]


def restart(kind, token=None):
    """Start the channel again; return what it sends."""
    from praisonai_bot.gateway.server import WebSocketGateway

    kind = "telegram" if kind == "gateway" else kind
    bot = bot_for(kind, token or TOKENS[kind])
    bot.send_message = AsyncMock()
    asyncio.run(WebSocketGateway._replay_outbound_dlq(bot))
    return [call.args[1] for call in bot.send_message.await_args_list]


CASES = [
    ("slack", "hello", {}), ("slack", "<@UBOT> hello", {}), ("slack", "hello", STREAM),
    ("discord", "hello", {}), ("discord", "hello", STREAM),
    ("telegram", "hello", {}), ("telegram", "hello", STREAM),
    ("gateway", "hello", {}), ("gateway", "hello", STREAM),
]


@pytest.mark.parametrize("kind, text, config", CASES)
def test_the_answer_arrives_once_after_the_restart(kind, text, config):
    if kind in ("telegram", "gateway"):
        pytest.importorskip("telegram")
    assert kill_during_send(kind, text, config) == []
    [answer] = restart(kind)
    assert "may be a duplicate" in answer and answer.endswith(SHORT)
    assert restart(kind) == []


@pytest.mark.parametrize("kind, text, config", [
    case for case in CASES if case != ("slack", "hello", STREAM)  # Slack edits up to 40000 characters
])
def test_the_later_parts_of_a_long_answer_arrive(kind, text, config):
    if kind in ("telegram", "gateway"):
        pytest.importorskip("telegram")
    sent = kill_during_send(kind, text, config, last=1, answer=ANSWER)
    parts = sent + [part.rpartition("duplicate.\n\n")[2] for part in restart(kind)]
    assert len(sent) == 1 and "".join("".join(parts).split()) == "".join(ANSWER.split())


@pytest.mark.parametrize("kind, other", [("slack", "xoxb-1-3-secret"), ("discord", "Mg.a.b")])
def test_another_bot_of_the_platform_leaves_the_answer_alone(kind, other):
    kill_during_send(kind)
    assert restart(kind, other) == []
    assert len(restart(kind)) == 1


async def test_a_part_that_fails_keeps_the_later_ones(tmp_path):
    from praisonai_bot.bots._dlq import OutboundDLQ
    from praisonai_bot.bots._resilience import deliver_with_retry, stored_parts

    store = OutboundDLQ(tmp_path / "outbound.sqlite")
    send = AsyncMock(side_effect=[None, ValueError("refused")])
    with pytest.raises(ValueError):
        async with stored_parts(store, "slack", ["one", "two", "three"], channel_id="5"):
            for part in ("one", "two", "three"):
                await deliver_with_retry(send, platform="slack", parked_store=store, reply_data={
                    "channel_id": "5", "reply_text": part})
    kept = {entry.reply_text: entry.error for entry in store.list()}
    assert kept == {"two": "ValueError: refused", "three": "an earlier part was not sent"}


async def test_a_long_wait_keeps_all_parts_with_their_sender(tmp_path, monkeypatch):
    from praisonai_bot.bots import _resilience
    from praisonai_bot.bots._dlq import OutboundDLQ

    store = OutboundDLQ(tmp_path / "outbound.sqlite")
    limited = ConnectionError("429 rate limit")
    limited.retry_after = 3600
    send = AsyncMock(side_effect=[limited, None])
    until = []

    async def sleep(_seconds):
        with store._connect() as db:
            until.extend(row[0] - time.time() for row in db.execute("SELECT owner_until FROM outbound_entries"))

    monkeypatch.setattr(_resilience.asyncio, "sleep", sleep)
    async with _resilience.stored_parts(store, "slack", ["one", "two"], channel_id="5"):
        await _resilience.deliver_with_retry(send, platform="slack", parked_store=store, reply_data={
            "channel_id": "5", "reply_text": "one"})
    assert len(until) == 2 and min(until) > 3600


if __name__ == "__main__":
    main()
