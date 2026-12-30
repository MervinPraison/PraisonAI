"""A Telegram channel of the gateway answers every command, and takes photos and files."""

import asyncio
import itertools
import json
import time

import pytest

pytest.importorskip("telegram")

from telegram.ext import Application  # noqa: E402
from telegram.request import BaseRequest  # noqa: E402

from praisonaiagents import Agent  # noqa: E402

from praisonai_bot.bots._album import AlbumCoalescer  # noqa: E402
from praisonai_bot.bots.telegram import TelegramBot  # noqa: E402
from praisonai_bot.gateway.server import WebSocketGateway  # noqa: E402

ids = itertools.count(100)
PHOTO = [{"file_id": "f", "file_unique_id": "u", "width": 1, "height": 1}]


class FakeTelegram(BaseRequest):
    """Answers the Bot API calls of python-telegram-bot without a network."""

    def __init__(self):
        self.updates, self.sent, self.menu = asyncio.Queue(), [], []

    async def initialize(self):
        pass

    async def shutdown(self):
        pass

    @property
    def read_timeout(self):
        return 1

    async def do_request(self, url, method, request_data=None, **kwargs):
        call, data = url.rsplit("/", 1)[1], (request_data.parameters if request_data else {})
        result = True
        if call == "getMe":
            result = {"id": 1, "is_bot": True, "first_name": "b", "username": "b"}
        elif call == "setMyCommands":
            self.menu = [entry["command"] for entry in data["commands"]]
        elif call == "getUpdates":
            result = []
            try:
                result.append(await asyncio.wait_for(self.updates.get(), 0.05))
            except asyncio.TimeoutError:
                pass
            while not self.updates.empty():
                result.append(self.updates.get_nowait())
        elif call in ("sendMessage", "editMessageText"):
            self.sent.append(data.get("text"))
            result = {"message_id": next(ids), "date": 1, "text": "x",
                      "chat": {"id": 7, "type": "private"}}
        return 200, json.dumps({"ok": True, "result": result}).encode()

    def say(self, text="", chat_type="private", user=7, **extra):
        chat = {"id": 7 if chat_type == "private" else -100, "type": chat_type, "title": "t"}
        message = {"message_id": next(ids), "date": 1893456000, "chat": chat,
                   "from": {"id": user, "is_bot": False, "first_name": "P"}, **extra}
        if text:
            message["text"] = text
        if text.startswith("/"):
            message["entities"] = [
                {"type": "bot_command", "offset": 0, "length": len(text.split()[0])}]
        self.updates.put_nowait({"update_id": next(ids), "message": message})


class SlowAgent(Agent):
    """Records its turns and answers after *seconds*, or at once when cancelled."""

    def chat(self, prompt, cancel_token=None, **kwargs):
        self.turns.append((prompt, kwargs.get("attachments")))
        self.chat_history.append({"role": "user", "content": prompt})
        end = time.monotonic() + self.seconds
        while time.monotonic() < end:
            time.sleep(0.02)
            if cancel_token is not None and cancel_token.is_set():
                return "stopped"
        return f"answer from {self.name}"

    def clone_for_channel(self):
        return self


async def _until(check, seconds=5.0):
    end = time.monotonic() + seconds
    while not check():
        assert time.monotonic() < end, "timed out"
        await asyncio.sleep(0.01)


@pytest.fixture
def run(monkeypatch, tmp_path):
    """Run *scenario(telegram, bot, agents)* against a Telegram channel of a gateway."""
    for name in ("PRAISONAI_HOME", "HOME"):
        monkeypatch.setenv(name, str(tmp_path))
    monkeypatch.chdir(tmp_path)

    def _run(scenario, seconds=0.0, routes=None, **channel):
        async def main():
            telegram = FakeTelegram()
            builder = Application.builder
            monkeypatch.setattr(Application, "builder", staticmethod(
                lambda: builder().request(telegram).get_updates_request(telegram)))
            config = WebSocketGateway.load_gateway_config({
                "agents": {"a": {"instructions": "hi"}, "b": {"instructions": "hi"}},
                "channels": {"telegram": {
                    "token": "1:a", "routes": routes or {"default": "a"},
                    "unknown_user_policy": "allow", "group_policy": "respond_all",
                    "streaming": {"mode": "off"}, **channel}}})
            gateway = WebSocketGateway()
            for name in ("a", "b"):
                agent = gateway._agents[name] = SlowAgent(name=name, instructions="hi")
                agent.seconds, agent.turns = seconds, []
            gateway._is_running = True
            await gateway.start_channels(config["channels"])
            bot = gateway._channel_bots["telegram"]
            await _until(lambda: bot.is_running)
            try:
                await scenario(telegram, bot, gateway._agents)
            finally:
                await gateway.stop_channels()

        asyncio.run(main())

    return _run


@pytest.mark.parametrize("command", [
    "status", "new", "help", "stop", "whoami", "model", "usage", "compress", "recap",
    "queue", "learn", "undo", "sessions", "resume", "retry", "reasoning", "tasks",
    "automations", "blueprint",
])
def test_every_command_gets_an_answer(run, command):
    async def scenario(telegram, bot, agents):
        telegram.say(f"/{command}")
        await _until(lambda: telegram.sent)
        assert "not permitted" not in telegram.sent[0]

    run(scenario)


def test_the_command_menu_is_published(run):
    async def scenario(telegram, bot, agents):
        await _until(lambda: {"stop", "model", "undo"} <= set(telegram.menu))

    run(scenario)


def test_a_command_is_refused_without_permission(run):
    async def scenario(telegram, bot, agents):
        for command in ("stop", "model", "undo", "retry"):
            telegram.sent.clear()
            telegram.say(f"/{command}", user=8)
            await _until(lambda: telegram.sent)
            assert telegram.sent == [f"⛔ You are not permitted to run /{command}"]

    run(scenario, admin_users=["7"], user_allowed_commands=["status"])


def test_a_dropped_user_gets_no_command(run):
    async def scenario(telegram, bot, agents):
        telegram.say("/stop", user=8)
        telegram.say("/whoami", user=7)
        await _until(lambda: telegram.sent)
        await asyncio.sleep(0.2)
        assert len(telegram.sent) == 1

    run(scenario, allowed_users=["7"], unknown_user_policy="deny")


@pytest.mark.parametrize("chat_type, session_scope", [
    ("private", "per_user"), ("group", "per_user"), ("group", "per_chat"),
])
def test_stop_ends_the_running_turn(run, chat_type, session_scope):
    async def scenario(telegram, bot, agents):
        telegram.say("long job", chat_type)
        await _until(lambda: agents["a"].turns)
        await asyncio.sleep(0.1)
        telegram.say("/stop", chat_type)
        await _until(lambda: len(telegram.sent) == 2, 3)
        assert "cancelled" in telegram.sent[0]
        assert "stopped" in telegram.sent[1]

    run(scenario, seconds=5, session_scope=session_scope)


def test_stop_does_not_end_the_turn_of_another_person(run):
    async def scenario(telegram, bot, agents):
        telegram.say("long job", "group", user=7)
        await _until(lambda: agents["a"].turns)
        telegram.say("/stop", "group", user=8)
        await _until(lambda: len(telegram.sent) == 2, 3)
        assert "No active task" in telegram.sent[0]
        assert "answer from a" in telegram.sent[1]

    run(scenario, seconds=1, session_scope="per_chat")


def test_a_photo_and_its_question_go_to_the_routed_agent(run, monkeypatch):
    async def slow_download(self, update):
        if not update.message.photo:
            return []
        await asyncio.sleep(0.3)
        return ["/tmp/photo.jpg"]

    monkeypatch.setattr(TelegramBot, "_cache_inbound_telegram_media", slow_download)

    async def scenario(telegram, bot, agents):
        telegram.say(photo=PHOTO, caption="look at this", chat_type="group")
        telegram.say("what is it?", "group")
        await _until(lambda: len(telegram.sent) == 2)
        assert not agents["a"].turns
        (first, files), (second, none) = agents["b"].turns
        assert "look at this" in first and files == ["/tmp/photo.jpg"]
        assert "what is it?" in second and not none

    run(scenario, routes={"default": "a", "group": "b"})


def test_an_album_is_one_turn(run, monkeypatch):
    async def download(self, update):
        return [f"/tmp/{update.message.message_id}.jpg"]

    monkeypatch.setattr(TelegramBot, "_cache_inbound_telegram_media", download)

    async def scenario(telegram, bot, agents):
        bot._album = AlbumCoalescer(window_ms=300)
        telegram.say(photo=PHOTO, caption="these two", media_group_id="g")
        telegram.say(photo=PHOTO, media_group_id="g")
        await _until(lambda: telegram.sent, 10)
        await asyncio.sleep(0.2)
        [(prompt, files)] = agents["a"].turns
        assert "these two" in prompt and len(files) == 2

    run(scenario)


def test_a_custom_command_and_retry_use_the_routed_agent(run, monkeypatch):
    monkeypatch.setattr(
        TelegramBot, "render_custom_command",
        lambda self, command, arguments: f"Review {arguments}" if command == "review" else None)

    async def scenario(telegram, bot, agents):
        telegram.say("/review the code", "group")
        await _until(lambda: telegram.sent)
        telegram.say("/retry", "group")
        await _until(lambda: len(telegram.sent) == 3)
        assert not agents["a"].turns
        assert [prompt for prompt, _ in agents["b"].turns] == ["Review the code"] * 2

    run(scenario, routes={"default": "a", "group": "b"})
