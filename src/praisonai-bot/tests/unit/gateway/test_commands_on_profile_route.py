"""Commands act on the history of the profile that a route gives to the chat."""

import asyncio
import threading

import pytest

from praisonaiagents.bots import BotChannel, BotConfig, BotMessage, BotUser
from praisonai_bot.bots._commands import handle_stop_command
from praisonai_bot.bots._protocol_mixin import MessageHookMixin
from praisonai_bot.bots._session import BotSessionManager
from praisonai_bot.gateway.server import WebSocketGateway


class _Agent:
    def __init__(self):
        self.chat_history, self.seen = [], []
        self.started, self.go = threading.Event(), threading.Event()
        self.go.set()

    def chat(self, prompt, cancel_token=None):
        self.seen.append([m["content"] for m in self.chat_history])
        self.started.set()
        self.go.wait(10)
        if cancel_token is not None and cancel_token.is_set():
            raise InterruptedError("stopped")
        self.chat_history = [*self.chat_history, {"role": "user", "content": prompt},
                             {"role": "assistant", "content": "answer"}]
        return "answer"


class _Bot(MessageHookMixin):
    """The order of a real adapter: checks, then commands, then handlers, then the turn."""

    platform = "slack"

    def __init__(self, session_attribute="_session"):
        self.config, self.replies, self._handlers = BotConfig(token="t"), [], []
        self.sessions = BotSessionManager(platform="slack")
        setattr(self, session_attribute, self.sessions)

    def on_message(self, handler):
        self._handlers.append(handler)
        return handler

    def set_agent(self, agent):
        self._agent = agent

    async def receive(self, text, chat):
        message = BotMessage(content=text, sender=BotUser(user_id="7"),
                             channel=BotChannel(channel_id=chat, channel_type="channel"))
        if (await self.afire_message_received(message))["drop"]:
            return
        if text == "/new":
            self.sessions.reset("7", chat_id=chat)
        elif text == "/stop":
            self.replies.append(handle_stop_command(self.sessions, "7"))
        elif text == "/retry":
            await self.sessions.chat(self._agent, "7", "again", chat_id=chat)
        else:
            for handler in self._handlers:
                await handler(message)
            await self.sessions.chat(self._agent, "7", text, chat_id=chat)


def _connect(bot):
    gateway, agent = WebSocketGateway(), _Agent()
    gateway._agents = {"support": agent}
    gateway._apply_channel_shell = lambda _name, routed: routed
    gateway._routing_rules["slack"] = {"default": "support"}
    gateway._routing_bindings["slack"] = gateway._parse_bindings([
        {"channel_id": "C-acme", "agent": "support", "profile": "acme"},
        {"channel_id": "C-globex", "agent": "support", "profile": "globex"},
    ])
    gateway._inject_routing_handler("slack", bot)
    return agent


def _run(bot, *messages):
    async def main():
        for text, chat in messages:  # a task for each message, as the platforms do
            await asyncio.create_task(bot.receive(text, chat))
    asyncio.run(main())


@pytest.mark.parametrize("session_attribute", ["_session", "_session_mgr"])
def test_new_clears_only_the_history_of_the_profile(session_attribute):
    bot = _Bot(session_attribute)
    agent = _connect(bot)
    _run(bot, ("one", "C-acme"), ("two", "C-globex"), ("three", "C-none"),
         ("/new", "C-acme"),
         ("four", "C-acme"), ("five", "C-globex"), ("six", "C-none"))
    assert agent.seen[3:] == [[], ["two", "answer"], ["three", "answer"]]


def test_new_finds_the_profile_when_a_hook_runs_on_a_thread():
    from praisonaiagents.hooks import HookEvent, HookRegistry, HookResult, HookRunner

    bot = _Bot()
    agent = _connect(bot)
    registry, threads = HookRegistry(), set()

    def hook(event):
        threads.add(threading.current_thread())
        return HookResult.allow()

    registry.register_function(HookEvent.MESSAGE_RECEIVED, hook, name="hook")
    agent._hook_runner = HookRunner(registry)
    bot.set_agent(agent)
    _run(bot, ("one", "C-acme"), ("two", "C-none"), ("/new", "C-acme"), ("three", "C-acme"), ("four", "C-none"))
    assert threading.main_thread() not in threads and threads
    assert agent.seen[2:] == [[], ["two", "answer"]]


def test_new_without_a_profile_leaves_the_profiles_alone():
    bot = _Bot()
    agent = _connect(bot)
    _run(bot, ("one", "C-acme"), ("two", "C-none"), ("/new", "C-none"), ("three", "C-acme"), ("four", "C-none"))
    assert agent.seen[2:] == [["one", "answer"], []]


def test_retry_uses_the_profile():
    bot = _Bot()
    agent = _connect(bot)
    _run(bot, ("one", "C-acme"), ("/retry", "C-acme"), ("two", "C-none"))
    assert agent.seen[1:] == [["one", "answer"], []]


def test_stop_finds_the_run_of_the_profile():
    bot = _Bot()
    agent = _connect(bot)
    agent.go.clear()

    async def main():
        turn = asyncio.create_task(bot.receive("one", "C-acme"))
        await asyncio.to_thread(agent.started.wait, 10)
        await asyncio.create_task(bot.receive("/stop", "C-acme"))
        agent.go.set()
        await asyncio.gather(turn, return_exceptions=True)

    asyncio.run(main())
    assert bot.replies == ["✅ Current task cancelled. Send a new message to start fresh."]


def test_messages_at_the_same_time_keep_their_own_profile():
    bot = _Bot()
    agent = _connect(bot)

    async def main():
        await asyncio.gather(*(bot.receive(chat, chat) for chat in ("C-acme", "C-globex", "C-none")))
        await asyncio.gather(*(bot.receive("next", chat) for chat in ("C-none", "C-acme", "C-globex")))

    asyncio.run(main())
    assert sorted(history[0] for history in agent.seen[3:]) == ["C-acme", "C-globex", "C-none"]


def test_a_telegram_topic_follows_the_rule_of_its_chat():
    from praisonai_bot.bots.telegram import TelegramBot

    bot = TelegramBot(token="123:abc", config=BotConfig(token="123:abc"))
    gateway = WebSocketGateway()
    gateway._routing_bindings["telegram"] = gateway._parse_bindings(
        [{"channel_id": "-42", "agent": "support", "profile": "acme"}])
    gateway._inject_routing_handler("telegram", bot)
    message = BotMessage(content="/new", sender=BotUser(user_id="7"), thread_id="9",
                         channel=BotChannel(channel_id="-42", channel_type="supergroup"))
    assert bot._profile_of(message) == "acme"
