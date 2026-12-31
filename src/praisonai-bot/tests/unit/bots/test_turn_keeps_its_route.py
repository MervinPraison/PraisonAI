"""A gateway turn runs with the route that was resolved for its own message.

Each test drives a real adapter behind the gateway's routing handler, with a
stand-in for the platform SDK. Two people write at the same moment, so one
message is routed while the other waits for its reaction or debounce window.
"""

from __future__ import annotations

import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from praisonaiagents.bots import BotConfig
from praisonaiagents.gateway import RouteBinding
from praisonaiagents.hooks import HookEvent, HookRegistry, HookRunner

from praisonai_bot.gateway import WebSocketGateway

ALICE, BOB = "11", "22"


@pytest.fixture(autouse=True)
def _own_home(monkeypatch, tmp_path):
    """Message ids are remembered on disk, so each test gets its own folder."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))


def search():  # pragma: no cover - never invoked
    return None


def execute_command():  # pragma: no cover - never invoked
    return None


class _Agent:
    def __init__(self, name):
        self.name = name
        self.chat_history = []
        self.tools = [search, execute_command]

    def chat(self, prompt, **_kwargs):
        tools = " and ".join(t.__name__ for t in self.tools)
        self.chat_history += [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": "ok"},
        ]
        return f"{self.name} answers {prompt} with {tools}"


def _bindings(agent_for_bob="main", profile="guests"):
    return [
        RouteBinding(agent="main", peer=ALICE, trust="untrusted", profile=profile),
        RouteBinding(agent=agent_for_bob, peer=BOB, trust="trusted"),
    ]


def _route(bot, bindings):
    gateway = WebSocketGateway()
    gateway._agents = {"main": _Agent("main"), "other": _Agent("other")}
    gateway._routing_rules["demo"] = {"default": "main"}
    gateway._routing_bindings["demo"] = bindings
    bot.set_agent(gateway._agents["main"])
    gateway._inject_routing_handler("demo", bot)
    return gateway


def _config(**kw):
    return BotConfig(token="t", allowed_users=[ALICE, BOB], typing_indicator=False, **kw)


class _Discord:
    """DiscordBot started against a stand-in client; ``send`` returns the reply."""

    def __init__(self, monkeypatch, **cfg):
        from praisonai_bot.bots.discord import DiscordBot

        self.handlers = {}
        client = MagicMock()
        client.user.id = 1
        client.user.mentioned_in = lambda _m: True
        client.start = AsyncMock()

        def event(fn):
            self.handlers[fn.__name__] = fn
            return fn

        client.event = event
        commands = SimpleNamespace(Bot=lambda **_k: client)
        discord = MagicMock()
        monkeypatch.setitem(sys.modules, "discord", discord)
        monkeypatch.setitem(sys.modules, "discord.ext", SimpleNamespace(commands=commands))
        monkeypatch.setitem(sys.modules, "discord.ext.commands", commands)
        self.bot = DiscordBot(token="t", config=_config(**cfg))
        self.sent = {}

        async def _reply(channel, content, reference=None):
            self.sent.setdefault(str(reference.author.id), []).append(content)

        self.bot._send_long_message = _reply

    async def start(self):
        await self.bot.start()

    async def send(self, user, text, ts, group=""):
        async def _react(*_a):
            await asyncio.sleep(0.01)

        async def _reply(content):
            self.sent.setdefault(user, []).append(content)

        author = SimpleNamespace(id=int(user), name=user, display_name=user, bot=False)
        await self.handlers["on_message"](
            SimpleNamespace(
                id=ts, author=author, guild=group or None, content=text, attachments=[],
                channel=SimpleNamespace(id=group or int(user) * 10, name="dm"), created_at=None,
                reference=None, add_reaction=_react, remove_reaction=_react, reply=_reply,
            )
        )


class _Slack:
    """SlackBot started against a stand-in ``slack_bolt``."""

    def __init__(self, monkeypatch, **cfg):
        from praisonai_bot.bots.slack import SlackBot

        self.handlers = handlers = {}
        self.sent = {}

        class _App:
            def __init__(self, *_a, **_k):
                pass

            def event(self, name):
                return lambda fn: handlers.setdefault(name, fn)

            def __getattr__(self, _name):
                return lambda *_a, **_k: (lambda fn: fn)

        client = MagicMock()
        client.auth_test = AsyncMock(return_value={"user_id": "UBOT", "user": "bot"})

        async def _react(**_kw):
            await asyncio.sleep(0.01)

        client.reactions_add = client.reactions_remove = _react
        for name, mod in {
            "slack_bolt": MagicMock(),
            "slack_bolt.async_app": SimpleNamespace(AsyncApp=_App),
            "slack_bolt.adapter": MagicMock(),
            "slack_bolt.adapter.socket_mode": MagicMock(),
            "slack_bolt.adapter.socket_mode.async_handler": MagicMock(),
            "slack_sdk": MagicMock(),
            "slack_sdk.web": MagicMock(),
            "slack_sdk.web.async_client": SimpleNamespace(AsyncWebClient=lambda **_k: client),
        }.items():
            monkeypatch.setitem(sys.modules, name, mod)
        self.bot = SlackBot(token="t", config=_config(**cfg))

    async def start(self):
        await self.bot.start()

    async def send(self, user, text, ts, group=""):
        async def _say(text="", **_kw):
            self.sent.setdefault(user, []).append(text)

        self.bot._send_response_with_media = (
            lambda channel, say, response, **_kw: say(text=response)
        )
        await self.handlers["message"](
            {"user": user, "channel": group or f"D{user}", "channel_type": "channel" if group else "im",
             "ts": str(ts), "text": text},
            _say,
        )


ADAPTERS = pytest.mark.parametrize("adapter", [_Discord, _Slack])
WAITS = pytest.mark.parametrize(
    "waits",
    [{"ack_emoji": "eyes", "ack_scope": "all"}, {"debounce_ms": 30}],
    ids=["reaction", "debounce"],
)


async def _both(chat):
    """Alice and Bob write at the same moment."""
    await asyncio.gather(chat.send(ALICE, "hi", 1), chat.send(BOB, "hi", 2))


@ADAPTERS
@WAITS
async def test_simultaneous_messages_keep_their_own_agent(monkeypatch, adapter, waits):
    chat = adapter(monkeypatch, **waits)
    await chat.start()
    _route(chat.bot, _bindings(agent_for_bob="other"))
    await _both(chat)
    assert chat.sent[ALICE] == ["main answers hi with search"]
    assert chat.sent[BOB] == ["other answers hi with search and execute_command"]


@ADAPTERS
@WAITS
async def test_simultaneous_messages_keep_their_own_tools_and_profile(
    monkeypatch, adapter, waits
):
    chat = adapter(monkeypatch, **waits)
    await chat.start()
    _route(chat.bot, _bindings())
    await _both(chat)
    assert chat.sent[ALICE] == ["main answers hi with search"]
    assert chat.sent[BOB] == ["main answers hi with search and execute_command"]
    assert set(chat.bot._session._histories) == {f"profile:guests:{ALICE}", BOB}


@ADAPTERS
@pytest.mark.parametrize("profile", ["guests", ""])
async def test_retry_runs_on_the_route_of_its_message(monkeypatch, adapter, profile):
    chat = adapter(monkeypatch)
    await chat.start()
    _route(chat.bot, _bindings(agent_for_bob="other", profile=profile))
    await chat.send(ALICE, "hi", 1)
    await chat.send(BOB, "hello", 2)
    await chat.send(ALICE, "/retry", 3)
    assert chat.sent[ALICE][-1] == "main answers hi with search"
    key = f"profile:guests:{ALICE}" if profile else ALICE
    assert set(chat.bot._session._histories) == {key, BOB}


@ADAPTERS
async def test_retry_repeats_the_last_message_of_this_chat(monkeypatch, adapter):
    chat = adapter(monkeypatch, group_policy="respond_all")
    await chat.start()
    chat.bot._session._session_scope = "per_chat"
    chat.bot.set_agent(_Agent("main"))
    await chat.send(ALICE, "in the group", 1, group="C7")
    first = chat.sent[ALICE][-1]
    assert "] in the group with" in first  # it names Alice
    await chat.send(BOB, "in private", 2)
    await chat.send(BOB, "/retry", 3, group="C7")
    assert chat.sent[BOB][-1] == first
    await chat.send(BOB, "/retry", 4)
    assert chat.sent[BOB][-1].startswith("main answers in private with")


@ADAPTERS
async def test_retry_does_not_call_other_message_handlers(monkeypatch, adapter):
    chat = adapter(monkeypatch)
    await chat.start()
    _route(chat.bot, _bindings())
    seen = []
    chat.bot.on_message(lambda message: seen.append(message.content))
    await chat.send(ALICE, "hi", 1)
    await chat.send(ALICE, "/retry", 2)
    assert seen == ["hi"]


def _hook(chat, hook, *events):
    registry = HookRegistry()
    for event in events:
        registry.register_function(event, hook, name=event.value)
    chat.bot._agent._hook_runner = HookRunner(registry)


@ADAPTERS
async def test_message_hooks_leave_the_loop_free(monkeypatch, adapter):
    chat, loop, free = adapter(monkeypatch), asyncio.get_running_loop(), []
    await chat.start()
    _route(chat.bot, _bindings())

    def hook(data):
        asyncio.run_coroutine_threadsafe(asyncio.sleep(0), loop).result(5)
        free.append(data.event_name)

    events = [HookEvent.MESSAGE_RECEIVED, HookEvent.MESSAGE_SENDING, HookEvent.MESSAGE_SENT]
    _hook(chat, hook, *events)
    await chat.send(BOB, "hi", 1)
    assert free == events and len(chat.sent[BOB]) == 1


@ADAPTERS
@pytest.mark.parametrize("cancel", [False, True])
async def test_the_hooks_see_a_retried_answer(monkeypatch, adapter, cancel):
    chat, sent = adapter(monkeypatch), []
    await chat.start()
    _route(chat.bot, _bindings())
    await chat.send(BOB, "hi", 1)

    def sending(platform_channel, content, *_a, **_kw):
        return {"content": content.replace("main", "[name]"), "cancel": cancel}

    monkeypatch.setattr(chat.bot, "fire_message_sending", sending)
    monkeypatch.setattr(chat.bot, "fire_message_sent", lambda _channel, content, *_a, **_kw: sent.append(content))
    before = len(chat.sent[BOB])
    await chat.send(BOB, "/retry", 2)
    answers = [text for text in chat.sent[BOB][before:] if "Retrying" not in text]
    assert answers == sent == ([] if cancel else ["[name] answers hi with search and execute_command"])


@ADAPTERS
@pytest.mark.parametrize("hooked", [False, True])
async def test_a_route_ends_with_its_message(monkeypatch, adapter, hooked):
    """Adapters that read messages in one loop share one context between them."""
    chat = adapter(monkeypatch)
    await chat.start()
    _route(chat.bot, _bindings())
    if hooked:
        _hook(chat, lambda data: None, HookEvent.MESSAGE_RECEIVED)
    await chat.send(ALICE, "hi", 1)
    await chat.send(BOB, "hi", 2)
    await chat.send(ALICE, "hi", 3)
    await chat.send(BOB, "/new", 4)
    assert set(chat.bot._session._histories) == {f"profile:guests:{ALICE}"}


@ADAPTERS
@pytest.mark.parametrize("again", [("one", 1), ("two", 2)], ids=["first", "last"])
async def test_a_message_answered_before_a_restart_does_not_take_a_new_one_down(
    monkeypatch, adapter, again
):
    """It neither runs again nor makes the journal reject the burst it joins."""
    for burst in ([("one", 1), ("two", 2)], [("three", 3), again]):
        chat = adapter(monkeypatch, debounce_ms=30)
        await chat.start()
        _route(chat.bot, _bindings())
        await asyncio.gather(*(chat.send(BOB, text, ts) for text, ts in burst))
    assert chat.sent == {BOB: ["main answers three with search and execute_command"]}


async def test_whatsapp_turn_uses_the_route():
    from praisonai_bot.bots.whatsapp import WhatsAppBot

    bot = WhatsAppBot(token="t", phone_number_id="1", config=_config())
    bot.send_message = AsyncMock()
    _route(bot, _bindings())
    for user, msg_id in ((ALICE, "m1"), (BOB, "m2")):
        await bot._handle_incoming_message(
            {"from": user, "id": msg_id, "type": "text", "text": {"body": "hi"}},
            {"profile": {"name": user}}, {},
        )
    replies = {c.args[0]: c.args[1] for c in bot.send_message.await_args_list}
    assert replies == {
        ALICE: "main answers hi with search",
        BOB: "main answers hi with search and execute_command",
    }
