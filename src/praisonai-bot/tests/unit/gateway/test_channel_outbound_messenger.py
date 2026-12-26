"""The turns of a ``gateway.yaml`` channel have an outbound messenger (#8562)."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from praisonaiagents.session.context import clear_gateway_loop, get_outbound_messenger


@pytest.fixture(autouse=True)
def _isolated_home(monkeypatch, tmp_path, model_catalogue_cache):
    from praisonai_bot.gateway import pairing

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    # Resolved when the module is imported, which may be before this fixture runs.
    monkeypatch.setattr(pairing, "_DEFAULT_STORE_DIR", str(tmp_path / "pairing"))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("GATEWAY_AUTH_TOKEN", "fixture")  # else a gateway saves and exports a new one
    monkeypatch.setenv("WHATSAPP_PHONE_NUMBER_ID", "1")
    monkeypatch.setenv("WHATSAPP_VERIFY_TOKEN", "v")
    yield
    clear_gateway_loop()


def _gateway():
    from praisonaiagents import Agent
    from praisonai_bot.gateway.server import WebSocketGateway

    gateway = WebSocketGateway(host="127.0.0.1", port=8899)
    gateway._agents["default"] = Agent(name="a", instructions="x")
    return gateway


async def _start(gateway, method, name, platform):
    """Start one channel with its real adapter; only its connection is stubbed."""
    channel = {"platform": platform, "token": "t"}
    args = ({name: channel},) if method == "start_channels" else (name, channel)
    with patch.object(gateway, "_run_bot_safe", new=AsyncMock()):
        await getattr(gateway, method)(*args)
    for task in gateway._channel_tasks.values():
        task.cancel()
    return gateway._channel_bots[name]


class _Agent:
    name = "a"

    def __init__(self):
        self.chat_history = []
        self.prompts, self.messengers = [], []

    def chat(self, prompt):
        self.prompts.append(prompt)
        self.messengers.append(get_outbound_messenger())
        return "answer"


both_routes = pytest.mark.parametrize("method", ["start_channels", "_start_single_channel"])


@both_routes
@pytest.mark.parametrize("name, platform", [
    ("telegram", "telegram"),  # session in ``_session``
    ("whatsapp", "whatsapp"),  # session in ``_session_mgr``
    ("support", "telegram"),  # a channel with a name of its own
])
def test_a_turn_can_send_and_continue_in_its_chat(method, name, platform):
    async def run():
        gateway, agent = _gateway(), _Agent()
        bot = await _start(gateway, method, name, platform)
        session = gateway._channel_session(bot)
        assert session._delivery_router is gateway.delivery_router
        with patch.object(type(bot), "send_message", new_callable=AsyncMock) as send:
            await session.chat(agent, "u1", "hi", chat_id="123")
            messenger = agent.messengers[0]
            assert (await messenger.send("origin", "working on it")).ok
            assert await messenger.continue_turn("job done", job_id="j1", fallback="raw")
            await asyncio.wait_for(asyncio.gather(*session._job_turn_tasks), 10)
        return agent.prompts, [call.args for call in send.await_args_list]

    prompts, sent = asyncio.run(run())
    assert prompts == ["hi", "job done"]
    assert sent == [("123", "working on it"), ("123", "answer")]


def test_a_job_from_before_a_restart_starts_no_turn():
    """The old session has the old history, agent and access rules."""
    async def run():
        gateway, agent = _gateway(), _Agent()
        bot = await _start(gateway, "start_channels", "telegram", "telegram")
        old = gateway._channel_session(bot)
        with patch.object(type(bot), "send_message", new_callable=AsyncMock):
            await old.chat(agent, "u1", "hi", chat_id="123")
        gateway._channel_tasks.clear()
        with patch.object(type(bot), "stop", new_callable=AsyncMock):
            await gateway._restart_channel("telegram", {})
        assert "telegram" not in gateway._channel_bots
        return await agent.messengers[0].continue_turn("job done", job_id="j1", fallback="raw")

    assert asyncio.run(run()) is False


def test_a_channel_turn_acts_only_on_known_chats():
    async def run():
        gateway, agent = _gateway(), _Agent()
        bot = await _start(gateway, "start_channels", "telegram", "telegram")
        session = gateway._channel_session(bot)
        with patch.object(type(bot), "send_message", new_callable=AsyncMock):
            await session.chat(agent, "u1", "hi", chat_id="123")
        messenger = agent.messengers[0]
        refused = [
            await messenger.react("telegram:999", "x", message_id="1"),
            await messenger.create_thread("telegram:999", "t"),
            await messenger.edit("telegram:999", "1", "new"),
            await messenger.delete("telegram:999", "1"),
        ]
        own = await messenger.create_thread("telegram:123", "t")
        return [result.detail for result in refused], own.detail

    refused, own = asyncio.run(run())
    assert refused == ["destination not attested"] * 4
    assert own != "destination not attested"


def test_a_job_from_before_a_full_stop_starts_no_turn():
    """A full reload stops every channel and builds new sessions."""
    async def run():
        gateway, agent = _gateway(), _Agent()
        bot = await _start(gateway, "start_channels", "telegram", "telegram")
        old = gateway._channel_session(bot)
        with patch.object(type(bot), "send_message", new_callable=AsyncMock):
            await old.chat(agent, "u1", "hi", chat_id="123")
        gateway._channel_tasks.clear()
        with patch.object(type(bot), "stop", new_callable=AsyncMock):
            await gateway.stop_channels(drain_timeout=0)
        return await agent.messengers[0].continue_turn("job done", job_id="j1", fallback="raw")

    assert asyncio.run(run()) is False


@pytest.mark.parametrize("router", [None, RuntimeError("bad notifications")])
def test_a_channel_starts_without_a_router(router):
    from praisonai_bot.gateway.server import WebSocketGateway

    def _router(self):
        if router is not None:
            raise router

    session = SimpleNamespace(_delivery_router=None)
    with patch.object(WebSocketGateway, "delivery_router", property(_router)):
        _gateway()._stamp_delivery_router(SimpleNamespace(_session=session))
    assert session._delivery_router is None


@pytest.mark.parametrize("bot", [
    SimpleNamespace(), SimpleNamespace(_session=None), SimpleNamespace(_session=SimpleNamespace()),
])
def test_a_bot_without_such_a_session_is_skipped(bot):
    gateway = _gateway()
    gateway._stamp_delivery_router(bot)
    assert gateway._delivery_router is None  # not built for nothing
