"""Durable callback-payload store (issue #6921).

An over-cap ``reply``/``select`` value is stored under a short ``@<ref>``. With
only the in-memory store, a button rendered before a gateway restart or a
dormancy/wake cycle stopped resolving. These tests check the SQLite store keeps
refs across a new process-equivalent instance and that Telegram wires it.
"""

import asyncio
import threading
import time

import pytest

from praisonaiagents.bots import (
    BotConfig,
    CallbackPayloadStoreProtocol,
    InMemoryCallbackPayloadStore,
    InteractiveContext,
    MessagePresentation,
    PresentationBlock,
    SelectOption,
    create_registry,
)

from praisonai_bot.bots._callback_store import (
    SqliteCallbackPayloadStore,
    build_callback_store,
)
from praisonai_bot.bots._presentation_renderer import TelegramPresentationRenderer


@pytest.fixture(autouse=True)
def _isolated_home(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


def test_implements_protocol(tmp_path):
    store = SqliteCallbackPayloadStore(tmp_path / "cb.sqlite")
    assert isinstance(store, CallbackPayloadStoreProtocol)


def test_value_survives_new_instance(tmp_path):
    path = tmp_path / "cb.sqlite"
    SqliteCallbackPayloadStore(path).put("r1", "long value", expires_at=time.time() + 60)
    assert SqliteCallbackPayloadStore(path).get("r1") == "long value"


def test_unknown_and_expired_return_none(tmp_path):
    store = SqliteCallbackPayloadStore(tmp_path / "cb.sqlite")
    assert store.get("missing") is None
    store.put("old", "v", expires_at=time.time() - 1)
    assert store.get("old") is None


def test_overwrite_and_eviction(tmp_path):
    store = SqliteCallbackPayloadStore(tmp_path / "cb.sqlite", max_entries=2)
    exp = time.time() + 60
    store.put("a", "1", expires_at=exp)
    store.put("a", "2", expires_at=exp)
    assert store.get("a") == "2"
    store.put("b", "3", expires_at=exp)
    store.put("c", "4", expires_at=exp)
    assert store.get("a") is None
    assert store.get("b") == "3"
    assert store.get("c") == "4"


def test_build_defaults_to_durable_under_praisonai_home(tmp_path):
    store = build_callback_store("telegram")
    assert isinstance(store, SqliteCallbackPayloadStore)
    assert store.path == tmp_path / "state" / "telegram" / "callback_payloads.sqlite"


def test_build_falls_back_to_memory(monkeypatch, tmp_path):
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory")
    monkeypatch.setenv("PRAISONAI_HOME", str(blocker))
    assert isinstance(build_callback_store("telegram"), InMemoryCallbackPayloadStore)


def test_rendered_select_resolves_after_restart(monkeypatch):
    long_value = "https://example.com/download/" + "a" * 120
    pres = MessagePresentation(
        blocks=[
            PresentationBlock.make_select(
                [SelectOption(label="Pick", value=long_value)], action_id="menu"
            )
        ]
    )
    rendered = TelegramPresentationRenderer.render(
        pres, callback_store=build_callback_store("telegram")
    )
    cb = rendered["reply_markup"]["inline_keyboard"][0][0]["callback_data"]
    assert "@" in cb and len(cb.encode("utf-8")) <= 64

    # Simulate a restart: a fresh store and registry over the same state dir.
    store = build_callback_store("telegram")
    get = store.get
    threads = []

    def capture_thread(ref):
        threads.append(threading.get_ident())
        return get(ref)

    monkeypatch.setattr(store, "get", capture_thread)
    registry = create_registry(store=store)
    captured = {}

    async def handler(ctx):
        captured["value"] = ctx.platform_data["decoded_payload"]["value"]
        return "ok"

    registry.register("select", handler)
    loop = asyncio.new_event_loop()
    try:
        handled = loop.run_until_complete(
            registry.dispatch(InteractiveContext(callback_data=cb, user_id="u1"))
        )
    finally:
        loop.close()
    assert handled is True
    assert captured["value"] == f"menu:{long_value}"
    assert len(threads) == 1
    assert threads[0] != threading.get_ident()


def test_telegram_adapter_uses_durable_store():
    from praisonai_bot.bots.telegram import TelegramBot

    bot = TelegramBot(token="123:abc", config=BotConfig(token="123:abc"))
    assert isinstance(bot._callback_store, SqliteCallbackPayloadStore)
    bot._callback_store.put("ref", "value", expires_at=time.time() + 60)

    rotated = TelegramBot(token="123:def", config=BotConfig(token="123:def"))
    other = TelegramBot(token="456:abc", config=BotConfig(token="456:abc"))
    assert rotated._callback_store.get("ref") == "value"
    assert other._callback_store.get("ref") is None
