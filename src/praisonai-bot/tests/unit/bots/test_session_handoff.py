#!/usr/bin/env python3
"""Tests for gateway live-session handoff (Issue #4660).

``BotOS.handoff`` re-homes an in-progress conversation onto a freshly created
thread/DM on another platform: it creates the destination thread via the
existing ``DeliveryRouter.create_thread`` primitive, seeds that thread's
session with the origin transcript, optionally posts a seed message and drops a
breadcrumb in the origin — routing subsequent turns to the new channel.
"""

import asyncio
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO_ROOT / "src" / "praisonai"))
sys.path.insert(0, str(REPO_ROOT / "src" / "praisonai-agents"))

from praisonai_bot.bots import BotOS, ThreadRef  # noqa: E402


class _FakeSession:
    """Minimal BotSessionManager stand-in for handoff export/seed."""

    def __init__(self, histories=None):
        self._by_key = dict(histories or {})
        self.seeded = {}

    def export_history(self, storage_key):
        return list(self._by_key.get(storage_key, []))

    def seed_history(self, storage_key, history):
        self.seeded[storage_key] = list(history)


class _FakeAdapter:
    """Adapter exposing the native thread primitive + capability flag."""

    def __init__(self, *, threads=True, thread_id="T-99"):
        self.capabilities = {"threads": threads}
        self._thread_id = thread_id
        self.created = []

    async def create_thread(self, channel_id, name):
        self.created.append((channel_id, name))
        return self._thread_id


class _FakeBot:
    """Channel bot stub: platform + adapter + session manager + home channel."""

    def __init__(self, platform, *, adapter, session, home="C-home"):
        self.platform = platform
        self.adapter = adapter
        self._session = session
        self._home_channel = home
        self.sends = []

    async def send_message(self, channel_id, text, thread_id=None):
        self.sends.append((channel_id, text, thread_id))
        return {"ok": True}


def _make_botos(bot):
    botos = BotOS(bots=[])
    botos._bots[bot.platform] = bot
    # Point the router's home channel so a bare "<platform>" target resolves.
    botos.delivery_router.directory.set_home_channel(bot.platform, bot._home_channel)
    return botos


def test_handoff_creates_thread_and_seeds_session():
    transcript = [
        {"role": "user", "content": "start on laptop"},
        {"role": "assistant", "content": "working..."},
    ]
    session = _FakeSession({"cli:alice": transcript})
    adapter = _FakeAdapter(threads=True, thread_id="T-42")
    bot = _FakeBot("telegram", adapter=adapter, session=session)
    botos = _make_botos(bot)

    ref = asyncio.run(botos.handoff("cli:alice", "telegram"))

    assert isinstance(ref, ThreadRef)
    assert ref.ok
    assert ref.platform == "telegram"
    assert ref.thread_id == "T-42"
    assert ref.session_key == "telegram:C-home:T-42"
    assert ref.target == "telegram:C-home:T-42"
    # Thread was created and the origin transcript was seeded onto it.
    assert adapter.created == [("C-home", "Handoff")]
    assert session.seeded["telegram:C-home:T-42"] == transcript


def test_handoff_posts_seed_text_into_new_thread():
    session = _FakeSession({"cli:alice": [{"role": "user", "content": "hi"}]})
    adapter = _FakeAdapter(thread_id="T-7")
    bot = _FakeBot("telegram", adapter=adapter, session=session)
    botos = _make_botos(bot)

    ref = asyncio.run(
        botos.handoff("cli:alice", "telegram", seed_text="Continuing here")
    )

    assert ref.ok
    # The seed message was delivered to the new thread.
    assert any(
        text == "Continuing here" and thread == "T-7"
        for (_chan, text, thread) in bot.sends
    )


@pytest.mark.parametrize("read_fails", [False, True])
def test_handoff_reads_current_history_after_thread_creation(tmp_path, monkeypatch, read_fails):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    history = [{"role": "user", "content": "first"}]
    session = _FakeSession({"alice": history})

    class Adapter(_FakeAdapter):
        async def create_thread(self, channel_id, name):
            history.append({"role": "assistant", "content": "new reply"})
            if read_fails:
                def unavailable(key):
                    raise OSError("source unavailable")
                monkeypatch.setattr(session, "export_history", unavailable)
            return await super().create_thread(channel_id, name)

    bot = _FakeBot("telegram", adapter=Adapter(), session=session)
    gateway = _make_botos(bot)
    ref = asyncio.run(gateway.handoff("alice", "telegram", seed_text="Continuing"))
    if read_fails:
        assert ref.status == "history_read_failed" and ref.thread_id
        assert not session.seeded and not bot.sends
    else:
        assert ref.ok and session.seeded[ref.session_key] == history


@pytest.mark.parametrize("encrypted", [False, True])
def test_handoff_preserves_persisted_room_decisions(tmp_path, monkeypatch, encrypted):
    from praisonaiagents.session.store import DefaultSessionStore
    from praisonai_bot.bots._session import BotSessionManager

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    if encrypted:
        pytest.importorskip("cryptography")
        from praisonaiagents.session.encrypted_store import EncryptedSessionStore, generate_session_key
        key = generate_session_key()

    def manager(platform):
        store = DefaultSessionStore(session_dir=str(tmp_path / platform))
        if encrypted:
            store = EncryptedSessionStore(store, key)
        return BotSessionManager(platform=platform, store=store)

    transcript = [
        {"role": "user", "content": "Review this", "metadata": {"room_routing": {"recipients": ["researcher"]}}},
        {"role": "assistant", "content": "researcher: @critic please review"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "function": {"name": "lookup", "arguments": "lookup-fixture"}},
        ]},
        {"role": "tool", "content": "Found", "tool_call_id": "c1"},
        {"role": "assistant", "content": "critic: Done", "metadata": {"room_routing": {"round": 1}}},
    ]
    manager("cli").seed_history("alice", transcript)
    gateway = _make_botos(_FakeBot("cli", adapter=_FakeAdapter(), session=manager("cli")))
    gateway._bots["telegram"] = _FakeBot("telegram", adapter=_FakeAdapter(), session=manager("telegram"))
    ref = asyncio.run(gateway.handoff("alice", "telegram:C-home"))
    assert ref.ok
    restored = manager("telegram")._read_exported_history(ref.session_key, preserve_room_routing=True)
    assert restored == transcript
    if encrypted:
        saved = b"".join(p.read_bytes() for p in (tmp_path / "telegram").glob("*.json"))
        assert EncryptedSessionStore.PREFIX.encode() in saved
        assert b"researcher" not in saved
        assert b"lookup-fixture" not in saved


@pytest.mark.parametrize("hierarchical", [False, True])
@pytest.mark.parametrize("encrypted", [False, True])
def test_failed_history_read_reports_failure_and_allows_retry(tmp_path, monkeypatch, encrypted, hierarchical):
    import builtins

    from praisonaiagents.session.hierarchy import HierarchicalSessionStore
    from praisonaiagents.session.store import DefaultSessionStore
    from praisonai_bot.bots._session import BotSessionManager

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    if encrypted:
        pytest.importorskip("cryptography")
        from praisonaiagents.session.encrypted_store import EncryptedSessionStore, generate_session_key
        key = generate_session_key()

    def restart():
        store_type = HierarchicalSessionStore if hierarchical else DefaultSessionStore
        store = store_type(session_dir=str(tmp_path / "sessions"))
        if encrypted:
            store = EncryptedSessionStore(store, key)
        return BotSessionManager(platform="cli", store=store)

    history = [{"role": "user", "content": "Review this",
                "metadata": {"room_routing": {"recipients": ["critic"]}}}]
    restart().seed_history("alice", history)
    source = restart()
    source_file, = (tmp_path / "sessions").glob("*.json")
    gateway = _make_botos(_FakeBot("cli", adapter=_FakeAdapter(), session=source))
    destination = _FakeSession()
    bot = _FakeBot("telegram", adapter=_FakeAdapter(), session=destination)
    gateway._bots["telegram"] = bot

    real_open = builtins.open

    def unavailable(path, mode="r", *args, **kwargs):
        if path == str(source_file) and "r" in mode:
            raise PermissionError("session file cannot be read")
        return real_open(path, mode, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(builtins, "open", unavailable)
        for _ in range(2):
            ref = asyncio.run(gateway.handoff("alice", "telegram:C-home", seed_text="Continuing"))
            assert ref.status == "history_read_failed" and not ref.ok
            assert not bot.adapter.created and not destination.seeded and not bot.sends
    retry = asyncio.run(gateway.handoff("alice", "telegram:C-home"))
    assert retry.ok and destination.seeded[retry.session_key] == history
    assert len(bot.adapter.created) == 1


def test_legacy_hierarchical_exports_keep_cache_bounded(tmp_path, monkeypatch):
    pytest.importorskip("cryptography")
    from praisonaiagents.session import store as session_store
    from praisonaiagents.session.encrypted_store import EncryptedSessionStore, generate_session_key
    from praisonaiagents.session.hierarchy import HierarchicalSessionStore
    from praisonai_bot.bots._session import BotSessionManager

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.delattr(session_store, "strict_history_reads", raising=False)
    key = generate_session_key()

    def manager():
        backend = HierarchicalSessionStore(session_dir=str(tmp_path), cache_maxsize=2)
        return BotSessionManager(platform="cli", store=EncryptedSessionStore(backend, key)), backend

    source, _ = manager()
    exporter, backend = manager()
    for index in range(5):
        name = f"session-{index}"
        rows = [{"role": "user", "content": name}]
        source.seed_history(name, rows)
        assert exporter.export_history(name, preserve_room_routing=True) == rows
        assert len(backend._cache_fingerprints) <= 2
        cached = backend._extended_cache[exporter._persist_key(name)]
        assert backend._cache[exporter._persist_key(name)] is cached
        assert cached.messages[0].content.startswith(EncryptedSessionStore.PREFIX)


def test_handoff_unsupported_when_adapter_cannot_thread():
    session = _FakeSession({"cli:alice": [{"role": "user", "content": "hi"}]})
    adapter = _FakeAdapter(threads=False)
    bot = _FakeBot("telegram", adapter=adapter, session=session)
    botos = _make_botos(bot)

    ref = asyncio.run(botos.handoff("cli:alice", "telegram"))

    assert not ref.ok
    assert ref.status == "unsupported"
    # No session was seeded for a handoff that could not create a thread.
    assert session.seeded == {}


def test_handoff_no_route_for_unknown_platform():
    session = _FakeSession({"cli:alice": [{"role": "user", "content": "hi"}]})
    adapter = _FakeAdapter()
    bot = _FakeBot("telegram", adapter=adapter, session=session)
    botos = _make_botos(bot)

    ref = asyncio.run(botos.handoff("cli:alice", "whatsapp"))

    assert not ref.ok
    assert ref.status in ("no_route", "unsupported")
    assert session.seeded == {}


def test_handoff_of_empty_session_still_creates_thread():
    session = _FakeSession({})  # no transcript for this key
    adapter = _FakeAdapter(thread_id="T-1")
    bot = _FakeBot("telegram", adapter=adapter, session=session)
    botos = _make_botos(bot)

    ref = asyncio.run(botos.handoff("cli:ghost", "telegram"))

    assert ref.ok
    assert adapter.created == [("C-home", "Handoff")]
    # Nothing to seed, but the thread was still opened cleanly.
    assert session.seeded == {}


if __name__ == "__main__":
    test_handoff_creates_thread_and_seeds_session()
    test_handoff_posts_seed_text_into_new_thread()
    test_handoff_unsupported_when_adapter_cannot_thread()
    test_handoff_no_route_for_unknown_platform()
    test_handoff_of_empty_session_still_creates_thread()
    print("all handoff tests passed")
