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
    with monkeypatch.context() as patch:
        patch.setattr(builtins, "open", unavailable)
        assert asyncio.run(gateway.handoff("alice", "telegram:C-home")).status == "history_read_failed"
        assert len(bot.adapter.created) == 1


@pytest.mark.parametrize("filter_on", ["file", "encrypted", "wrapped_file"])
@pytest.mark.parametrize("visible_role", ["user", "tool"])
def test_filtered_handoff_requires_successful_read(tmp_path, monkeypatch, filter_on, visible_role):
    import builtins

    from praisonaiagents.session.store import DefaultSessionStore
    from praisonai_bot.bots._session import BotSessionManager

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    class Filter:
        def get_chat_history(self, session_id, max_messages=None):
            rows = super().get_chat_history(session_id, max_messages)
            return [row for row in rows if row["role"] == visible_role]

    class FilteredFile(Filter, DefaultSessionStore):
        pass

    if filter_on != "file":
        pytest.importorskip("cryptography")
        from praisonaiagents.session.encrypted_store import EncryptedSessionStore, generate_session_key
        key = generate_session_key()

        class FilteredEncrypted(Filter, EncryptedSessionStore):
            pass

    def restart():
        backend = DefaultSessionStore if filter_on == "encrypted" else FilteredFile
        store = backend(session_dir=str(tmp_path / "sessions"))
        if filter_on != "file":
            wrapper = FilteredEncrypted if filter_on == "encrypted" else EncryptedSessionStore
            store = wrapper(store, key)
        return BotSessionManager(platform="cli", store=store)

    question = {"role": "user", "content": "question"}
    restart().seed_history("alice", [question, {"role": "assistant", "content": "private reply"}])
    source = restart()
    gateway = _make_botos(_FakeBot("cli", adapter=_FakeAdapter(), session=source))
    destination = _FakeSession()
    bot = _FakeBot("telegram", adapter=_FakeAdapter(), session=destination)
    gateway._bots["telegram"] = bot
    source_file, = (tmp_path / "sessions").glob("*.json")
    real_open = builtins.open

    def unavailable(path, mode="r", *args, **kwargs):
        if path == str(source_file) and "r" in mode:
            raise PermissionError("session file cannot be read")
        return real_open(path, mode, *args, **kwargs)

    with monkeypatch.context() as denied:
        denied.setattr(builtins, "open", unavailable)
        for _ in range(2):
            assert asyncio.run(gateway.handoff("alice", "telegram:C-home")).status == "history_read_failed"
            assert not bot.adapter.created and not destination.seeded

    ref = asyncio.run(gateway.handoff("alice", "telegram:C-home"))
    assert ref.ok
    assert len(bot.adapter.created) == 1
    assert destination.seeded == ({ref.session_key: [question]} if visible_role == "user" else {})
    # A warm SDK cache must not turn a later failed disk read into success.
    with monkeypatch.context() as denied:
        denied.setattr(builtins, "open", unavailable)
        assert asyncio.run(gateway.handoff("alice", "telegram:C-home")).status == "history_read_failed"
        assert len(bot.adapter.created) == 1

    # A failed write leaves raw, unfiltered rows in the manager's cache.
    with monkeypatch.context() as unsaved:
        unsaved.setattr(source._store, "set_chat_history", lambda *args: False)
        source.seed_history("alice", [{"role": "assistant", "content": "unsaved private reply"}])
        assert asyncio.run(gateway.handoff("alice", "telegram:C-home")).status == "history_read_failed"
        assert len(bot.adapter.created) == 1
    source.seed_history("alice", [question])
    assert asyncio.run(gateway.handoff("alice", "telegram:C-home")).ok


def test_overlapping_legacy_reads_keep_failures_local(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from praisonaiagents.session import store as session_store
    from praisonai_bot.bots._session import BotSessionManager

    monkeypatch.delattr(session_store, "strict_history_reads", raising=False)
    started, release = Event(), Event()

    class FilteredStore(session_store.DefaultSessionStore):
        def get_chat_history(self, key, max_messages=None):
            rows = super().get_chat_history(key, max_messages)
            if key.endswith("slow"):
                started.set()
                assert release.wait(10)
            return rows

    store = FilteredStore(session_dir=str(tmp_path))
    manager = BotSessionManager(platform="cli", store=store)
    load = store._load_session_from_disk

    def read(key, path):
        if key.endswith(("slow", "ordinary")):
            raise PermissionError(key)
        return load(key, path)

    monkeypatch.setattr(store, "_load_session_from_disk", read)
    with ThreadPoolExecutor(max_workers=1) as pool:
        slow = pool.submit(manager.export_history, "slow", preserve_room_routing=True)
        try:
            assert started.wait(10)
            assert manager.export_history("ordinary") == []
            assert manager.export_history("healthy", preserve_room_routing=True) == []
        finally:
            release.set()
        with pytest.raises(PermissionError, match="slow"):
            slow.result(timeout=10)
    assert store._load_session_from_disk is read


@pytest.mark.parametrize("has_reader", [True, False])
def test_handoff_requires_a_history_result(tmp_path, monkeypatch, has_reader):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    session = _FakeSession() if has_reader else object()
    if has_reader:
        monkeypatch.setattr(session, "export_history", lambda key: None)
    bot = _FakeBot("telegram", adapter=_FakeAdapter(), session=session)
    ref = asyncio.run(_make_botos(bot).handoff("alice", "telegram"))
    assert ref.status == "history_read_failed"
    assert not bot.adapter.created


@pytest.mark.parametrize("found", [True, False])
def test_handoff_probes_other_managers_after_read_error(tmp_path, monkeypatch, found):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    class Unavailable(_FakeSession):
        def export_history(self, key):
            raise OSError("reader unavailable")

    rows = [{"role": "user", "content": "source"}] if found else []
    session = _FakeSession({"alice": rows})
    bot = _FakeBot("telegram", adapter=_FakeAdapter(), session=session)
    gateway = _make_botos(_FakeBot("cli", adapter=_FakeAdapter(), session=Unavailable()))
    gateway._bots["telegram"] = bot
    result = asyncio.run(gateway.handoff("alice", "telegram:C-home"))
    if found:
        assert result.ok and session.seeded[result.session_key] == rows
    else:
        assert result.status == "history_read_failed" and not bot.adapter.created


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
