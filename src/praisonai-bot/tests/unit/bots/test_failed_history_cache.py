from unittest.mock import MagicMock

import pytest

from praisonaiagents.session import DefaultSessionStore, SqliteTranscriptStore
from praisonai_bot.bots._session import BotSessionManager


@pytest.mark.asyncio
async def test_failed_sqlite_write_keeps_live_history(tmp_path, monkeypatch):
    store = SqliteTranscriptStore(session_dir=str(tmp_path))
    manager = BotSessionManager(store=store, platform="test")
    key = manager._session_key("user")
    assert store.set_chat_history(key, [{"role": "user", "content": "old"}])
    agent = MagicMock()
    agent.chat_history = []

    def chat(prompt):
        agent.chat_history.extend([
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": "answer"},
        ])
        return "answer"

    agent.chat.side_effect = chat
    monkeypatch.setattr(store, "_write_row", lambda *args, **kwargs: False)
    assert await manager.chat(agent, "user", "new") == "answer"
    assert manager.warm_sessions()[0].flushed is False
    expected = ["old", "new", "answer"]
    assert [x["content"] for x in manager._load_history("user")] == expected
    assert [x["content"] for x in manager.export_history("user")] == expected
    assert [x["content"] for x in store.get_chat_history(key)] == ["old"]


def test_failed_seed_write_keeps_live_history(tmp_path, monkeypatch):
    store = SqliteTranscriptStore(session_dir=str(tmp_path))
    manager = BotSessionManager(store=store, platform="test")
    assert store.set_chat_history(manager._persist_key("user"), [{"role": "user", "content": "old"}])
    monkeypatch.setattr(store, "_write_row", lambda *args, **kwargs: False)
    manager.seed_history("user", [{"role": "user", "content": "new"}])
    assert manager.warm_sessions()[0].flushed is False
    assert manager.export_history("user") == [{"role": "user", "content": "new"}]


@pytest.mark.parametrize("append", ["passive", "mirror"])
def test_transient_disk_read_failure_does_not_replace_session(
    tmp_path, monkeypatch, append,
):
    store = DefaultSessionStore(session_dir=str(tmp_path))
    manager = BotSessionManager(store=store, platform="test")
    key = manager._session_key("user")
    original = [{"role": "user", "content": "existing turn"}]
    assert store.set_chat_history(key, original)
    store = DefaultSessionStore(session_dir=str(tmp_path))
    manager = BotSessionManager(store=store, platform="test")
    load = store._load_session_from_disk
    reads = 0

    def fail_once(*args):
        nonlocal reads
        reads += 1
        if reads == 1:
            raise OSError("temporarily unavailable")
        return load(*args)

    monkeypatch.setattr(store, "_load_session_from_disk", fail_once)
    if append == "passive":
        assert not manager.record_passive("user", "new turn")
    else:
        assert not manager._add_mirror_entry_sync(
            "user", {"role": "assistant", "content": "new turn"},
        )
    assert store.get_chat_history(key) == original


@pytest.mark.parametrize("failed_operation", ["clear", "add"])
def test_legacy_store_false_stops_fallback_write(failed_operation):
    class LegacyStore:
        def __init__(self):
            self.added = []

        def clear_session(self, key):
            return False if failed_operation == "clear" else None

        def add_message(self, key, role, content, metadata):
            self.added.append(content)
            return False if failed_operation == "add" else None

    store = LegacyStore()
    manager = BotSessionManager(store=store)
    manager._save_history("user", [{"role": "user", "content": "one"}, {"role": "assistant", "content": "two"}])
    assert manager.warm_sessions()[0].flushed is False
    assert store.added == ([] if failed_operation == "clear" else ["one"])


@pytest.mark.asyncio
async def test_pending_rewrite_cannot_replace_another_writers_turn(tmp_path, monkeypatch):
    store = DefaultSessionStore(session_dir=str(tmp_path))
    manager = BotSessionManager(store=store, platform="test")
    key = manager._session_key("user")
    assert store.add_user_message(key, "original question")

    with monkeypatch.context() as failed:
        failed.setattr(store, "_atomic_write_json", lambda *args: False)
        await manager._append_delivered_exchange("user", "local question", "local reply")
    assert not manager.warm_sessions()[0].flushed

    other_store = DefaultSessionStore(session_dir=str(tmp_path))
    assert other_store.add_assistant_message(key, "another writer's reply")
    assert not manager.record_passive("user", "new passive message")
    assert not await manager._add_mirror_entry_async(
        "user", {"role": "assistant", "content": "new mirror message"},
    )
    with pytest.raises(OSError, match="changed"):
        await manager._append_delivered_exchange("user", "next question", "next reply")

    assert [m["content"] for m in other_store.get_chat_history(key)] == [
        "original question", "another writer's reply",
    ]
    with pytest.raises(OSError, match="changed"):
        manager._load_history("user")
    assert [m["content"] for m in manager._histories["user"]] == [
        "original question", "local question", "local reply",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["passive", "chat", "seed"])
@pytest.mark.parametrize("changed", [False, True])
async def test_pending_rewrite_checks_the_original_durable_history(
    tmp_path, monkeypatch, operation, changed,
):
    store = DefaultSessionStore(session_dir=str(tmp_path))
    manager = BotSessionManager(store=store, platform="test", max_history=3)
    key = manager._session_key("user")
    for message in ("one", "two", "three"):
        assert store.add_user_message(key, message)

    with monkeypatch.context() as failed:
        failed.setattr(store, "_atomic_write_json", lambda *args: False)
        if operation == "passive":
            assert manager.record_passive("user", "pending")
        elif operation == "chat":
            agent = MagicMock()
            agent.chat_history = []

            def chat(prompt):
                agent.chat_history.append({"role": "user", "content": prompt})
                return "answer"

            agent.chat.side_effect = chat
            assert await manager.chat(agent, "user", "pending") == "answer"
        else:
            manager.seed_history("user", [{"role": "user", "content": "pending"}])
    assert not manager.warm_sessions()[0].flushed
    if changed:
        another_writer = DefaultSessionStore(session_dir=str(tmp_path))
        assert another_writer.add_user_message(key, "later turn")
        with pytest.raises(OSError, match="changed"):
            await manager._append_delivered_exchange("user", "question", "reply")
        assert another_writer.get_chat_history(key)[-1]["content"] == "later turn"
        assert manager._histories["user"][-1]["content"] == "pending"
        return
    await manager._append_delivered_exchange("user", "question", "reply")
    assert manager.warm_sessions()[0].flushed
    assert [m["content"] for m in store.get_chat_history(key)] == ["pending", "question", "reply"]


@pytest.mark.asyncio
@pytest.mark.parametrize("pending", [False, True])
async def test_unreadable_room_metadata_blocks_transcript_rewrite(tmp_path, monkeypatch, pending):
    pytest.importorskip("cryptography")
    from praisonaiagents.session.encrypted_store import (
        EncryptedSessionStore,
        SessionEncryptionError,
        generate_session_key,
    )

    raw_store = DefaultSessionStore(session_dir=str(tmp_path))
    store = EncryptedSessionStore(raw_store, generate_session_key())
    manager = BotSessionManager(store=store, platform="test")
    key = manager._session_key("user")
    assert store.add_user_message(key, "stored question", {"room_routing": {"recipients": ["agent"]}})
    if pending:
        with monkeypatch.context() as failed:
            failed.setattr(raw_store, "_atomic_write_json", lambda *args: False)
            assert manager.record_passive("user", "pending")
    message = raw_store.get_session(key).messages[0].to_llm_message()
    message["metadata"] = {"__enc__": EncryptedSessionStore.PREFIX + "unreadable"}
    assert raw_store.set_chat_history(key, [message])

    assert not manager.record_passive("user", "passive")
    assert not await manager._add_mirror_entry_async("user", {"role": "assistant", "content": "mirror"})
    with pytest.raises(SessionEncryptionError):
        await manager._append_delivered_exchange("user", "question", "reply")
    assert store.get_chat_history(key) == [{"role": "user", "content": "stored question"}]


@pytest.mark.asyncio
@pytest.mark.parametrize("encrypted", [False, True])
async def test_regular_chat_waits_for_a_current_store_read(tmp_path, monkeypatch, encrypted):
    raw_store = DefaultSessionStore(session_dir=str(tmp_path))
    store = raw_store
    if encrypted:
        pytest.importorskip("cryptography")
        from praisonaiagents.session.encrypted_store import EncryptedSessionStore, generate_session_key

        store = EncryptedSessionStore(raw_store, generate_session_key())
    manager = BotSessionManager(store=store, platform="test")
    key = manager._session_key("user")
    assert store.add_user_message(key, "original", {"room_routing": {"recipients": ["room-agent"]}})
    raw_store.invalidate_cache(key)

    agent = MagicMock()
    agent.chat_history = []

    def chat(prompt):
        assert agent.chat_history == [{"role": "user", "content": "original"}]
        agent.chat_history.append({"role": "user", "content": prompt})
        return "answer"

    agent.chat.side_effect = chat

    def unavailable(*args):
        raise OSError("temporarily unavailable")

    with monkeypatch.context() as failed:
        failed.setattr(raw_store, "_load_session_from_disk", unavailable)
        with pytest.raises(OSError, match="temporarily unavailable"):
            await manager.chat(agent, "user", "question")

    agent.chat.assert_not_called()
    assert not manager.warm_sessions()
    assert await manager.chat(agent, "user", "question") == "answer"
    assert [m["content"] for m in store.get_chat_history(key)] == ["original", "question"]
