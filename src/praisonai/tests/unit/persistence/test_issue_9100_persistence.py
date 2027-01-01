"""Tests for Issue #9100 persistence defaults and SQLiteConversationStore hardening."""

import asyncio
from concurrent.futures import ThreadPoolExecutor

import pytest

from praisonai.persistence.conversation.base import ConversationMessage, ConversationSession
from praisonai.persistence.conversation.sqlite import SQLiteConversationStore
from praisonai.persistence.conversation.sync_sqlite import SyncSQLiteConversationStore
from praisonai.persistence.factory import create_conversation_store


def test_mode_auto_routes_sqlite_to_sync_sqlite(tmp_path):
    db_path = str(tmp_path / "auto.db")
    store = create_conversation_store("sqlite", path=db_path)
    try:
        assert isinstance(store, SyncSQLiteConversationStore)
    finally:
        store.close()


def test_mode_auto_under_running_event_loop_returns_sync_store(tmp_path):
    """mode='auto' must not silently return an async-only store under a running loop."""
    db_path = str(tmp_path / "loop.db")

    async def inside_loop():
        store = create_conversation_store("sqlite", path=db_path, mode="auto")
        try:
            assert isinstance(store, SyncSQLiteConversationStore)
            store.create_session(ConversationSession(session_id="s1"))
            store.add_message(
                "s1",
                ConversationMessage(id="m1", session_id="s1", role="user", content="hello"),
            )
            msgs = store.get_messages("s1")
            assert [m.content for m in msgs] == ["hello"]
        finally:
            store.close()

    asyncio.run(inside_loop())


def test_sqlite_conversation_store_uses_rlock_and_wal_for_files(tmp_path):
    db_path = str(tmp_path / "hardened.db")
    store = SQLiteConversationStore(path=db_path)
    try:
        # Must use a real re-entrant lock (not nullcontext) for file-backed DBs
        assert hasattr(store._turn, "acquire") and hasattr(store._turn, "release")
        with store._connection() as conn:
            mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert str(mode).lower() == "wal"

        def write_worker(i: int):
            store.create_session(ConversationSession(session_id=f"s-{i}"))
            store.add_message(
                f"s-{i}",
                ConversationMessage(id=f"m-{i}", session_id=f"s-{i}", role="user", content=f"msg-{i}"),
            )

        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(write_worker, range(24)))

        assert len(store.list_sessions()) == 24
    finally:
        store.close()
