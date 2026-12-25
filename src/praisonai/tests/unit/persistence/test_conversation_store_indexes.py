"""The async conversation stores index what their queries sort and filter on.

``list_sessions`` filters by user or agent and sorts by ``updated_at``;
``get_messages`` filters by session and sorts by ``created_at``.
"""
import asyncio
import sqlite3

import pytest

from praisonai.persistence.conversation.async_postgres import AsyncPostgresConversationStore


def _sqlite_plans(path):
    with sqlite3.connect(path) as conn:
        def plan(sql):
            return " ".join(row[-1] for row in conn.execute("EXPLAIN QUERY PLAN " + sql))

        return {
            "sessions": plan("SELECT * FROM praison_sessions ORDER BY updated_at DESC"),
            "user": plan("SELECT * FROM praison_sessions WHERE user_id = 'u'"),
            "agent": plan("SELECT * FROM praison_sessions WHERE agent_id = 'a'"),
            "messages": plan("SELECT * FROM praison_messages WHERE session_id = 's' "
                             "ORDER BY created_at ASC"),
        }


def _open_async(path):
    pytest.importorskip("aiosqlite")
    from praisonai.persistence.conversation.async_sqlite import AsyncSQLiteConversationStore

    async def go():
        store = AsyncSQLiteConversationStore(path=path)
        await store.init()
        await store.close()

    asyncio.run(go())


def _open_sync(path):
    from praisonai.persistence.conversation.sync_sqlite import SyncSQLiteConversationStore

    store = SyncSQLiteConversationStore(path=path)
    store.init()
    store.close()


@pytest.mark.parametrize("openers", [(_open_async,), (_open_sync,), (_open_sync, _open_async)])
def test_sqlite_queries_use_an_index(openers, tmp_path):
    path = str(tmp_path / "chat.db")
    for opener in openers:
        opener(path)

    plans = _sqlite_plans(path)
    assert "idx_praison_sessions_updated" in plans["sessions"]
    assert "idx_praison_sessions_user" in plans["user"]
    assert "idx_praison_sessions_agent" in plans["agent"]
    assert "idx_praison_messages_created" in plans["messages"]
    assert "TEMP B-TREE" not in " ".join(plans.values())


class _FakePool:
    def __init__(self):
        self.statements = []

    def acquire(self):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def execute(self, sql):
        self.statements.append(" ".join(sql.split()))


def test_postgres_schema_has_the_indexes():
    store = AsyncPostgresConversationStore()
    store._pool = _FakePool()
    asyncio.run(store._create_tables())
    targets = [s.split(" ON ", 1)[1] for s in store._pool.statements if "CREATE INDEX" in s]
    assert sorted(targets) == [
        "praison_messages(session_id)",
        "praison_messages(session_id, created_at)",
        "praison_sessions(agent_id)",
        "praison_sessions(updated_at DESC)",
        "praison_sessions(user_id)",
    ]
