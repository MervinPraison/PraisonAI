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


OLD_TABLES = """
    CREATE TABLE praison_sessions (session_id TEXT PRIMARY KEY, user_id TEXT, agent_id TEXT,
        name TEXT, state TEXT, metadata TEXT, created_at REAL, updated_at REAL);
    CREATE TABLE praison_messages (id TEXT PRIMARY KEY, session_id TEXT, role TEXT, content TEXT,
        tool_calls TEXT, tool_call_id TEXT, metadata TEXT, created_at REAL);
    CREATE INDEX idx_praison_messages_session ON praison_messages(session_id);
"""
OLD_SYNC_INDEXES = """
    CREATE INDEX idx_praison_sessions_user ON praison_sessions(user_id);
    CREATE INDEX idx_praison_sessions_agent ON praison_sessions(agent_id);
    CREATE INDEX idx_praison_messages_created ON praison_messages(session_id, created_at);
"""


def test_a_read_only_older_sqlite_database_still_opens(tmp_path):
    from praisonai.persistence.conversation.sync_sqlite import SyncSQLiteConversationStore

    path = str(tmp_path / "chat.db")
    with sqlite3.connect(path) as conn:
        conn.executescript(OLD_TABLES + OLD_SYNC_INDEXES)
    conn.execute("PRAGMA query_only = ON")
    SyncSQLiteConversationStore(path=path)._create_tables(conn)
    names = {row[0] for row in conn.execute("SELECT name FROM sqlite_master")}
    conn.close()
    assert "idx_praison_sessions_updated" not in names


def test_a_read_only_older_async_sqlite_database_still_opens(tmp_path):
    aiosqlite = pytest.importorskip("aiosqlite")
    from praisonai.persistence.conversation.async_sqlite import AsyncSQLiteConversationStore

    path = str(tmp_path / "chat.db")
    with sqlite3.connect(path) as conn:
        conn.executescript(OLD_TABLES)
    conn.close()

    async def go():
        store = AsyncSQLiteConversationStore(path=path)
        store._conn = await aiosqlite.connect(path)
        try:
            await store._conn.execute("PRAGMA query_only = ON")
            await store._create_tables()
        finally:
            await store._conn.close()

    asyncio.run(go())


class _PgError(Exception):
    def __init__(self, sqlstate):
        super().__init__(sqlstate)
        self.sqlstate = sqlstate


@pytest.mark.parametrize("sqlstate, tried", [
    ("23505", 4),  # another process created the same index at the same moment
    ("57014", 1),  # statement timeout on a large table: do not try the others too
])
def test_postgres_opens_when_an_index_cannot_be_built(sqlstate, tried):
    class Pool(_FakePool):
        async def execute(self, sql):
            await super().execute(sql)
            if "CREATE INDEX" in sql and "messages(session_id)" not in sql:
                raise _PgError(sqlstate)

    store = AsyncPostgresConversationStore()
    store._pool = Pool()
    asyncio.run(store._create_tables())
    assert sum("CREATE INDEX" in s for s in store._pool.statements) == 1 + tried
