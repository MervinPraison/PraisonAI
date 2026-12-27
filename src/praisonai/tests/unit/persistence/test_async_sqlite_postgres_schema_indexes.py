"""Async SQLite/PostgreSQL conversation schemas must carry their query indexes.

``list_sessions`` orders by ``updated_at DESC`` (and filters on
``user_id``/``agent_id``) and ``get_messages`` filters on ``session_id`` ordered
by ``created_at``. The sync SQLite/SQL stores index those columns, so the async
stores must too (issue #8599, schema drift between sync and async stores).
"""

import asyncio

from praisonai.persistence.conversation.async_postgres import AsyncPostgresConversationStore
from praisonai.persistence.conversation.async_sqlite import AsyncSQLiteConversationStore


def _norm(sql: str) -> str:
    return " ".join(sql.split())


# --- Async SQLite ---------------------------------------------------------


class _FakeSQLiteConn:
    def __init__(self):
        self.statements = []
        self.committed = False

    async def execute(self, sql, params=None):
        self.statements.append(_norm(sql))

    async def commit(self):
        self.committed = True


def _sqlite_ddl():
    store = AsyncSQLiteConversationStore(path=":memory:")
    store._conn = _FakeSQLiteConn()
    asyncio.run(store._create_tables())
    return store._conn


def test_async_sqlite_sessions_table_has_filter_indexes():
    conn = _sqlite_ddl()
    joined = " ".join(conn.statements)
    assert "idx_praison_sessions_user ON praison_sessions(user_id)" in joined
    assert "idx_praison_sessions_agent ON praison_sessions(agent_id)" in joined
    assert conn.committed is True


def test_async_sqlite_messages_table_has_order_index():
    conn = _sqlite_ddl()
    joined = " ".join(conn.statements)
    assert "idx_praison_messages_session ON praison_messages(session_id)" in joined
    assert (
        "idx_praison_messages_created ON praison_messages(session_id, created_at)"
        in joined
    )


# --- Async PostgreSQL -----------------------------------------------------


class _FakePGConn:
    def __init__(self, sink):
        self._sink = sink

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def execute(self, sql, *args):
        self._sink.append(_norm(sql))


class _FakePGPool:
    def __init__(self):
        self.statements = []

    def acquire(self):
        return _FakePGConn(self.statements)


def _postgres_ddl():
    store = AsyncPostgresConversationStore()
    store._pool = _FakePGPool()
    asyncio.run(store._create_tables())
    return " ".join(store._pool.statements)


def test_async_postgres_sessions_table_has_filter_and_order_indexes():
    joined = _postgres_ddl()
    assert "idx_praison_sessions_user ON praison_sessions(user_id)" in joined
    assert "idx_praison_sessions_agent ON praison_sessions(agent_id)" in joined
    assert (
        "idx_praison_sessions_updated ON praison_sessions(updated_at DESC)" in joined
    )


def test_async_postgres_messages_table_has_session_and_order_indexes():
    joined = _postgres_ddl()
    assert "idx_praison_messages_session ON praison_messages(session_id)" in joined
    assert "idx_praison_messages_created ON praison_messages(created_at DESC)" in joined
