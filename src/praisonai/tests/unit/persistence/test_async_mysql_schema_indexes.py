"""Async MySQL conversation schema must carry the indexes its queries rely on.

``list_sessions`` orders by ``updated_at DESC`` and ``get_messages`` filters on
``session_id`` ordered by ``created_at``; the sync MySQL store indexes both, so
the async store must too (issue #7979, schema drift between MySQL stores).
"""

import asyncio

from praisonai.persistence.conversation.async_mysql import AsyncMySQLConversationStore


class _FakeCursor:
    def __init__(self, sink):
        self._sink = sink

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def execute(self, sql, params=None):
        self._sink.append(sql)


class _FakeConn:
    def __init__(self, sink):
        self._sink = sink

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def cursor(self):
        return _FakeCursor(self._sink)


class _FakePool:
    def __init__(self):
        self.statements = []

    def acquire(self):
        return _FakeConn(self.statements)


def _ddl():
    store = AsyncMySQLConversationStore()
    store._pool = _FakePool()
    asyncio.run(store._create_tables())
    sessions_sql, messages_sql = store._pool.statements
    return " ".join(sessions_sql.split()), " ".join(messages_sql.split())


def test_sessions_table_indexes_updated_at():
    sessions_sql, _ = _ddl()
    assert "INDEX idx_updated (updated_at DESC)" in sessions_sql
    # Existing index names are kept so current deployments are unaffected.
    assert "INDEX idx_user_id (user_id)" in sessions_sql
    assert "INDEX idx_agent_id (agent_id)" in sessions_sql


def test_messages_table_has_session_created_composite_index():
    _, messages_sql = _ddl()
    assert "INDEX idx_created (session_id, created_at)" in messages_sql
    assert "INDEX idx_session_id (session_id)" in messages_sql
