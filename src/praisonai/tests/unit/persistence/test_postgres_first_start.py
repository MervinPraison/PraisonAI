"""Several processes may open an empty PostgreSQL database at the same moment.

``CREATE TABLE IF NOT EXISTS`` fails in the slower process with
unique_violation, because PostgreSQL does not serialize these statements.
"""
import asyncio
import sys
from types import SimpleNamespace

import pytest

from praisonai.persistence.conversation.async_postgres import AsyncPostgresConversationStore
from praisonai.persistence.conversation.postgres import PostgresConversationStore


class PgError(Exception):
    def __init__(self, code, attribute):
        super().__init__(code)
        setattr(self, attribute, code)


class AsyncPool:
    """Every CREATE TABLE fails ``failures`` times, as in the slower process."""

    def __init__(self, code="23505", failures=1):
        self.code, self.failures, self.tried, self.done = code, failures, {}, []

    def acquire(self):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def execute(self, sql):
        sql = " ".join(sql.split())
        self.tried[sql] = self.tried.get(sql, 0) + 1
        if sql.startswith("CREATE TABLE") and self.tried[sql] <= self.failures:
            raise PgError(self.code, "sqlstate")
        self.done.append(sql)


def _init(pool, monkeypatch, **options):
    async def create_pool(*args, **kwargs):
        return pool

    monkeypatch.setitem(sys.modules, "asyncpg", SimpleNamespace(create_pool=create_pool))
    store = AsyncPostgresConversationStore(**options)
    asyncio.run(store.init())
    return store


@pytest.mark.parametrize("code", ["23505", "42P07"])
def test_async_store_opens_when_another_process_wins(code, monkeypatch):
    pool = AsyncPool(code)
    _init(pool, monkeypatch)
    assert sum(sql.startswith("CREATE TABLE") for sql in pool.done) == 2
    assert sum(sql.startswith("CREATE INDEX") for sql in pool.done) == 5


@pytest.mark.parametrize("code, failures, tried", [
    ("42501", 1, 1),  # no permission: a second attempt cannot help
    ("23505", 9, 2),  # never more than one more attempt
])
def test_async_store_reports_a_real_error(code, failures, tried, monkeypatch):
    pool = AsyncPool(code, failures)
    with pytest.raises(PgError):
        _init(pool, monkeypatch)
    assert list(pool.tried.values()) == [tried]


def test_async_store_sends_no_ddl_when_asked_not_to(monkeypatch):
    pool = AsyncPool("42501", 9)
    store = _init(pool, monkeypatch, auto_create_tables=False)
    assert pool.tried == {}
    assert store._initialized


class SyncStore(PostgresConversationStore):
    """The store without psycopg2: statements go into a list."""

    schema, _serverless, _transient_errors = "public", False, ()
    _sessions_ddl, _messages_ddl = "sessions", "messages"
    _session_indexes, _message_indexes = ["index"], []

    def __init__(self, code):
        self.code, self.failed, self.log = code, 0, []

    def _get_conn(self):
        return self

    def _put_conn(self, conn, close=False):
        pass

    def commit(self):
        self.log.append("commit")

    def rollback(self):
        self.log.append("rollback")

    def _execute(self, conn, sql, params=()):
        if sql == "sessions" and not self.failed:
            self.failed = 1
            raise PgError(self.code, "pgcode")
        self.log.append(sql)


def test_sync_store_opens_when_another_process_wins():
    store = SyncStore("23505")
    store._create_tables()
    schema = "CREATE SCHEMA IF NOT EXISTS public"
    assert store.log == [schema, "rollback", schema, "sessions", "messages", "index", "commit"]


def test_sync_store_reports_a_real_error():
    store = SyncStore("42501")
    with pytest.raises(PgError):
        store._create_tables()
    assert store.log[-1] == "rollback"
