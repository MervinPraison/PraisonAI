"""PostgreSQLStorageAdapter.list_keys treats the prefix as literal text."""

import sqlite3

import pytest


class _Pool:
    """Stand-in for psycopg2's pool backed by an in-memory SQLite table.

    SQLite's LIKE gives ``_`` and ``%`` the same wildcard meaning as
    PostgreSQL, so the query the adapter sends is run as written.
    """

    def __init__(self, keys):
        self.conn = sqlite3.connect(":memory:")
        self.conn.execute("CREATE TABLE praisonai_storage (key TEXT PRIMARY KEY)")
        self.conn.executemany(
            "INSERT INTO praisonai_storage VALUES (?)", [(k,) for k in keys]
        )

    def getconn(self):
        return self

    def putconn(self, conn):
        pass

    def cursor(self):
        pool = self

        class _Cursor:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def execute(self, sql, params=()):
                self._rows = pool.conn.execute(
                    sql.replace("%s", "?"), params
                ).fetchall()

            def fetchall(self):
                return self._rows

        return _Cursor()


@pytest.fixture
def adapter(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    from praisonai.storage.postgresql_adapter import PostgreSQLStorageAdapter

    def make(keys):
        store = PostgreSQLStorageAdapter()
        store._pool = _Pool(keys)
        return store

    return make


def test_underscore_in_prefix_is_not_a_wildcard(adapter):
    store = adapter(["user_1", "user_2", "userA1", "users"])
    assert store.list_keys("user_") == ["user_1", "user_2"]


def test_percent_and_backslash_in_prefix_are_literal(adapter):
    store = adapter(["50%_off", "50 off", "a\\b", "axb"])
    assert store.list_keys("50%") == ["50%_off"]
    assert store.list_keys("a\\") == ["a\\b"]


def test_empty_prefix_lists_all_keys(adapter):
    store = adapter(["b", "a_1"])
    assert store.list_keys() == ["a_1", "b"]
