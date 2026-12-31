"""Rows of the async SQLite, Postgres and MySQL conversation stores.

The three stores run on an in-memory sqlite3 database behind small stand-ins
for aiosqlite, asyncpg and aiomysql, so every field makes a round trip.
"""

import asyncio
import re
import sqlite3

import pytest

from praisonai.persistence.conversation.async_mysql import AsyncMySQLConversationStore
from praisonai.persistence.conversation.async_postgres import AsyncPostgresConversationStore
from praisonai.persistence.conversation.async_sqlite import AsyncSQLiteConversationStore
from praisonai.persistence.conversation.base import ConversationMessage, ConversationSession

SCHEMA = """
    CREATE TABLE praison_sessions (extra TEXT, session_id TEXT PRIMARY KEY, user_id TEXT, agent_id TEXT,
        name TEXT, state TEXT, metadata TEXT, created_at REAL, updated_at REAL);
    CREATE TABLE praison_messages (extra TEXT, id TEXT PRIMARY KEY, session_id TEXT, role TEXT, content TEXT,
        tool_calls TEXT, tool_call_id TEXT, metadata TEXT, created_at REAL);
"""


class _AsyncContext:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class _Cursor(_AsyncContext):
    """aiomysql cursor (positional rows) and the result of an aiosqlite execute (named rows)."""

    def __init__(self, conn, cursor=None):
        self._conn = conn
        self._cursor = cursor

    def __await__(self):
        yield from ()
        return self

    async def execute(self, sql, params=()):
        self._cursor = self._conn.execute(sql.replace("%s", "?"), params)

    @property
    def rowcount(self):
        return self._cursor.rowcount

    async def fetchone(self):
        return self._cursor.fetchone()

    async def fetchall(self):
        return self._cursor.fetchall()


class _SQLiteConnection:
    def __init__(self, conn):
        conn.row_factory = sqlite3.Row
        self._conn = conn

    def execute(self, sql, params=()):
        return _Cursor(self._conn, self._conn.execute(sql, params))

    async def commit(self):
        self._conn.commit()


class _Pool(_AsyncContext):
    """asyncpg or aiomysql pool that is its own connection."""

    def __init__(self, conn):
        self._conn = conn

    def acquire(self):
        return self

    def cursor(self):
        return _Cursor(self._conn)

    def _run(self, sql, args):
        return self._conn.execute(re.sub(r"\$(\d+)", r"?\1", sql), args)

    async def execute(self, sql, *args):
        return f"{sql.split()[0]} {self._run(sql, args).rowcount}"

    async def fetchrow(self, sql, *args):
        return self._run(sql, args).fetchone()

    async def fetch(self, sql, *args):
        return self._run(sql, args).fetchall()


@pytest.fixture(params=["sqlite", "postgres", "mysql"])
def store(request):
    conn = sqlite3.connect(":memory:")
    conn.executescript(SCHEMA)
    if request.param == "sqlite":
        store = AsyncSQLiteConversationStore()
        store._conn = _SQLiteConnection(conn)
    elif request.param == "postgres":
        conn.row_factory = sqlite3.Row
        store = AsyncPostgresConversationStore()
        store._pool = _Pool(conn)
    else:
        store = AsyncMySQLConversationStore()
        store._pool = _Pool(conn)
    store._initialized = True
    yield store
    conn.close()


def _call(store, name, *args, **kwargs):
    return asyncio.run((getattr(store, f"async_{name}", None) or getattr(store, name))(*args, **kwargs))


def _session(session_id="s1", **values):
    return ConversationSession(**{
        "session_id": session_id, "user_id": "u1", "agent_id": "a1", "name": "Name",
        "state": {"step": [1, None]}, "metadata": {"lang": "தமிழ்"},
        "created_at": 10.0, "updated_at": 20.0, **values,
    })


@pytest.mark.parametrize("session", [
    _session(),
    ConversationSession(session_id="s1", created_at=1.0, updated_at=2.0),
])
def test_session_round_trip(store, session):
    _call(store, "create_session", session)
    assert _call(store, "get_session", "s1") == session
    assert _call(store, "list_sessions") == [session]
    assert _call(store, "get_session", "missing") is None


@pytest.mark.parametrize("message", [
    ConversationMessage(id="m1", role="tool", content="hi", tool_calls=[{"id": "c1"}], tool_call_id="c1",
                        metadata={"k": "v"}, created_at=1.0),
    ConversationMessage(id="m1", role="user", content=None, created_at=1.0),
])
def test_message_round_trip(store, message):
    _call(store, "add_message", "s1", message)
    assert message.session_id == "s1"
    assert _call(store, "get_messages", "s1") == [message]


def test_empty_values_come_back_as_none(store):
    _call(store, "create_session", _session(state={}, metadata={}))
    session = _call(store, "get_session", "s1")
    assert (session.state, session.metadata) == (None, None)


def test_update_session_saves_the_user_and_the_agent(store):
    session = _session(user_id=None, agent_id=None)
    _call(store, "create_session", session)
    session.user_id, session.agent_id = "alice", "bot"
    session.name, session.state = "Later", {"step": 2}
    _call(store, "update_session", session)
    assert _call(store, "get_session", "s1") == session
    assert _call(store, "list_sessions", user_id="alice", agent_id="bot") == [session]
    assert session.updated_at > 20.0


def test_update_session_changes_only_the_named_session(store):
    _call(store, "create_session", _session("s1"))
    _call(store, "create_session", _session("s2"))
    _call(store, "update_session", _session("s1", user_id="alice"))
    assert _call(store, "get_session", "s1").user_id == "alice"
    assert _call(store, "get_session", "s2") == _session("s2")


def test_async_mysql_delete_messages_with_an_empty_list_sends_no_statement():
    """MySQL rejects ``id IN ()``. SQLite accepts it, so the statements are recorded."""
    conn = sqlite3.connect(":memory:")
    conn.executescript(SCHEMA)
    conn.executemany("INSERT INTO praison_messages (id, session_id) VALUES (?, 's1')", [("m1",), ("m2",), ("m3",)])
    conn.commit()
    store = AsyncMySQLConversationStore()
    store._pool = _Pool(conn)
    store._initialized = True
    statements = []
    conn.set_trace_callback(statements.append)
    assert _call(store, "delete_messages", "s1", []) == 0
    assert statements == []
    assert _call(store, "delete_messages", "s1", ["m1"]) == 1
    assert _call(store, "delete_messages", "s1") == 2
    conn.close()
