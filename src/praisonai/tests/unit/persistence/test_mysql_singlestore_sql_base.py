"""Unit tests verifying MySQLConversationStore and SingleStoreConversationStore
converge onto _SQLConversationStoreBase while preserving dialect specifics (#7964).
"""

import json
import re
import sqlite3
import sys
import types
from typing import Any

import pytest

from praisonai.persistence.conversation._sql_base import _SQLConversationStoreBase
from praisonai.persistence.conversation.base import (
    ConversationMessage,
    ConversationSession,
)


def _translate_mysql_ddl_to_sqlite(sql: str) -> str:
    """Translate MySQL/SingleStore DDL and %s placeholders so SQLite executes real SQL."""
    translated = sql.replace("%s", "?")
    translated = re.sub(r"\)\s*ENGINE=InnoDB\s+DEFAULT\s+CHARSET=utf8mb4", ")", translated)
    # Remove MySQL/SingleStore inline INDEX / KEY lines inside CREATE TABLE
    lines = []
    for line in translated.splitlines():
        if re.match(r"^\s*(?:INDEX|KEY)\s+\w+\s*\(", line):
            continue
        lines.append(line)
    translated = "\n".join(lines)
    # Strip any trailing comma before closing paren after removing inline index lines
    translated = re.sub(r",\s*\)", "\n)", translated)
    return translated


class _FakeSQLiteCursor:
    def __init__(
        self,
        raw_conn: sqlite3.Connection,
        *,
        dictionary: bool = False,
        pre_decode_json: bool = False,
        executed: list[str],
        error_queue: list[Exception] | None = None,
    ):
        self._cur = raw_conn.cursor()
        self._dictionary = dictionary
        self._pre_decode_json = pre_decode_json
        self._executed = executed
        self._error_queue = error_queue
        self.closed = False

    @property
    def description(self):
        return self._cur.description

    @property
    def rowcount(self) -> int:
        return self._cur.rowcount

    def execute(self, sql: str, params: Any = ()):
        self._executed.append(sql)
        if self._error_queue:
            raise self._error_queue.pop(0)
        sqlite_sql = _translate_mysql_ddl_to_sqlite(sql)
        self._cur.execute(sqlite_sql, tuple(params) if params else ())

    def _convert_row(self, row: Any) -> Any:
        if row is None:
            return None
        cols = [d[0] for d in self._cur.description]
        if self._dictionary:
            data = dict(zip(cols, row))
            if self._pre_decode_json:
                for col in ("state", "metadata", "tool_calls"):
                    if col in data and isinstance(data[col], str):
                        data[col] = json.loads(data[col])
            return data
        return row

    def fetchone(self):
        return self._convert_row(self._cur.fetchone())

    def fetchall(self):
        return [self._convert_row(r) for r in self._cur.fetchall()]

    def close(self) -> None:
        self.closed = True
        self._cur.close()


class _FakeDBConn:
    def __init__(
        self,
        raw_conn: sqlite3.Connection,
        *,
        allow_dictionary: bool = True,
        pre_decode_json: bool = False,
        executed: list[str],
        error_queue: list[Exception] | None = None,
    ):
        self._raw = raw_conn
        self._allow_dictionary = allow_dictionary
        self._pre_decode_json = pre_decode_json
        self._executed = executed
        self._error_queue = error_queue
        self.close_calls = 0
        self.rollback_calls = 0

    def cursor(self, dictionary: bool = False):
        if dictionary and not self._allow_dictionary:
            raise TypeError("SingleStore cursor does not expect dictionary=True")
        return _FakeSQLiteCursor(
            self._raw,
            dictionary=dictionary,
            pre_decode_json=self._pre_decode_json,
            executed=self._executed,
            error_queue=self._error_queue,
        )

    def commit(self) -> None:
        self._raw.commit()

    def rollback(self) -> None:
        self.rollback_calls += 1
        self._raw.rollback()

    def close(self) -> None:
        self.close_calls += 1


def _install_fake_mysql(
    monkeypatch,
    *,
    pre_decode_json: bool = False,
    error_queue: list[Exception] | None = None,
    created_conns: list[_FakeDBConn] | None = None,
):
    raw = sqlite3.connect(":memory:")
    raw.execute("PRAGMA foreign_keys = ON")
    executed: list[str] = []
    pool_kwargs: dict = {}

    class OperationalError(Exception):
        pass

    class InterfaceError(Exception):
        pass

    class FakePool:
        def __init__(self, **kwargs):
            pool_kwargs.update(kwargs)

        def get_connection(self):
            conn = _FakeDBConn(
                raw,
                allow_dictionary=True,
                pre_decode_json=pre_decode_json,
                executed=executed,
                error_queue=error_queue,
            )
            if created_conns is not None:
                created_conns.append(conn)
            return conn

    mysql_pkg = types.ModuleType("mysql")
    connector_mod = types.ModuleType("mysql.connector")
    pooling_mod = types.ModuleType("mysql.connector.pooling")
    connector_mod.OperationalError = OperationalError
    connector_mod.InterfaceError = InterfaceError
    pooling_mod.MySQLConnectionPool = FakePool
    connector_mod.pooling = pooling_mod
    mysql_pkg.connector = connector_mod

    monkeypatch.setitem(sys.modules, "mysql", mysql_pkg)
    monkeypatch.setitem(sys.modules, "mysql.connector", connector_mod)
    monkeypatch.setitem(sys.modules, "mysql.connector.pooling", pooling_mod)
    return raw, executed, pool_kwargs


def _install_fake_singlestore(
    monkeypatch,
    *,
    error_queue: list[Exception] | None = None,
    created_conns: list[_FakeDBConn] | None = None,
):
    raw = sqlite3.connect(":memory:")
    # SingleStore does not enforce FK cascades.
    raw.execute("PRAGMA foreign_keys = OFF")
    executed: list[str] = []
    connect_calls: list[tuple] = []

    class OperationalError(Exception):
        pass

    class InterfaceError(Exception):
        pass

    def connect(*args, **kwargs):
        connect_calls.append((args, kwargs))
        conn = _FakeDBConn(
            raw,
            allow_dictionary=False,
            pre_decode_json=False,
            executed=executed,
            error_queue=error_queue,
        )
        if created_conns is not None:
            created_conns.append(conn)
        return conn

    s2_mod = types.ModuleType("singlestoredb")
    s2_mod.OperationalError = OperationalError
    s2_mod.InterfaceError = InterfaceError
    s2_mod.connect = connect

    monkeypatch.setitem(sys.modules, "singlestoredb", s2_mod)
    return raw, executed, connect_calls


def _exercise_full_crud(store, raw_conn: sqlite3.Connection, table_prefix: str = "praison_"):
    sess = ConversationSession(
        session_id="s1",
        user_id="u1",
        agent_id="a1",
        name="First",
        state={"step": 1},
        metadata={"tag": "alpha"},
        created_at=100.0,
        updated_at=100.0,
    )
    assert store.create_session(sess) is sess

    # Empty dict state/metadata preserved (not turned into None)
    sess2 = ConversationSession(
        session_id="s2",
        user_id="u2",
        agent_id="a1",
        name="Second",
        state={},
        metadata={},
        created_at=200.0,
        updated_at=200.0,
    )
    store.create_session(sess2)

    loaded = store.get_session("s1")
    assert loaded is not None
    assert loaded.session_id == "s1"
    assert loaded.state == {"step": 1}
    assert loaded.metadata == {"tag": "alpha"}
    assert store.get_session("missing") is None

    loaded2 = store.get_session("s2")
    assert loaded2 is not None
    assert loaded2.state == {}
    assert loaded2.metadata == {}

    sess.name = "Renamed"
    sess.state = {"step": 2}
    sess.updated_at = 150.0
    returned = store.update_session(sess)
    assert returned.updated_at == 150.0
    updated = store.get_session("s1")
    assert updated is not None
    assert updated.name == "Renamed"
    assert updated.state == {"step": 2}
    assert updated.updated_at == 150.0

    # Ordering respects caller-supplied updated_at (s2=200.0 ahead of s1=150.0)
    ordered = store.list_sessions(agent_id="a1")
    assert [s.session_id for s in ordered] == ["s2", "s1"]

    by_user = store.list_sessions(user_id="u1")
    assert [s.session_id for s in by_user] == ["s1"]
    by_agent = store.list_sessions(agent_id="a1", limit=1, offset=0)
    assert [s.session_id for s in by_agent] == ["s2"]
    with pytest.raises(ValueError):
        store.list_sessions(limit=-1)

    m1 = ConversationMessage(
        id="m1",
        session_id="s1",
        role="user",
        content="hi",
        tool_calls=[{"id": "tc1", "name": "search"}],
        metadata={"k": "v"},
        created_at=10.0,
    )
    m2 = ConversationMessage(
        id="m2",
        session_id="s1",
        role="assistant",
        content="hello",
        tool_calls=[],
        created_at=20.0,
    )
    m3 = ConversationMessage(
        id="m3",
        session_id="s1",
        role="user",
        content="bye",
        created_at=30.0,
    )
    store.add_message("s1", m1)
    store.add_message("s1", m2)
    store.add_message("s1", m3)

    all_msgs = store.get_messages("s1")
    assert [m.id for m in all_msgs] == ["m1", "m2", "m3"]
    assert all_msgs[0].tool_calls == [{"id": "tc1", "name": "search"}]
    assert all_msgs[0].metadata == {"k": "v"}
    assert all_msgs[1].tool_calls == []

    window = store.get_messages("s1", after=10.0, before=30.0)
    assert [m.id for m in window] == ["m2"]
    limited = store.get_messages("s1", limit=2)
    assert [m.id for m in limited] == ["m1", "m2"]
    with pytest.raises(ValueError):
        store.get_messages("s1", limit=-1)

    assert store.delete_messages("s1", []) == 0
    assert store.delete_messages("s1", ["m2"]) == 1
    assert [m.id for m in store.get_messages("s1")] == ["m1", "m3"]

    # Deleting session removes both session and child messages
    assert store.delete_session("s1") is True
    assert store.delete_session("s1") is False
    assert store.get_session("s1") is None
    remaining_msgs = raw_conn.execute(
        f"SELECT COUNT(*) FROM {table_prefix}messages WHERE session_id = 's1'"
    ).fetchone()[0]
    assert remaining_msgs == 0


class TestMySQLConversationStoreSQLBase:
    def test_inherits_sql_base_and_preserves_mysql_ddl_and_url_parsing(self, monkeypatch):
        raw, executed, pool_kwargs = _install_fake_mysql(monkeypatch)
        from praisonai.persistence.conversation.mysql import MySQLConversationStore

        assert issubclass(MySQLConversationStore, _SQLConversationStoreBase)
        assert MySQLConversationStore._json_type == "JSON"
        assert MySQLConversationStore._float_type == "DOUBLE"
        assert MySQLConversationStore._param == "%s"

        # CRUD methods come from _SQLConversationStoreBase, not hand-rolled copies
        for method in (
            "create_session",
            "get_session",
            "update_session",
            "delete_session",
            "list_sessions",
            "add_message",
            "get_messages",
            "delete_messages",
        ):
            assert method not in MySQLConversationStore.__dict__

        store = MySQLConversationStore(
            url="mysql://alice:secret@db.example.com:3307/mydb",
            table_prefix="app_",
            pool_size=8,
        )
        assert pool_kwargs == {
            "pool_name": "praison_mysql_pool",
            "pool_size": 8,
            "host": "db.example.com",
            "port": 3307,
            "database": "mydb",
            "user": "alice",
            "password": "secret",
        }
        assert store.sessions_table == "app_sessions"
        assert store.messages_table == "app_messages"

        # MySQL DDL keeps InnoDB + inline INDEX + FK cascade, and emits no CREATE INDEX IF NOT EXISTS
        assert any("ENGINE=InnoDB" in s and "INDEX idx_user" in s for s in executed)
        assert any("ON DELETE CASCADE" in s for s in executed)
        assert not any("CREATE INDEX IF NOT EXISTS" in s for s in executed)

        _exercise_full_crud(store, raw, table_prefix="app_")
        store.close()

    def test_handles_pre_decoded_json_dict_rows(self, monkeypatch):
        raw, _, _ = _install_fake_mysql(monkeypatch, pre_decode_json=True)
        from praisonai.persistence.conversation.mysql import MySQLConversationStore

        store = MySQLConversationStore()
        _exercise_full_crud(store, raw)

    def test_rejects_invalid_table_prefix_before_connecting(self, monkeypatch):
        _, _, pool_kwargs = _install_fake_mysql(monkeypatch)
        from praisonai.persistence.conversation.mysql import MySQLConversationStore

        with pytest.raises(ValueError):
            MySQLConversationStore(table_prefix="bad; DROP TABLE x--")
        assert pool_kwargs == {}

    def test_error_recovery_rolls_back_and_releases_pooled_connection(self, monkeypatch):
        error_queue: list[Exception] = []
        conns: list[_FakeDBConn] = []
        _install_fake_mysql(monkeypatch, error_queue=error_queue, created_conns=conns)
        import mysql.connector

        from praisonai.persistence.conversation.mysql import MySQLConversationStore

        store = MySQLConversationStore()
        op_err_count_before = len(conns)

        # Transient OperationalError releases the pooled connection without rolling back.
        error_queue.append(mysql.connector.OperationalError("lost connection"))
        with pytest.raises(mysql.connector.OperationalError, match="lost connection"):
            store.get_session("s1")
        op_conn = conns[-1]
        assert len(conns) == op_err_count_before + 1
        assert op_conn.close_calls == 1
        assert op_conn.rollback_calls == 0

        # Non-connection error rolls back and returns the pooled connection.
        error_queue.append(RuntimeError("constraint failure"))
        with pytest.raises(RuntimeError, match="constraint failure"):
            store.create_session(ConversationSession(session_id="s-bad"))
        rb_conn = conns[-1]
        assert rb_conn.rollback_calls == 1
        assert rb_conn.close_calls == 1

        # Subsequent call acquires a fresh connection from the pool and succeeds.
        sess = ConversationSession(session_id="s-ok", name="Recovered")
        store.create_session(sess)
        loaded = store.get_session("s-ok")
        assert loaded is not None and loaded.name == "Recovered"


class TestSingleStoreConversationStoreSQLBase:
    def test_inherits_sql_base_and_preserves_explicit_cascade_delete(self, monkeypatch):
        raw, executed, connect_calls = _install_fake_singlestore(monkeypatch)
        from praisonai.persistence.conversation.singlestore import (
            SingleStoreConversationStore,
        )

        assert issubclass(SingleStoreConversationStore, _SQLConversationStoreBase)
        assert SingleStoreConversationStore._json_type == "JSON"
        assert SingleStoreConversationStore._float_type == "DOUBLE"
        assert SingleStoreConversationStore._param == "%s"

        # Standard CRUD inherited; delete_session overridden for explicit child delete
        for method in (
            "create_session",
            "get_session",
            "update_session",
            "list_sessions",
            "add_message",
            "get_messages",
            "delete_messages",
        ):
            assert method not in SingleStoreConversationStore.__dict__
        assert "delete_session" in SingleStoreConversationStore.__dict__

        store = SingleStoreConversationStore(
            url="singlestoredb://u:p@s2.example.com:3306/db",
            table_prefix="s2_",
        )
        assert connect_calls == [(("singlestoredb://u:p@s2.example.com:3306/db",), {})]
        assert store.sessions_table == "s2_sessions"
        assert store.messages_table == "s2_messages"

        # SingleStore DDL keeps inline KEY indexes, no FK cascade, no CREATE INDEX IF NOT EXISTS
        assert any("KEY idx_user" in s for s in executed)
        assert not any("FOREIGN KEY" in s for s in executed)
        assert not any("CREATE INDEX IF NOT EXISTS" in s for s in executed)

        _exercise_full_crud(store, raw, table_prefix="s2_")
        store.close()
        assert store._conn is None

    def test_rejects_invalid_table_prefix_before_connecting(self, monkeypatch):
        _, _, connect_calls = _install_fake_singlestore(monkeypatch)
        from praisonai.persistence.conversation.singlestore import (
            SingleStoreConversationStore,
        )

        with pytest.raises(ValueError):
            SingleStoreConversationStore(table_prefix="bad; DROP--")
        assert connect_calls == []

    def test_operational_error_closes_connection_and_next_call_reconnects(
        self, monkeypatch
    ):
        error_queue: list[Exception] = []
        conns: list[_FakeDBConn] = []
        _, _, connect_calls = _install_fake_singlestore(
            monkeypatch, error_queue=error_queue, created_conns=conns
        )
        import singlestoredb

        from praisonai.persistence.conversation.singlestore import (
            SingleStoreConversationStore,
        )

        store = SingleStoreConversationStore()
        assert len(connect_calls) == 1
        first_conn = store._conn
        assert first_conn is conns[0]

        # OperationalError during an operation closes the broken connection and resets _conn.
        error_queue.append(singlestoredb.OperationalError("server has gone away"))
        with pytest.raises(
            singlestoredb.OperationalError, match="server has gone away"
        ):
            store.get_session("s1")
        assert first_conn.close_calls == 1
        assert first_conn.rollback_calls == 0
        assert store._conn is None

        # Next call reconnects transparently and succeeds.
        sess = ConversationSession(session_id="s1", name="AfterReconnect")
        store.create_session(sess)
        assert len(connect_calls) == 2
        second_conn = store._conn
        assert second_conn is not None and second_conn is not first_conn
        loaded = store.get_session("s1")
        assert loaded is not None and loaded.name == "AfterReconnect"

        # delete_session (SingleStore override) follows the same error recovery path.
        error_queue.append(singlestoredb.OperationalError("dropped mid-delete"))
        with pytest.raises(
            singlestoredb.OperationalError, match="dropped mid-delete"
        ):
            store.delete_session("s1")
        assert second_conn.close_calls == 1
        assert store._conn is None
        assert store.delete_session("s1") is True
        assert len(connect_calls) == 3

    def test_non_connection_error_rolls_back_without_closing_connection(
        self, monkeypatch
    ):
        error_queue: list[Exception] = []
        _, _, connect_calls = _install_fake_singlestore(
            monkeypatch, error_queue=error_queue
        )
        from praisonai.persistence.conversation.singlestore import (
            SingleStoreConversationStore,
        )

        store = SingleStoreConversationStore()
        conn = store._conn
        assert conn is not None
        assert len(connect_calls) == 1

        error_queue.append(RuntimeError("duplicate key"))
        with pytest.raises(RuntimeError, match="duplicate key"):
            store.create_session(ConversationSession(session_id="s-err"))

        assert conn.rollback_calls == 1
        assert conn.close_calls == 0
        assert store._conn is conn

        # Subsequent operations keep reusing the same live connection without reconnecting.
        store.create_session(ConversationSession(session_id="s-ok", name="KeptConn"))
        loaded = store.get_session("s-ok")
        assert loaded is not None and loaded.name == "KeptConn"
        assert len(connect_calls) == 1
        assert store._conn is conn


def test_registry_still_routes_mysql_and_singlestore(monkeypatch):
    import inspect

    _install_fake_mysql(monkeypatch)
    _install_fake_singlestore(monkeypatch)
    from praisonai.persistence.conversation.mysql import MySQLConversationStore
    from praisonai.persistence.conversation.singlestore import (
        SingleStoreConversationStore,
    )
    from praisonai.persistence.factory import create_conversation_store
    from praisonai.persistence.registry import get_default_registry

    assert _SQLConversationStoreBase._auto_touch_updated_at is True
    for cls in (MySQLConversationStore, SingleStoreConversationStore):
        params = inspect.signature(cls.__init__).parameters
        assert "max_retries" not in params
        assert "retry_delay" not in params

    registry = get_default_registry("conversation")
    registered = registry.list_registered()
    assert "mysql" in registered
    assert "singlestore" in registered

    mysql_store = create_conversation_store(backend="mysql", auto_create_tables=False)
    s2_store = create_conversation_store(backend="singlestore", auto_create_tables=False)
    assert isinstance(mysql_store, MySQLConversationStore)
    assert isinstance(s2_store, SingleStoreConversationStore)
