"""Reads and writes of the Supabase and SurrealDB conversation stores on fake clients."""

import re
import sys
from types import SimpleNamespace

import pytest

from praisonai.persistence.conversation.base import ConversationMessage, ConversationSession


class _SupabaseQuery:
    """The part of the Supabase query builder that the store uses."""

    def __init__(self, rows):
        self._rows = rows
        self._run = None
        self._filters = []
        self._order = None
        self._range = None

    def insert(self, data):
        self._run = lambda _: self._rows.append(dict(data)) or [data]
        return self

    def select(self, _):
        self._run = lambda rows: rows
        return self

    def update(self, data):
        self._run = lambda rows: [row.update(data) or row for row in rows]
        return self

    def delete(self):
        self._run = lambda rows: [self._rows.remove(row) or row for row in rows]
        return self

    def _filter(self, test):
        self._filters.append(test)
        return self

    def eq(self, column, value):
        return self._filter(lambda row: row[column] == value)

    def in_(self, column, values):
        return self._filter(lambda row: row[column] in values)

    def lt(self, column, value):
        return self._filter(lambda row: row[column] < value)

    def gt(self, column, value):
        return self._filter(lambda row: row[column] > value)

    def order(self, column, desc=False):
        self._order = (column, desc)
        return self

    def range(self, first, last):
        self._range = slice(first, last + 1)
        return self

    def limit(self, count):
        self._range = slice(0, count)
        return self

    def execute(self):
        rows = [row for row in self._rows if all(test(row) for test in self._filters)]
        if self._order:
            rows.sort(key=lambda row: row[self._order[0]], reverse=self._order[1])
        return SimpleNamespace(data=self._run(rows[self._range] if self._range else rows))


class _SurrealClient:
    """Runs the few statements that the store sends, on lists of dicts. Blocking, like the released client."""

    def __init__(self, tables):
        self._tables = tables

    def use(self, *_):
        pass

    def close(self):
        pass

    def query(self, sql, params):
        table = re.search(r"praison_\w+", sql).group()
        if sql.startswith("CREATE"):
            self._tables[table].append({"id": "generated", **params["data"]})
            return self._tables[table][-1:]
        rows = [row for row in self._tables[table] if self._matches(row, sql, params)]
        if sql.startswith("DELETE"):
            for row in rows:
                self._tables[table].remove(row)
        elif sql.startswith("UPDATE"):
            assignments = re.findall(r"(\w+) = \$(\w+)", sql.split("WHERE")[0])
            for row in rows:
                row.update({column: params[name] for column, name in assignments})
        elif order := re.search(r"ORDER BY (\w+) (\w+)", sql):
            rows.sort(key=lambda row: row[order[1]], reverse=order[2] == "DESC")
        return rows

    @staticmethod
    def _matches(row, sql, params):
        tests = {
            "=": lambda left, right: left == right,
            "<": lambda left, right: left < right,
            ">": lambda left, right: left > right,
            "IN": lambda left, right: left in right,
        }
        conditions = re.findall(r"(\w+) (=|<|>|IN) \$(\w+)", sql.split("WHERE")[1]) if "WHERE" in sql else []
        return all(tests[test](row[column], params[name]) for column, test, name in conditions)


@pytest.fixture
def tables():
    return {"praison_sessions": [], "praison_messages": []}


@pytest.fixture(params=["supabase", "surrealdb"])
def store(request, monkeypatch, tables):
    if request.param == "supabase":
        client = SimpleNamespace(table=lambda name: _SupabaseQuery(tables[name]))
        monkeypatch.setitem(sys.modules, "supabase", SimpleNamespace(create_client=lambda *_: client, Client=object))
        from praisonai.persistence.conversation.supabase import SupabaseConversationStore
        return SupabaseConversationStore(url="https://x.supabase.co", key="key")
    monkeypatch.setitem(sys.modules, "surrealdb", SimpleNamespace(
        Surreal=lambda _: _SurrealClient(tables), RecordID=lambda table, key: key,
    ))
    from praisonai.persistence.conversation.surrealdb import SurrealDBConversationStore
    return SurrealDBConversationStore()


def _session(**values):
    return ConversationSession(**{
        "session_id": "s1", "user_id": "u1", "agent_id": "a1", "name": "Name",
        "state": {"step": 1}, "metadata": {}, "created_at": 10.0, "updated_at": 20.0, **values,
    })


def _message(message_id="m1", created_at=1.0, **values):
    return ConversationMessage(id=message_id, role="user", content="hi", created_at=created_at, **values)


def _without_id(row):
    return {key: value for key, value in row.items() if key != "id"}


def test_session_round_trip(store, tables):
    assert store.create_session(_session()) == _session()
    assert _without_id(tables["praison_sessions"][0]) == {
        "session_id": "s1", "user_id": "u1", "agent_id": "a1", "name": "Name",
        "state": {"step": 1}, "metadata": {}, "created_at": 10.0, "updated_at": 20.0,
    }
    assert store.get_session("s1") == _session()
    assert store.list_sessions(user_id="u1", agent_id="a1") == [_session()]
    assert store.get_session("missing") is None
    assert store.list_sessions(user_id="missing") == []


def test_update_session_leaves_created_at(store):
    store.create_session(_session())
    store.update_session(_session(name="New", state=None, created_at=99.0, updated_at=30.0))
    assert store.get_session("s1") == _session(name="New", state=None, updated_at=30.0)


def test_message_round_trip(store, tables):
    message = _message(session_id="other", tool_calls=[{"id": "c1"}], tool_call_id="c1", metadata={"k": "v"})
    assert store.add_message("s1", message).session_id == "s1"
    assert tables["praison_messages"] == [{
        "id": "m1", "session_id": "s1", "role": "user", "content": "hi", "tool_calls": [{"id": "c1"}],
        "tool_call_id": "c1", "metadata": {"k": "v"}, "created_at": 1.0,
    }]
    assert store.get_messages("s1") == [message]
    assert store.get_messages("missing") == []


def test_extra_columns_and_nulls_are_read(store, tables):
    empty = dict.fromkeys(("user_id", "agent_id", "name", "state", "metadata", "created_at"))
    tables["praison_sessions"].append({"session_id": "s1", "updated_at": 1.0, "id": "x", "team": "blue", **empty})
    assert store.get_session("s1") == ConversationSession(session_id="s1", created_at=None, updated_at=1.0)
    assert store.list_sessions() == [store.get_session("s1")]

    tables["praison_messages"].append({"id": "m1", "session_id": "s1", "role": "user", "created_at": 1.0, "team": "blue"})
    assert store.get_messages("s1") == [
        ConversationMessage(id="m1", session_id="s1", role="user", content="", created_at=1.0)
    ]


def test_delete_messages(store):
    for number in (1, 2, 3):
        store.add_message("s1", _message(f"m{number}", float(number)))
    assert store.delete_messages("s1", ["m1"]) == 1
    assert [message.id for message in store.get_messages("s1")] == ["m2", "m3"]
    assert store.delete_messages("s1") == 2
    assert store.get_messages("s1") == []


def test_empty_id_list_deletes_nothing(store):
    store.add_message("s1", _message())
    assert store.delete_messages("s1", []) == 0
    assert store.get_messages("s1") == [_message(session_id="s1")]
