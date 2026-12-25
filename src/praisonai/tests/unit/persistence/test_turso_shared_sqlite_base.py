"""Turso's store on a plain sqlite3 connection, which returns tuple rows like libsql."""

import sqlite3
from types import SimpleNamespace

import pytest

from praisonai.persistence.conversation import turso
from praisonai.persistence.conversation.base import ConversationMessage, ConversationSession


class _Connection(sqlite3.Connection):
    """sqlite3 connection with the ``sync`` call that libsql adds."""

    syncs = 0

    def sync(self):
        self.syncs += 1


@pytest.fixture
def make_store(monkeypatch, tmp_path):
    monkeypatch.delenv("TURSO_DATABASE_URL", raising=False)
    monkeypatch.delenv("TURSO_AUTH_TOKEN", raising=False)
    monkeypatch.setattr(turso, "libsql", SimpleNamespace(
        connect=lambda path, **_: sqlite3.connect(path, factory=_Connection)
    ))
    stores = []

    def make(**kwargs):
        stores.append(turso.TursoConversationStore(local_path=str(tmp_path / "turso.db"), **kwargs))
        return stores[-1]

    yield make
    for store in stores:
        store.close()


@pytest.fixture
def store(make_store):
    return make_store()


def _session(session_id="s1", **values):
    return ConversationSession(**{
        "session_id": session_id, "user_id": "u1", "agent_id": "a1", "name": "Name",
        "state": {"step": 1}, "metadata": {"lang": "தமிழ்"},
        "created_at": 10.0, "updated_at": 20.0, **values,
    })


def _message(message_id, created_at, **values):
    return ConversationMessage(id=message_id, role="user", content="hi", created_at=created_at, **values)


def _ids(messages):
    return [message.id for message in messages]


def test_session_round_trip(store):
    assert store.create_session(_session()) == _session()
    assert store.get_session("s1") == _session()
    assert store.get_session("missing") is None


def test_update_session_keeps_the_given_time(store):
    store.create_session(_session())
    changed = _session(user_id="u2", agent_id=None, name="New", state=None, updated_at=30.0)
    assert store.update_session(changed).updated_at == 30.0
    assert store.get_session("s1") == changed


def test_message_round_trip(store):
    store.create_session(_session())
    message = _message(
        "m1", 1.0, session_id="other", tool_calls=[{"id": "c1"}], tool_call_id="c1", metadata={"k": "v"}
    )
    assert store.add_message("s1", message).session_id == "s1"
    assert store.get_messages("s1") == [message]


def test_list_sessions_filters_pages_and_orders(store):
    for number, user, agent in ((1, "u1", "a1"), (2, "u1", "a2"), (3, "u2", "a1")):
        store.create_session(_session(f"s{number}", user_id=user, agent_id=agent, updated_at=float(number)))

    def listed(**kwargs):
        return [session.session_id for session in store.list_sessions(**kwargs)]

    assert listed() == ["s3", "s2", "s1"]
    assert listed(user_id="u1") == ["s2", "s1"]
    assert listed(user_id="u1", agent_id="a2") == ["s2"]
    assert listed(limit=1, offset=1) == ["s2"]


def test_get_messages_window_and_limit(store):
    store.create_session(_session())
    for number in (3, 1, 2):
        store.add_message("s1", _message(f"m{number}", float(number)))

    assert _ids(store.get_messages("s1")) == ["m1", "m2", "m3"]
    assert _ids(store.get_messages("s1", limit=2)) == ["m1", "m2"]
    assert _ids(store.get_messages("s1", before=3.0, after=1.0)) == ["m2"]


def test_delete_messages_and_session(store):
    store.create_session(_session())
    for number in (1, 2, 3):
        store.add_message("s1", _message(f"m{number}", float(number)))

    assert store.delete_messages("s1", ["m1", "missing"]) == 1
    assert store.delete_messages("s1") == 2
    store.add_message("s1", _message("m4", 4.0))
    assert store.delete_session("s1") is True
    assert store.delete_session("s1") is False
    assert store.get_messages("s1") == []


def test_every_write_is_synced_and_no_read(make_store):
    store = make_store(url="libsql://db.turso.io", auth_token="token")
    conn = store._conn

    def syncs_of(call):
        before = conn.syncs
        call()
        return conn.syncs - before

    assert conn.syncs == 2  # connect and table creation
    assert syncs_of(lambda: store.create_session(_session())) == 1
    assert syncs_of(lambda: store.add_message("s1", _message("m1", 1.0))) == 1
    assert syncs_of(lambda: store.update_session(_session())) == 1
    assert syncs_of(lambda: (store.get_session("s1"), store.list_sessions(), store.get_messages("s1"))) == 0
    assert syncs_of(lambda: store.delete_messages("s1")) == 1
    assert syncs_of(lambda: store.delete_session("s1")) == 1


@pytest.mark.parametrize("kwargs", [{}, {"url": "libsql://db.turso.io", "auth_token": "t", "sync_on_write": False}])
def test_no_sync_on_write_when_local_or_switched_off(make_store, kwargs):
    store = make_store(**kwargs)
    before = store._conn.syncs
    store.create_session(_session())
    assert store._conn.syncs == before


def test_failed_sync_keeps_the_write(make_store, monkeypatch):
    store = make_store(url="libsql://db.turso.io", auth_token="token")

    def offline(self):
        raise RuntimeError("offline")

    monkeypatch.setattr(_Connection, "sync", offline)
    store.create_session(_session())
    assert store.get_session("s1") == _session()


def test_reads_tables_whose_columns_have_another_order(make_store, tmp_path):
    with sqlite3.connect(tmp_path / "turso.db") as conn:
        conn.execute(
            "CREATE TABLE praison_sessions (extra TEXT, updated_at REAL, created_at REAL, metadata TEXT, "
            "state TEXT, name TEXT, agent_id TEXT, user_id TEXT, session_id TEXT PRIMARY KEY)"
        )
    conn.close()
    store = make_store()
    store.create_session(_session())
    assert store.get_session("s1") == _session()
    assert store.list_sessions() == [_session()]


def test_empty_id_list_deletes_nothing(store):
    store.create_session(_session())
    store.add_message("s1", _message("m1", 1.0))
    assert store.delete_messages("s1", []) == 0
    assert _ids(store.get_messages("s1")) == ["m1"]


def test_empty_values_are_kept(store):
    store.create_session(_session(state={}, metadata={}))
    store.add_message("s1", _message("m1", 1.0, tool_calls=[], metadata={}))
    session = store.get_session("s1")
    message = store.get_messages("s1")[0]
    assert (session.state, session.metadata) == ({}, {})
    assert (message.tool_calls, message.metadata) == ([], {})


def test_zero_is_a_limit_and_a_time(store):
    store.create_session(_session())
    store.add_message("s1", _message("m1", -1.0))
    store.add_message("s1", _message("m2", 1.0))
    assert store.get_messages("s1", limit=0) == []
    assert _ids(store.get_messages("s1", before=0)) == ["m1"]
    assert _ids(store.get_messages("s1", after=0)) == ["m2"]


def test_empty_user_and_agent_are_filters(store):
    store.create_session(_session())
    assert store.list_sessions(user_id="") == []
    assert store.list_sessions(agent_id="") == []


def test_base_classes_are_importable_from_the_turso_module():
    assert turso.ConversationSession is ConversationSession
    assert turso.ConversationMessage is ConversationMessage
    assert issubclass(turso.TursoConversationStore, turso.ConversationStore)
