"""SurrealDBConversationStore with the real client. ``mem://`` runs the database in the process."""

import sys
import threading
from types import SimpleNamespace

import pytest

from praisonai.persistence import _surrealdb
from praisonai.persistence.conversation.base import ConversationMessage, ConversationSession


@pytest.fixture
def store():
    surrealdb = pytest.importorskip("surrealdb")
    from praisonai.persistence.conversation.surrealdb import SurrealDBConversationStore
    try:
        store = SurrealDBConversationStore(url="mem://")
    except surrealdb.errors.SurrealError as error:  # client 3.x needs surrealdb[embedded] for mem://
        pytest.skip(str(error))
    yield store
    store.close()


def _message(number, **values):
    return ConversationMessage(id=f"m-{number}", role="user", content="hi", created_at=float(number), **values)


def test_sessions(store):
    session = ConversationSession(session_id="s1", user_id="alice", state={"step": [1, {"a": "b"}]}, metadata={})
    store.create_session(session)
    store.create_session(ConversationSession(session_id="s2", user_id="bob"))
    assert store.get_session("s1") == session
    assert store.get_session("missing") is None
    assert [s.session_id for s in store.list_sessions(user_id="alice")] == ["s1"]
    assert len(store.list_sessions()) == 2

    session.name, session.state = "New", None
    store.update_session(session)
    assert store.get_session("s1") == session

    store.add_message("s1", _message(1))
    store.add_message("s2", _message(2))
    assert store.delete_session("s1") is True
    assert store.delete_session("s1") is False
    assert (store.get_session("s1"), store.get_messages("s1")) == (None, [])
    assert len(store.get_messages("s2")) == 1


def test_messages(store):
    first = _message(1, tool_calls=[{"id": "c1"}], tool_call_id="c1", metadata={"k": "v"})
    for message in (first, _message(2), _message(3)):
        store.add_message("s1", message)
    store.add_message("s2", _message(4))
    assert store.get_messages("s1")[0] == first
    assert [m.id for m in store.get_messages("s1", after=1.0, limit=1)] == ["m-2"]

    assert store.delete_messages("s1", []) == 0
    assert store.delete_messages("s1", ["m-1", "m-4", "missing"]) == 1
    assert [m.id for m in store.get_messages("s1")] == ["m-2", "m-3"]
    assert store.delete_messages("s1") == 2
    assert [m.id for m in store.get_messages("s2")] == ["m-4"]


def test_a_store_is_used_from_several_threads(store):
    threads = [threading.Thread(target=store.add_message, args=("s1", _message(n))) for n in range(20)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(store.get_messages("s1")) == 20


def test_rows_of_all_client_versions():
    rows = [{"id": "m1"}]
    version_2 = SimpleNamespace(query=lambda *_: rows)
    version_3 = SimpleNamespace(query=lambda *_: SimpleNamespace(execute=lambda: [rows]))
    assert _surrealdb.run(version_2, "SELECT") == _surrealdb.run(version_3, "SELECT") == rows


def test_error_text_of_client_1_raises():
    with pytest.raises(RuntimeError, match="already exists"):
        _surrealdb.run(SimpleNamespace(query=lambda *_: "Database record `t:m1` already exists"), "CREATE")


def test_sign_in_uses_the_names_of_the_current_client(monkeypatch):
    calls = []
    client = SimpleNamespace(
        signin=lambda values: calls.append(("signin", values)), use=lambda *names: calls.append(("use", *names)),
    )
    monkeypatch.setitem(sys.modules, "surrealdb", SimpleNamespace(Surreal=lambda url: client))
    assert _surrealdb.connect("ws://db", "n", "d", "app", "pw") is client
    assert calls == [("signin", {"username": "app", "password": "pw"}), ("use", "n", "d")]


def test_an_empty_database_reads_as_empty(store):
    assert store.get_session("s1") is None
    assert store.list_sessions() == []
    assert store.get_messages("s1") == []
    assert store.delete_messages("s1") == 0
    assert store.delete_session("s1") is False
