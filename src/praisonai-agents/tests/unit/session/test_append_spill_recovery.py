"""A refused append is salvaged and replayed by every store (Issue #8285).

Only ``DefaultSessionStore.add_message`` spilled a failed write. The stores that
append through ``_append_rows`` dropped the message, and the SQLite transcript
store, the gateway's default, never read a spill back.
"""

from contextlib import contextmanager

import pytest

from praisonaiagents.session import SqliteTranscriptStore
from praisonaiagents.session.hierarchy import HierarchicalSessionStore
from praisonaiagents.session.sqlite_store import SqliteSessionStore
from praisonaiagents.session.store import SessionMessage


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    path = tmp_path / "home"
    monkeypatch.setenv("PRAISONAI_HOME", str(path))
    monkeypatch.chdir(tmp_path)
    return path


@pytest.fixture(params=[HierarchicalSessionStore, SqliteTranscriptStore], ids=["hierarchy", "sqlite"])
def make_store(request, tmp_path):
    stores = []

    def create():
        stores.append(request.param(session_dir=str(tmp_path / "sessions")))
        return stores[-1]

    yield create
    for store in stores:
        conn = getattr(store, "_conn", None)
        if conn is not None:
            conn.close()


@contextmanager
def _failing(monkeypatch, store):
    """Refuse the durable write itself, below the locked read-modify-write."""
    name = "_write_row" if isinstance(store, SqliteTranscriptStore) else "_atomic_write_json"
    with monkeypatch.context() as patch:
        patch.setattr(store, name, lambda *args, **kwargs: False)
        yield


def _refuse(monkeypatch, store, *messages):
    with _failing(monkeypatch, store):
        for role, content in messages:
            assert store.add_message("s", role, content) is False


def _contents(store):
    return [m["content"] for m in store.get_chat_history("s")]


def _spills(home):
    return list((home / "state" / "session_spill").glob("*.json"))


def test_refused_message_is_replayed_once_after_a_restart(make_store, monkeypatch, home):
    store = make_store()
    assert store.add_message("s", "user", "question")
    _refuse(monkeypatch, store, ("assistant", "reply"))
    assert len(_spills(home)) == 1

    reopened = make_store()
    assert _contents(reopened) == ["question", "reply"]
    assert _spills(home) == []
    assert _contents(make_store()) == ["question", "reply"]


def test_first_message_of_a_session_is_recovered(make_store, monkeypatch):
    _refuse(monkeypatch, make_store(), ("user", "first"))
    assert _contents(make_store()) == ["first"]


def test_next_append_puts_salvaged_messages_first(make_store, monkeypatch, home):
    store = make_store()
    _refuse(monkeypatch, store, ("user", "one"), ("assistant", "two"))
    assert store.add_message("s", "user", "three")
    assert _spills(home) == []
    assert _contents(store) == ["one", "two", "three"]


def test_spill_stays_while_replay_is_refused(make_store, monkeypatch, home):
    store = make_store()
    assert store.add_message("s", "user", "question")
    _refuse(monkeypatch, store, ("assistant", "reply"))
    with _failing(monkeypatch, store):
        store.get_chat_history("s")
        assert len(_spills(home)) == 1
    assert _contents(store) == ["question", "reply"]


def test_spill_of_a_message_already_stored_is_dropped(make_store, home):
    store = make_store()
    assert store.add_message("s", "user", "hi")
    stored = store.get_session("s").messages[0]
    assert store._spill("s", [SessionMessage("user", "hi", timestamp=stored.timestamp)])
    assert _contents(store) == ["hi"]
    assert _spills(home) == []


@pytest.mark.parametrize("method", ["clear_session", "delete_session"])
def test_removed_history_does_not_come_back(make_store, monkeypatch, home, method):
    store = make_store()
    assert store.add_message("s", "user", "question")
    _refuse(monkeypatch, store, ("assistant", "reply"))
    assert getattr(store, method)("s")
    assert _spills(home) == []
    assert _contents(make_store()) == []


def test_clear_of_an_indexed_store_drops_its_spill(tmp_path, monkeypatch, home):
    store = SqliteSessionStore(session_dir=str(tmp_path / "indexed"))
    assert store.add_message("s", "user", "question")
    _refuse(monkeypatch, store, ("assistant", "reply"))
    assert store.clear_session("s")
    assert _contents(store) == [] and _spills(home) == []
    if store._conn is not None:
        store._conn.close()


def test_refused_batch_leaves_salvage_to_the_retry(make_store, monkeypatch, home):
    """The Agent repeats a refused batch one by one; it must not be stored twice."""
    store = make_store()
    with _failing(monkeypatch, store):
        assert store._append_messages("s", [{"role": "assistant", "content": "reply"}], {}) is False
    assert _spills(home) == []
