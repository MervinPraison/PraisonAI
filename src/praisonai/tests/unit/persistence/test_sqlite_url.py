"""The documented ``sqlite:///file.db`` URL opens that file.

The URL used to reach ``sqlite3.connect`` unchanged, which fails with
"unable to open database file".
"""
import os

import pytest

from praisonai.persistence.registry import _sqlite_path


@pytest.mark.parametrize("url, path", [
    ("sqlite:///data.db", "data.db"),
    ("sqlite:///./data.db", "./data.db"),
    ("sqlite:////var/data.db", "/var/data.db"),
    ("SQLite:///data.db", "data.db"),
    ("sqlite://", ":memory:"),
    ("sqlite:///:memory:", ":memory:"),
    ("sqlite:///data.db?timeout=30", "data.db"),
    ("sqlite:////var/data.db?mode=ro&cache=shared", "/var/data.db"),
    ("sqlite:///rel/data.db?check_same_thread=false#frag", "rel/data.db"),
    ("sqlite:///C:/foo/bar.db?timeout=30", "C:/foo/bar.db"),
    ("sqlite:///:memory:?cache=shared", ":memory:"),
    ("sqlite://?mode=memory", ":memory:"),
    ("sqlite:///my%20dir/data.db?timeout=30", "my dir/data.db"),
    ("data.db", "data.db"),
    (None, None),
])
def test_sqlite_path(url, path):
    assert _sqlite_path(url) == path


@pytest.mark.parametrize("absolute", [False, True])
def test_db_keeps_messages_at_a_sqlite_url(absolute, tmp_path, monkeypatch):
    from praisonai.db.adapter import PraisonAIDB

    monkeypatch.chdir(tmp_path)
    url = f"sqlite:///{tmp_path}/chat.db" if absolute else "sqlite:///chat.db"
    db = PraisonAIDB(database_url=url)
    db.on_agent_start("agent", "s1")
    db.on_user_message("s1", "hi")
    db.close()

    assert os.path.exists(tmp_path / "chat.db")
    reopened = PraisonAIDB(database_url=url)
    history = reopened.on_agent_start("agent", "s1")
    reopened.close()
    assert [m.content for m in history] == ["hi"]


@pytest.mark.parametrize("backend", ["sqlite", "sync_sqlite", "async_sqlite"])
def test_every_sqlite_backend_takes_the_url(backend, tmp_path, monkeypatch):
    from praisonai.persistence.factory import create_conversation_store

    monkeypatch.chdir(tmp_path)
    store = create_conversation_store(backend, url="sqlite:///chat.db")
    assert store.path == "chat.db"


@pytest.mark.parametrize("backend", ["sqlite", "sync_sqlite"])
@pytest.mark.parametrize("url", ["sqlite://", "sqlite:///:memory:"])
def test_in_memory_store_keeps_its_data_for_every_thread(backend, url):
    from concurrent.futures import ThreadPoolExecutor

    from praisonai.persistence.conversation.base import ConversationMessage, ConversationSession
    from praisonai.persistence.factory import create_conversation_store

    store = create_conversation_store(backend, url=url)

    def talk(n):
        store.create_session(ConversationSession(session_id=f"s{n}"))
        store.add_message(f"s{n}", ConversationMessage(
            id=f"m{n}", session_id=f"s{n}", role="user", content=f"hi {n}"))

    talk(0)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(talk, range(1, 20)))
    assert len(store.list_sessions()) == 20
    assert [m.content for n in range(20) for m in store.get_messages(f"s{n}")] == [
        f"hi {n}" for n in range(20)]
    store.close()


@pytest.mark.parametrize("backend", ["sqlite", "sync_sqlite"])
def test_failed_write_leaves_an_in_memory_store_usable(backend):
    import sqlite3

    from praisonai.persistence.conversation.base import ConversationSession
    from praisonai.persistence.factory import create_conversation_store

    store = create_conversation_store(backend, url="sqlite://")
    store.create_session(ConversationSession(session_id="s"))
    with pytest.raises(sqlite3.IntegrityError):
        store.create_session(ConversationSession(session_id="s"))
    store.create_session(ConversationSession(session_id="t"))
    assert {s.session_id for s in store.list_sessions()} == {"s", "t"}
    store.close()


@pytest.mark.parametrize("absolute", [False, True])
def test_sqlite_url_query_options_are_not_part_of_filename(absolute, tmp_path, monkeypatch):
    from praisonai.db.adapter import PraisonAIDB

    monkeypatch.chdir(tmp_path)
    url = f"sqlite:///{tmp_path}/chat.db?timeout=30&cache=shared#frag" if absolute else "sqlite:///chat.db?timeout=30"
    db = PraisonAIDB(database_url=url)
    db.on_agent_start("agent", "s1")
    db.on_user_message("s1", "hello")
    db.close()

    assert (tmp_path / "chat.db").exists()
    assert not any("?" in name or "#" in name for name in os.listdir(tmp_path))

    # Opening without query options reads the exact same database file.
    plain_url = f"sqlite:///{tmp_path}/chat.db" if absolute else "sqlite:///chat.db"
    reopened = PraisonAIDB(database_url=plain_url)
    history = reopened.on_agent_start("agent", "s1")
    reopened.close()
    assert [m.content for m in history] == ["hello"]


@pytest.mark.parametrize("backend", ["sqlite", "sync_sqlite", "async_sqlite"])
def test_every_sqlite_backend_strips_query_options(backend, tmp_path, monkeypatch):
    from praisonai.persistence.factory import create_conversation_store

    monkeypatch.chdir(tmp_path)
    store = create_conversation_store(backend, url="sqlite:///chat.db?timeout=30&check_same_thread=false")
    assert store.path == "chat.db"
    assert not any("?" in name for name in os.listdir(tmp_path))
    if hasattr(store, "close") and backend != "async_sqlite":
        store.close()


@pytest.mark.parametrize("backend", ["sqlite", "sync_sqlite", "async_sqlite"])
@pytest.mark.parametrize("url", ["sqlite:///:memory:?cache=shared", "sqlite://?mode=memory"])
def test_in_memory_sqlite_url_with_options_creates_no_file(backend, url, tmp_path, monkeypatch):
    from praisonai.persistence.factory import create_conversation_store

    monkeypatch.chdir(tmp_path)
    store = create_conversation_store(backend, url=url)
    assert store.path == ":memory:"
    assert os.listdir(tmp_path) == []
    if hasattr(store, "close") and backend != "async_sqlite":
        store.close()
