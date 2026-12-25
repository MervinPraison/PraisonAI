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
