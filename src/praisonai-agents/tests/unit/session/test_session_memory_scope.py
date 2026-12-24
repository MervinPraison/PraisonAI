"""``Session.search_memory`` finds what was stored through the same session's memory."""

import asyncio

import pytest

from praisonaiagents.memory.memory import Memory
from praisonaiagents.session import Session as _Session


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


def Session(memory_config=None, **kwargs):
    """A session on SQLite: the default store needs an embedding API once chromadb is installed."""
    return _Session(memory_config={"provider": "sqlite", **(memory_config or {})}, **kwargs)


def _texts(session, query, memory_type="long"):
    return [item.get("text") for item in session.search_memory(query, memory_type)]


@pytest.mark.parametrize("user_id", [None, "u1"])
@pytest.mark.parametrize("memory_type", ["long", "short"])
def test_direct_write_is_found_by_the_session_that_made_it(user_id, memory_type):
    session = Session(session_id="S", user_id=user_id)
    getattr(session.memory, f"store_{memory_type}_term")("apple pie recipe")
    assert _texts(session, "apple", memory_type) == ["apple pie recipe"]
    assert _texts(Session(session_id="S", user_id="other"), "apple", memory_type) == []


@pytest.mark.parametrize("memory_type", ["long", "short"])
def test_older_records_without_a_user(memory_type, caplog):
    """The default user still finds them; a named user is told that they exist."""
    session = Session(session_id="S")
    session.memory.owner_id = None  # as writes were made before
    getattr(session.memory, f"store_{memory_type}_term")("apple pie recipe")
    assert _texts(Session(session_id="S"), "apple", memory_type) == ["apple pie recipe"]
    assert _texts(Session(session_id="S", user_id="ann"), "apple", memory_type) == []
    assert "name no user" in caplog.text


def test_user_named_in_the_memory_config_is_the_sessions_user():
    session = Session(session_id="S", memory_config={"user_id": "alice"})
    session.memory.store_long_term("apple pie recipe")
    assert session.user_id == "alice" and _texts(session, "apple") == ["apple pie recipe"]


def test_record_naming_another_user_keeps_that_user():
    session = Session(session_id="S", user_id="u1")
    session.memory.store_long_term("apple tart", metadata={"user_id": "u2"})
    assert _texts(session, "apple") == []
    assert _texts(Session(session_id="S", user_id="u2"), "apple") == ["apple tart"]


def test_session_owner_changes_neither_the_store_nor_unscoped_reads(tmp_path):
    config = {"provider": "sqlite", "short_db": str(tmp_path / "s.db"), "long_db": str(tmp_path / "l.db")}
    Memory(config=config).store_long_term("apple older record")
    session = Session(session_id="S", user_id="u1", memory_config=config)
    assert [r["text"] for r in session.memory.search_long_term("apple")] == ["apple older record"]
    assert "user_id" not in session.memory_config


@pytest.mark.parametrize("write,memory_type", [
    ("store_short_term_async", "short"), ("store_long_term_async", "long"), ("store_short_term_structured", "short")])
def test_every_direct_writer_records_the_sessions_user(write, memory_type):
    session = Session(session_id="S", user_id="ann")
    stored = getattr(session.memory, write)("apple pie recipe", quality_score=9.0)
    if asyncio.iscoroutine(stored):
        asyncio.run(stored)
    assert _texts(session, "apple", memory_type) == ["apple pie recipe"]


@pytest.mark.parametrize("memory_type", ["long", "short"])
def test_older_records_are_found_behind_other_users_records(memory_type):
    session = Session(session_id="S")
    session.memory.owner_id = None
    store = getattr(session.memory, f"store_{memory_type}_term")
    for user in [*["ann"] * 6, None, *["bob"] * 6]:
        store("apple pie recipe", metadata={"user_id": user} if user else {"old": True})
    found = Session(session_id="S").search_memory("apple", memory_type)
    assert [item["metadata"].get("old") for item in found] == [True]


def test_a_cloned_session_agent_writes_for_the_same_user():
    session = Session(session_id="S", user_id="ann")
    clone = session.Agent(name="A").clone_for_channel()
    clone.store_memory("apple pie recipe", "long_term")
    assert clone._memory_instance is not session.memory
    assert _texts(session, "apple") == ["apple pie recipe"]
