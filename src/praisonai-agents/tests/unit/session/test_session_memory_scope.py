"""``Session.search_memory`` finds what was stored through the same session's memory."""

import pytest

from praisonaiagents.memory.memory import Memory
from praisonaiagents.session import Session


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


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
