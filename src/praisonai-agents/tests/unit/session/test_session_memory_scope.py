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
    # a session without a named user writes no owner, as every session did before
    getattr(session.memory, f"store_{memory_type}_term")("apple pie recipe")
    assert _texts(Session(session_id="S"), "apple", memory_type) == ["apple pie recipe"]
    assert _texts(Session(session_id="S", user_id="ann"), "apple", memory_type) == []
    assert "name no user" in caplog.text


@pytest.mark.parametrize("memory_type", ["long", "short"])
def test_a_named_session_looks_for_records_without_a_user_once(memory_type, caplog, monkeypatch):
    getattr(Session(session_id="S").memory, f"store_{memory_type}_term")("apple pie recipe")
    session = Session(session_id="S", user_id="ann")
    name, searches = f"search_{memory_type}_term", []
    search = getattr(session.memory, name)
    monkeypatch.setattr(session.memory, name, lambda query, **kw: searches.append(kw) or search(query, **kw))
    for _ in range(3):
        assert _texts(session, "apple", memory_type) == []
    assert [kw.get("user_id") for kw in searches] == ["ann", None, "ann", "ann"]
    assert caplog.text.count("name no user") == 1


def test_user_named_only_in_the_memory_config():
    """The session keeps the default user, and finds what either of them stored."""
    session = Session(session_id="S", memory_config={"user_id": "alice"})
    session.memory.store_long_term("apple pie recipe")
    session.add_memory("apple tart recipe")
    assert session.user_id == "default_user"
    assert sorted(_texts(session, "apple")) == ["apple pie recipe", "apple tart recipe"]


def test_agent_of_a_named_session_recalls_only_that_users_records():
    for user in ("ann", "bob"):
        Session(session_id="S", user_id=user).add_memory(f"apple pie recipe of {user}")
    agent = Session(session_id="S", user_id="ann").Agent(name="A")
    for one in (agent, agent.clone_for_channel()):
        assert one.user_id == "ann"
        memory = one._memory_instance
        for context in (memory.get_context("apple"), str(memory.build_cache_optimized_context("apple"))):
            assert "of ann" in context and "of bob" not in context


def test_named_user_wins_over_the_config_in_every_context():
    Session(session_id="S", user_id="ann").add_memory("apple pie recipe of ann")
    session = Session(session_id="S", user_id="bob", memory_config={"user_id": "ann"})
    session.add_memory("apple pie recipe of bob")
    session.memory.store_entity("apple", "fruit", "owned by bob", "")
    memory = session.memory
    for context in (memory.get_context("apple"), str(memory.build_cache_optimized_context("apple"))):
        assert "of bob" in context and "of ann" not in context
    assert "owned by bob" in memory.search_entity("apple")[0]["text"]


def test_config_naming_the_default_user_finds_each_record_once():
    session = Session(session_id="S", memory_config={"user_id": "default_user"})
    session.add_memory("apple pie recipe")
    assert _texts(session, "apple") == ["apple pie recipe"]


def test_structured_write_for_another_user_is_that_users_record():
    session = Session(session_id="S", user_id="ann")
    session.memory.store_short_term_structured("apple tart", user_id="bob", quality_score=9.0, auto_promote=False)
    session.memory.store_short_term_structured("apple cake", {}, 9.0, "bob", False)
    assert _texts(session, "apple", "short") == []
    assert sorted(_texts(Session(session_id="S", user_id="bob"), "apple", "short")) == ["apple cake", "apple tart"]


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
