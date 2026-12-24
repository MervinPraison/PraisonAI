"""Session searches use the user that the session's writes are stored under."""

import pytest

from praisonaiagents.knowledge import Knowledge
from praisonaiagents.memory.memory import Memory
from praisonaiagents.session import Session


@pytest.fixture
def sessions(tmp_path, monkeypatch):
    """Two users of one session id, on shared backends."""
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    knowledge = Knowledge({"vector_store": {"provider": "sqlite", "config": {"db_path": str(tmp_path / "kb.db")}}})
    memory = Memory({"provider": "none", "short_db": str(tmp_path / "s.db"), "long_db": str(tmp_path / "l.db")})
    pair = {user: Session(session_id="shared", user_id=user) for user in ("ann", "bob")}
    for session in pair.values():
        session._knowledge, session._memory = knowledge, memory
    return pair


def test_search_knowledge_returns_the_session_users_notes(sessions):
    for user, session in sessions.items():
        session.knowledge.store(f"office of {user}", user_id=user, agent_id="shared")
    found = sessions["ann"].search_knowledge("office")
    assert [item.text for item in found.results] == ["office of ann"]


def test_session_without_a_user_finds_knowledge_that_names_none(sessions):
    session = Session(session_id="solo")
    session._knowledge = sessions["ann"].knowledge
    session.knowledge.store("office of nobody", agent_id="solo")
    assert [item.text for item in session.search_knowledge("office").results] == ["office of nobody"]


@pytest.mark.parametrize("memory_type", ["short", "long"])
def test_search_memory_returns_the_session_users_notes(sessions, memory_type):
    for user, session in sessions.items():
        session.add_memory(f"office of {user}", memory_type)
    found = sessions["ann"].search_memory("office", memory_type)
    assert [item["text"] for item in found] == ["office of ann"]


@pytest.mark.parametrize("memory_type", ["short", "long"])
def test_session_user_wins_over_the_one_in_memory_config(tmp_path, monkeypatch, memory_type):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    session = Session(session_id="shared", user_id="bob", memory_config={
        "provider": "none", "user_id": "ann", "short_db": str(tmp_path / "s.db"), "long_db": str(tmp_path / "l.db")})
    getattr(session.memory, f"store_{memory_type}_term")("office of bob")
    assert [item["text"] for item in session.search_memory("office", memory_type)] == ["office of bob"]
