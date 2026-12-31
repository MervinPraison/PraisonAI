"""Session.clear_memory() must only delete the calling session's rows (#8930 gap 2)."""

from __future__ import annotations

import pytest

from praisonaiagents.memory.memory import Memory
from praisonaiagents.session.api import Session

_SQLITE_CONFIG = {"provider": "sqlite"}


@pytest.fixture
def isolated_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_clear_memory_does_not_delete_other_sessions_or_users(isolated_cwd):
    alice = Session(session_id="sA", user_id="alice", memory_config=_SQLITE_CONFIG)
    bob = Session(session_id="sB", user_id="bob", memory_config=_SQLITE_CONFIG)
    alice_second = Session(session_id="sA2", user_id="alice", memory_config=_SQLITE_CONFIG)

    alice.add_memory("alice likes green tea")
    alice_second.add_memory("alice likes coffee")
    bob.add_memory("bob allergic to peanuts")

    alice.clear_memory()

    assert alice.search_memory("green tea") == []
    assert [r["text"] for r in bob.search_memory("peanuts")] == [
        "bob allergic to peanuts"
    ]
    assert [r["text"] for r in alice_second.search_memory("coffee")] == [
        "alice likes coffee"
    ]

    # The surviving memory must still be on disk after reopening the session.
    reopened_bob = Session(
        session_id="sB", user_id="bob", memory_config=_SQLITE_CONFIG
    )
    assert [r["text"] for r in reopened_bob.search_memory("peanuts")] == [
        "bob allergic to peanuts"
    ]


def test_clear_memory_respects_tier(isolated_cwd):
    session = Session(session_id="sA", user_id="alice", memory_config=_SQLITE_CONFIG)
    other = Session(session_id="sB", user_id="bob", memory_config=_SQLITE_CONFIG)
    session.add_memory("alice short", memory_type="short")
    session.add_memory("alice long", memory_type="long")
    other.add_memory("bob short", memory_type="short")
    other.add_memory("bob long", memory_type="long")

    session.clear_memory(memory_type="short")

    assert session.search_memory("alice short", memory_type="short") == []
    assert [
        r["text"] for r in session.search_memory("alice long", memory_type="long")
    ] == ["alice long"]
    assert [
        r["text"] for r in other.search_memory("bob short", memory_type="short")
    ] == ["bob short"]
    assert [r["text"] for r in other.search_memory("bob long", memory_type="long")] == [
        "bob long"
    ]


def test_clear_memory_keeps_unrelated_memory_records(isolated_cwd):
    session = Session(session_id="sA", user_id="alice", memory_config=_SQLITE_CONFIG)
    session.add_memory("alice note")
    shared = Memory(config=_SQLITE_CONFIG)
    shared.store_long_term("project-wide note", metadata={"user_id": "bob"})

    session.clear_memory()

    assert session.search_memory("alice note") == []
    assert any(
        r["text"] == "project-wide note"
        for r in shared.search_long_term("project-wide note", limit=10)
    )


def test_clear_memory_refuses_full_reset_on_unsupported_shared_adapter(isolated_cwd):
    class SharedAdapter:
        def __init__(self):
            self.reset_calls = 0

        def reset_short_term(self):
            self.reset_calls += 1

        def reset_long_term(self):
            self.reset_calls += 1

    adapter = SharedAdapter()
    session = Session(session_id="sA", user_id="alice", memory_config=_SQLITE_CONFIG)
    session.memory.memory_adapter = adapter

    with pytest.raises(RuntimeError, match="refusing to clear the shared store"):
        session.clear_memory()

    assert adapter.reset_calls == 0
