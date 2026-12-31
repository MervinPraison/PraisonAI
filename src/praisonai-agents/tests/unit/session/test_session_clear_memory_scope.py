"""``Session.clear_memory`` deletes the memories of that session only (#8930)."""

from types import SimpleNamespace

import pytest

from praisonaiagents.memory.adapters.factories import _CHROMA_MEMORY_TIER
from praisonaiagents.memory.memory import Memory
from praisonaiagents.session import Session as _Session

TIERS = ("short", "long")


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


def Session(session_id, user_id=None, **memory_config):
    return _Session(session_id=session_id, user_id=user_id, memory_config={"provider": "sqlite", **memory_config})


def _stored(memory):
    return sorted((record["type"].split("_")[0], record["text"]) for record in memory.get_all_memories())


@pytest.mark.parametrize("memory_type,left", [("all", []), ("short", ["long"]), ("long", ["short"])])
def test_other_sessions_and_direct_users_of_the_store_keep_their_memories(memory_type, left):
    alice, bob, other = Session("sA", "alice"), Session("sB", "bob"), Memory({"provider": "sqlite"})
    for tier in TIERS:
        alice.add_memory("alice likes tea", tier)
        bob.add_memory("bob is allergic to peanuts", tier)
        getattr(other, f"store_{tier}_term")("unrelated record")

    alice.clear_memory(memory_type)

    assert [tier for tier, text in _stored(alice.memory) if text.startswith("alice")] == left
    on_disk = Session("sB", "bob")
    for tier in TIERS:
        assert [r["text"] for r in on_disk.search_memory("peanuts", tier)] == ["bob is allergic to peanuts"]
    assert [text for _, text in _stored(other)].count("unrelated record") == 2


def test_direct_and_agent_writes_of_the_session_are_cleared():
    session, other = Session("sA"), Session("sB")
    other.memory.store_long_term("kept")
    session.memory.store_long_term("direct", metadata={"score": float("nan")})  # SQLite's JSON reader refuses it
    session.memory.store_short_term_structured("structured", quality_score=1.0)
    agent = session.Agent(name="A")
    agent.store_memory("agent", "long_term")
    agent.clone_for_channel().store_memory("clone", "long_term")
    assert len(_stored(session.memory)) == 5
    session.clear_memory()
    assert _stored(session.memory) == [("long", "kept")]


def test_a_store_that_cannot_delete_by_session_is_not_emptied():
    session = Session("sA")

    def reset():
        raise AssertionError("emptied a shared store")

    session.memory.memory_adapter = SimpleNamespace(reset_short_term=reset, reset_long_term=reset)
    with pytest.raises(NotImplementedError, match="nothing was deleted"):
        session.clear_memory()


def test_an_in_memory_store_belongs_to_the_session():
    session = Session("sA", provider="in_memory")
    session.add_memory("alice likes tea", "short")
    session.add_memory("alice likes tea", "long")
    session.clear_memory("short")
    assert [r["type"] for r in session.memory.get_all_memories()] == ["long"]
    session.clear_memory()
    assert session.memory.get_all_memories() == []


class _Collection:
    def __init__(self, rows):
        self.rows = rows

    def get(self, where, include):
        found = {k: v for k, v in self.rows.items() if v and v.get("session_id") == where["session_id"]}
        return {"ids": list(found), "metadatas": list(found.values())}

    def delete(self, ids):
        for memory_id in ids:
            del self.rows[memory_id]


def _use_chroma(session, rows):
    session.memory.provider, session.memory.use_rag = "chroma", True
    session.memory.chroma_col = _Collection(rows)


def test_a_chroma_folder_that_the_caller_named_may_be_shared(tmp_path):
    session = Session("sA", rag_db_path=str(tmp_path / "shared"))
    rows = {
        "short": {"session_id": "sA", _CHROMA_MEMORY_TIER: "short"},
        "long": {"session_id": "sA", _CHROMA_MEMORY_TIER: "long"},
        "older": {"session_id": "sA"},
        "other": {"session_id": "sB", _CHROMA_MEMORY_TIER: "long"},
        "nobody": None,
    }
    _use_chroma(session, rows)
    session.clear_memory("short")
    assert sorted(rows) == ["long", "nobody", "older", "other"]
    session.clear_memory()
    assert sorted(rows) == ["nobody", "other"]


def test_the_sessions_own_chroma_folder_is_emptied(monkeypatch):
    """Also records that older versions stored without the session's id. A reset empties both tiers."""
    session, resets = Session("sA"), []
    rows = {tier: {"session_id": "sA", _CHROMA_MEMORY_TIER: tier} for tier in TIERS}
    _use_chroma(session, rows)
    for tier in TIERS:
        monkeypatch.setattr(session.memory, f"reset_{tier}_term", lambda tier=tier: resets.append(tier))
    session.clear_memory("short")
    assert (list(rows), resets) == (["long"], [])
    session.clear_memory()
    assert resets == ["short", "long"]


def test_an_unknown_tier_deletes_nothing():
    session = Session("sA")
    session.add_memory("alice likes tea")
    with pytest.raises(ValueError, match="short_term"):
        session.memory.delete_session_memories("sA", "short_term")
    assert _stored(session.memory) == [("long", "alice likes tea")]
