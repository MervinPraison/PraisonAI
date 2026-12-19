"""User-scoped recall must not depend on a fixed global top-N window.

``search_user_memory`` used to fetch the global top 20 long-term hits and only
then keep the target user's rows, so once 20+ other users' entries out-ranked
them, the user's own facts disappeared from ``search(user_id=...)`` and the
user section of the task context.
"""
import pytest

from praisonaiagents.memory.memory import Memory


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    return Memory(config={"provider": "sqlite"})


def test_user_fact_found_despite_many_higher_ranked_other_users(store):
    # The other users' rows contain the exact phrase, so they rank above alice.
    store.store_user_memory("alice", "alice favourite green colour")
    for i in range(60):
        store.store_user_memory(f"user{i}", f"user{i} favourite colour is blue")

    hits = store.search_user_memory("alice", "favourite colour", limit=1)
    assert [h["metadata"]["user_id"] for h in hits] == ["alice"]
    assert "green" in hits[0]["text"]

    via_search = store.search("favourite colour", user_id="alice")
    assert len(via_search) == 1 and "green" in via_search[0]["text"]


def test_user_scoped_recall_excludes_other_users(store):
    store.store_user_memory("alice", "alice likes tea")
    store.store_user_memory("bob", "bob likes tea")

    hits = store.search_user_memory("bob", "likes tea")
    assert [h["metadata"]["user_id"] for h in hits] == ["bob"]
