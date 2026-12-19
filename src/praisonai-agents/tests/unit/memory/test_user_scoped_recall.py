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


class LegacySearch:
    def search_long_term(self, query, limit=5):
        return [
            {"text": "Bob likes coffee", "metadata": {"user_id": "bob"}},
            {"text": "Alice likes tea", "metadata": {"user_id": "alice"}},
        ][:limit]


def test_user_scoped_recall_keeps_legacy_memory_override(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    class LegacyMemory(LegacySearch, Memory):
        pass

    memory = LegacyMemory(config={"provider": "sqlite", "db_path": str(tmp_path / "legacy.db")})
    assert [hit["text"] for hit in memory.search_user_memory("alice", "likes", limit=1)] == [
        "Alice likes tea",
    ]


def test_user_scoped_recall_keeps_legacy_adapter_signature(store):
    store.memory_adapter = LegacySearch()
    assert [hit["text"] for hit in store.search_user_memory("alice", "likes", limit=1)] == [
        "Alice likes tea",
    ]


def test_in_memory_user_recall_keeps_the_oversampled_window(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    memory = Memory(config={"provider": "in_memory"})
    for i in range(25):
        memory.store_user_memory("bob", f"bob likes tea {i}")
    memory.store_user_memory("alice", "alice likes tea")

    hits = memory.search_user_memory("alice", "likes tea")
    assert [hit["text"] for hit in hits] == ["alice likes tea"]
