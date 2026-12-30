"""The mem0 calls of knowledge and memory work with mem0ai 0.1.x, 1.x and 2.x.

The stand-ins copy the call signatures of mem0ai 0.1.104, 1.0.0 and 2.2.1.
"""

import sys
import types

import pytest

from praisonaiagents.knowledge.adapters.mem0_adapter import Mem0Adapter
from praisonaiagents.memory.adapters.factories import mem0_added_id
from praisonaiagents.memory.memory import Memory

IDS = ("user_id", "agent_id", "run_id")


class _Store:
    def __init__(self, **kwargs):
        self.rows = []
        self.calls = []

    @classmethod
    def from_config(cls, config_dict):
        return cls()

    def add(self, messages, *, user_id=None, agent_id=None, run_id=None, metadata=None, infer=True):
        ids = {k: v for k, v in zip(IDS, (user_id, agent_id, run_id)) if v is not None}
        if not ids:
            raise ValueError("At least one of 'user_id', 'agent_id', or 'run_id' must be provided.")
        text = messages if isinstance(messages, str) else messages[0]["content"]
        # mem0 2.x drops ids that are given as metadata, so the stand-ins keep them apart too.
        kept = {k: v for k, v in (metadata or {}).items() if k not in IDS}
        row = {"id": f"m{len(self.rows) + 1}", "memory": text, "score": 0.9, "metadata": kept or None, **ids}
        self.rows.append(row)
        return {"results": [{"id": row["id"], "memory": text, "event": "ADD"}]}

    def _find(self, scope, limit):
        scope = {k: v for k, v in scope.items() if v is not None}
        self.calls.append((scope, limit))
        if not any(scope.get(k) for k in IDS):
            raise ValueError("filters must contain at least one of: user_id, agent_id, run_id.")
        return {"results": [r for r in self.rows if all(
            r.get(k, (r["metadata"] or {}).get(k)) == v for k, v in scope.items())][:limit]}


class Mem0V01(_Store):
    def search(self, query, *, user_id=None, agent_id=None, run_id=None, limit=100, filters=None):
        return self._find({**dict(zip(IDS, (user_id, agent_id, run_id))), **(filters or {})}, limit)

    def get_all(self, *, user_id=None, agent_id=None, run_id=None, filters=None, limit=100):
        return self._find({**dict(zip(IDS, (user_id, agent_id, run_id))), **(filters or {})}, limit)

    def update(self, memory_id, data):
        self.rows[0]["memory"] = data
        return {"message": "Memory updated successfully!"}


class Mem0V1(Mem0V01):
    def search(self, query, *, user_id=None, agent_id=None, run_id=None, limit=100, filters=None,
               threshold=None, rerank=True):
        return super().search(query, user_id=user_id, agent_id=agent_id, run_id=run_id, limit=limit, filters=filters)


class Mem0V2(_Store):
    def _check(self, kwargs):
        if set(IDS) & set(kwargs):
            raise ValueError("Top-level entity parameters are not supported. Use filters instead.")

    def search(self, query, *, top_k=20, filters=None, threshold=0.1, rerank=False, **kwargs):
        self._check(kwargs)
        return self._find(filters or {}, top_k)

    def get_all(self, *, filters=None, top_k=20, show_expired=False, **kwargs):
        self._check(kwargs)
        return self._find(filters or {}, top_k)

    def update(self, memory_id, text=None, metadata=None, expiration_date=None, data=None):
        self.rows[0].update(memory=text, metadata=metadata)
        return {"message": "Memory updated successfully!"}


class Mem0V2Hosted(Mem0V2):
    """MemoryClient of 2.x: the names are hidden behind ``options`` and ``**kwargs``."""

    def search(self, query, options=None, **kwargs):
        self._check(kwargs)
        assert "limit" not in kwargs
        return self._find(kwargs.get("filters") or {}, kwargs.get("top_k"))

    def get_all(self, options=None, **kwargs):
        self._check(kwargs)
        return self._find(kwargs.get("filters") or {}, kwargs.get("page_size"))


ALL = [Mem0V01, Mem0V1, Mem0V2, Mem0V2Hosted]


@pytest.fixture(params=ALL, ids=lambda c: c.__name__)
def mem0(request, monkeypatch):
    module = types.ModuleType("mem0")
    module.Memory = module.MemoryClient = request.param
    monkeypatch.setitem(sys.modules, "mem0", module)
    return request.param


@pytest.fixture
def memory(mem0, tmp_path):
    return Memory({"provider": "mem0", "config": {"api_key": "unused"},
                   "short_db": str(tmp_path / "s.db"), "long_db": str(tmp_path / "l.db")})


def test_knowledge_finds_what_it_stored(mem0):
    adapter = Mem0Adapter()
    added = adapter.add("Refunds take 14 days.", user_id="alice", metadata={"page": 1})
    assert (added.success, added.id) == (True, "m1")
    for found in (adapter.search("refunds", user_id="alice", limit=3), adapter.get_all(user_id="alice", limit=3)):
        assert [r.text for r in found.results] == ["Refunds take 14 days."], found.metadata
        assert found.results[0].metadata == {"page": 1, "user_id": "alice"}
    assert adapter.memory.calls == [({"user_id": "alice"}, 3)] * 2
    assert adapter.search("refunds", user_id="bob").results == []


def test_filters_of_the_caller_are_kept_and_cannot_change_the_scope(mem0):
    adapter = Mem0Adapter()
    adapter.add("one", user_id="alice", metadata={"page": 1})
    adapter.add("two", user_id="alice", metadata={"page": 2})
    adapter.add("three", user_id="bob", metadata={"page": 2})
    found = adapter.search("x", user_id="alice", filters={"page": 2}).results
    assert [r.text for r in found] == ["two"]


def test_update_keeps_the_metadata_or_says_that_it_cannot(mem0, caplog):
    adapter = Mem0Adapter()
    item = adapter.add("old", user_id="alice", metadata={"page": 1}).id
    assert adapter.update(item, "new", metadata={"page": 2}).success
    row = adapter.memory.rows[0]
    assert row["memory"] == "new"
    if issubclass(mem0, Mem0V2):
        assert row["metadata"] == {"page": 2}
    else:
        assert "cannot change metadata" in caplog.text


@pytest.mark.parametrize("answer, expected", [
    ({"results": [{"id": "a", "event": "ADD"}, {"id": "b", "event": "ADD"}]}, "a"),
    ({"results": [{"id": "a", "event": "DELETE"}, {"id": "b", "event": "UPDATE"}]}, "b"),
    ({"results": []}, ""),
    ([{"id": "a"}], "a"),
    ({"id": "a"}, "a"),
    ({"status": "PENDING", "event_id": "e"}, ""),
    (None, ""),
])
def test_id_of_an_added_entry(answer, expected):
    assert mem0_added_id(answer) == expected


@pytest.mark.parametrize("search", ["search_long_term", "search_short_term"])
def test_memory_finds_what_it_stored(memory, search):
    assert memory.store_long_term("Likes tea", metadata={"user_id": "alice", "topic": "drinks"}) == "m1"
    found = getattr(memory, search)("tea", user_id="alice")
    assert [(r["text"], r["metadata"]["topic"]) for r in found] == [("Likes tea", "drinks")]
    assert getattr(memory, search)("tea", user_id="bob") == []


def test_memory_without_a_user_uses_one_shared_scope(memory):
    memory.store_long_term("Likes tea")
    assert [r["text"] for r in memory.search_long_term("tea")] == ["Likes tea"]
    assert [r["text"] for r in memory.get_all_memories()] == ["Likes tea"]


def test_user_memory_and_generic_search_return_records(memory):
    memory.store_user_memory("alice", "Likes tea")
    assert [r["text"] for r in memory.search_user_memory("alice", "tea")] == ["Likes tea"]
    assert [r["text"] for r in memory.search("tea", user_id="alice")] == ["Likes tea"]
    assert memory.search("tea", user_id="bob") == []


def test_a_named_owner_sees_only_their_own_entries(memory):
    memory.store_long_term("Shared", metadata={"user_id": "praison"})
    memory.owner_id = "alice"
    assert memory.search_long_term("tea") == [] and memory.get_all_memories() == []
    memory.store_long_term("Likes tea")
    assert [r["text"] for r in memory.search_long_term("tea")] == ["Likes tea"]
    assert [r["text"] for r in memory.get_all_memories()] == ["Likes tea"]


@pytest.mark.parametrize("scope", [
    {"user_id": "alice"}, {"filters": {"user_id": "alice"}}, {"agent_id": "a1"}, {"filters": {"agent_id": "a1"}}])
def test_an_id_from_the_caller_replaces_the_default_user(memory, scope):
    memory.mem0_client.add("Likes tea", user_id="alice", agent_id="a1")
    memory.store_long_term("Shared")
    adapter = memory.memory_adapter
    for found in (memory.search("tea", **scope), adapter.search_long_term("tea", **scope),
                  adapter.get_all_memories(**scope)):
        assert [r["text"] for r in found] == ["Likes tea"]
