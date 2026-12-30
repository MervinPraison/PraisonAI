"""``search`` and ``get_all`` of mem0 take other arguments in 2.x than in 1.x.

The stand-ins copy the signatures of mem0ai 0.1.0, 1.0.11 and 2.2.1 and refuse
what those refuse. The last test uses the installed package, if there is one.
"""

import functools

import pytest

from praisonaiagents.knowledge.adapters.mem0_adapter import Mem0Adapter
from praisonaiagents.memory.adapters import factories
from praisonaiagents.memory.adapters.factories import Mem0MemoryAdapter
from praisonaiagents.memory.memory import Memory as PraisonMemory

IDS = ("user_id", "agent_id", "run_id")
ROWS = [
    {"id": "1", "memory": "tea", "user_id": "ann", "agent_id": "a1"},
    {"id": "2", "memory": "cake", "user_id": "ann", "agent_id": "a2"},
    {"id": "3", "memory": "coffee", "user_id": "bob", "agent_id": "a1"},
]


def _rows(filters, limit):
    if not any(key in filters for key in IDS):
        raise ValueError("filters must contain at least one of: user_id, agent_id, run_id.")
    return {"results": [r for r in ROWS if all(r.get(k) == v for k, v in filters.items())][:limit]}


def _given(**ids):
    return {key: value for key, value in ids.items() if value}


def _refuse_ids(kwargs, name):
    if set(IDS) & set(kwargs):
        raise ValueError(f"Top-level entity parameters are not supported in {name}().")


class Memory01:
    def search(self, query, user_id=None, agent_id=None, run_id=None, limit=100, filters=None):
        return _rows({**(filters or {}), **_given(user_id=user_id, agent_id=agent_id, run_id=run_id)}, limit)["results"]

    def get_all(self, user_id=None, agent_id=None, run_id=None, limit=100):
        return _rows(_given(user_id=user_id, agent_id=agent_id, run_id=run_id), limit)["results"]


class Memory1:
    def search(self, query, *, user_id=None, agent_id=None, run_id=None, limit=100, filters=None,
               threshold=None, rerank=True):
        return _rows({**(filters or {}), **_given(user_id=user_id, agent_id=agent_id, run_id=run_id)}, limit)

    def get_all(self, *, user_id=None, agent_id=None, run_id=None, filters=None, limit=100):
        return _rows({**(filters or {}), **_given(user_id=user_id, agent_id=agent_id, run_id=run_id)}, limit)


class Memory2:
    def search(self, query, *, top_k=20, filters=None, threshold=0.1, rerank=False, explain=False,
               reference_date=None, show_expired=False, **kwargs):
        _refuse_ids(kwargs, "search")
        return _rows(filters or {}, top_k)

    def get_all(self, *, filters=None, top_k=20, show_expired=False, **kwargs):
        _refuse_ids(kwargs, "get_all")
        return _rows(filters or {}, top_k)


def _api_error_handler(func):  # mem0 wraps the methods of its client like this
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        return func(*args, **kwargs)
    return wrapper


class Client1:
    @_api_error_handler
    def search(self, query, **kwargs):
        self.sent = kwargs
        return _rows({k: v for k, v in kwargs.items() if k in IDS and v}, kwargs.get("limit"))

    @_api_error_handler
    def get_all(self, **kwargs):
        self.sent = kwargs
        return _rows({k: v for k, v in kwargs.items() if k in IDS and v}, kwargs.get("limit"))


class Client2:
    @_api_error_handler
    def search(self, query, options=None, **kwargs):
        _refuse_ids(kwargs, "search")
        self.sent = kwargs
        return _rows(kwargs.get("filters") or {}, kwargs.get("top_k"))

    @_api_error_handler
    def get_all(self, options=None, **kwargs):
        _refuse_ids(kwargs, "get_all")
        self.sent = kwargs
        return _rows(kwargs.get("filters") or {}, kwargs.get("page_size"))


def _knowledge(memory):
    adapter = Mem0Adapter(disable_telemetry=False)  # else it sets an environment variable
    adapter._memory = memory
    return adapter


def _memory_adapter(client):
    adapter = Mem0MemoryAdapter.__new__(Mem0MemoryAdapter)  # the constructor imports mem0
    adapter.mem0_client = client
    return adapter


def _texts(found):
    assert not (getattr(found, "metadata", None) or {}).get("error")
    return [row.text for row in found.results]


@pytest.mark.parametrize("version", [Memory1, Memory2])
def test_knowledge_search_finds_only_the_rows_of_the_scope(version):
    store = _knowledge(version())
    assert _texts(store.search("drink", user_id="ann")) == ["tea", "cake"]
    assert _texts(store.search("drink", user_id="ann", limit=1)) == ["tea"]
    assert _texts(store.search("drink", user_id="ann", agent_id="a2")) == ["cake"]
    assert _texts(store.search("drink", user_id="ann", filters={"memory": "cake"})) == ["cake"]
    assert _texts(store.search("drink", user_id="eve")) == []


@pytest.mark.parametrize("version", [Memory01, Memory1, Memory2])
def test_knowledge_get_all_lists_only_the_rows_of_the_scope(version):
    store = _knowledge(version())
    assert _texts(store.get_all(user_id="ann")) == ["tea", "cake"]
    assert _texts(store.get_all(user_id="ann", limit=1)) == ["tea"]
    assert _texts(store.get_all(agent_id="a1", run_id="")) == ["tea", "coffee"]
    assert _texts(store.get_all(user_id="eve")) == []


@pytest.mark.parametrize("version", [Memory1, Memory2])
def test_an_id_wins_over_the_same_id_in_the_filters(version):
    filters = {"user_id": "bob"}
    assert _texts(_knowledge(version()).search("drink", user_id="ann", filters=filters)) == ["tea", "cake"]
    assert filters == {"user_id": "bob"}  # the caller's own dictionary


@pytest.mark.parametrize("version", [Memory1, Memory2, Client1, Client2])
def test_memory_searches_of_a_named_user(version):
    adapter = _memory_adapter(version())
    memory = PraisonMemory.__new__(PraisonMemory)
    memory.use_mem0, memory.mem0_client, memory.cfg = True, adapter.mem0_client, {}
    for found in (
        memory.search_user_memory("ann", "drink", limit=1),
        memory.search("drink", user_id="ann", limit=1),
        adapter.search_long_term("drink", limit=1, user_id="ann"),
        adapter.get_all_memories(user_id="ann", limit=1),
    ):
        assert [row["text"] for row in found] == ["tea"]


def test_the_hosted_client_gets_the_names_of_its_own_version():
    old, new = Client1(), Client2()
    for client in (old, new):
        _memory_adapter(client).get_all_memories(user_id="ann", limit=7)
    assert old.sent == {"user_id": "ann", "limit": 7}
    assert new.sent == {"filters": {"user_id": "ann"}, "page_size": 7}
    _memory_adapter(new).search_long_term("drink", limit=7, user_id="ann")
    assert new.sent == {"filters": {"user_id": "ann"}, "top_k": 7}


def test_the_signature_is_read_once(monkeypatch):
    read = []
    signature = factories.inspect.signature
    monkeypatch.setattr(factories.inspect, "signature", lambda f: read.append(f) or signature(f))
    factories._mem0_limit_name.cache_clear()
    for _ in range(3):
        _knowledge(Memory2()).search("drink", user_id="ann")
    assert read == [Memory2.search]


def test_installed_mem0_stores_finds_and_lists_per_user(tmp_path, monkeypatch):
    monkeypatch.setenv("MEM0_TELEMETRY", "False")
    monkeypatch.setenv("MEM0_DIR", str(tmp_path / "mem0"))
    monkeypatch.setenv("OPENAI_API_KEY", "not-used")
    mem0 = pytest.importorskip("mem0")
    from mem0.utils.factory import EmbedderFactory

    newer = factories._mem0_limit_name(mem0.Memory.search)  # both classes changed in 2.0
    assert factories._mem0_limit_name(mem0.MemoryClient.search) == newer

    class Embedder:
        def embed(self, text, memory_action=None):
            return [1.0, float("tea" in text), 0.0, 0.0]

        def embed_batch(self, texts, memory_action=None):
            return [self.embed(text) for text in texts]

    monkeypatch.setattr(EmbedderFactory, "create", lambda *args, **kwargs: Embedder())
    store = Mem0Adapter(disable_telemetry=False, config={
        "vector_store": {"provider": "qdrant", "config": {
            "path": str(tmp_path / "qdrant"), "collection_name": "t", "embedding_model_dims": 4}},
        "history_db_path": str(tmp_path / "history.db"),
    })
    for user, text in (("ann", "ann likes tea"), ("bob", "bob likes tea")):
        assert store.add(text, user_id=user, infer=False).success
    for user, texts in (("ann", ["ann likes tea"]), ("bob", ["bob likes tea"]), ("eve", [])):
        assert _texts(store.search("who likes tea", user_id=user)) == texts
        assert _texts(store.get_all(user_id=user)) == texts
