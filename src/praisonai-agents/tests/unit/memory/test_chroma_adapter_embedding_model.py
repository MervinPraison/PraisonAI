"""Chroma model selection and legacy-store compatibility without provider calls."""
import asyncio
import importlib
import sys
import types
from unittest.mock import Mock

import pytest

SMALL = "text-embedding-3-small"
LARGE = "text-embedding-3-large"


class _Collection:
    def __init__(self, metadata):
        self.metadata = metadata
        self.rows = []

    def add(self, documents, metadatas, ids, embeddings):
        if self.rows and len(embeddings[0]) != len(self.rows[0][3]):
            raise ValueError("embedding dimension differs from collection")
        if metadatas is None:
            metadatas = [None] * len(ids)
        assert all(row is None or row for row in metadatas)
        self.rows.extend(zip(ids, documents, metadatas, embeddings))

    @staticmethod
    def _matches(metadata, where):
        if not where:
            return True
        if "$and" in where:
            return all(_Collection._matches(metadata, part) for part in where["$and"])
        return all((metadata or {}).get(key) == value for key, value in where.items())

    def get(self, ids, where=None, include=None):
        matching = [row for row in self.rows if row[0] in ids and self._matches(row[2], where)]
        return {"ids": [row[0] for row in matching], "metadatas": [row[2] for row in matching]}

    def delete(self, ids, where=None):
        matched = self.get(ids=ids, where=where)["ids"]
        self.rows = [row for row in self.rows if row[0] not in matched]

    def query(self, query_embeddings, n_results, include=None, where=None):
        if self.rows and len(query_embeddings[0]) != len(self.rows[0][3]):
            raise ValueError("query dimension differs from collection")
        rows = [row for row in self.rows if self._matches(row[2], where)][:n_results]
        return {
            "ids": [[r[0] for r in rows]],
            "documents": [[r[1] for r in rows]],
            "metadatas": [[r[2] for r in rows]],
            "distances": [[0.0 for _ in rows]],
        }


@pytest.fixture
def embedded_with(monkeypatch, tmp_path):
    stores = {}

    class Client:
        def __init__(self, path, settings):
            self.collections = stores.setdefault(path, {})

        def get_collection(self, name):
            return self.collections[name]

        def create_collection(self, name, metadata=None):
            assert name not in self.collections
            collection = self.collections[name] = _Collection(metadata)
            return collection

        def get_or_create_collection(self, name, metadata):
            if name in self.collections:
                return self.collections[name]
            return self.create_collection(name, metadata)

        def delete_collection(self, name):
            del self.collections[name]

    chromadb = types.ModuleType("chromadb")
    chromadb.PersistentClient = Client
    config = types.ModuleType("chromadb.config")
    config.Settings = lambda **kwargs: kwargs
    chromadb.config = config
    monkeypatch.setitem(sys.modules, "chromadb", chromadb)
    monkeypatch.setitem(sys.modules, "chromadb.config", config)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / ".praisonai"))
    monkeypatch.chdir(tmp_path)

    models = []

    def fake_embedding(text, model=None, **kwargs):
        models.append(model)
        return types.SimpleNamespace(embeddings=[[0.1, 0.2, 0.3] if model == LARGE else [0.1, 0.2]])

    embedding_module = importlib.import_module("praisonaiagents.embedding")
    monkeypatch.setattr(embedding_module, "embedding", fake_embedding, raising=False)
    return models


def _memory(tmp_path, model=LARGE, provider="openai", **options):
    from praisonaiagents.memory.memory import Memory

    return Memory(config={
        "provider": "chroma",
        "rag_db_path": str(tmp_path / "chroma"),
        "embedder": {"provider": provider, "config": {"model": model}},
        **options,
    })


def test_configured_store_preserves_legacy_data_and_reopens(embedded_with, tmp_path):
    legacy = _memory(tmp_path, model=SMALL)
    legacy.store_long_term("legacy text")
    configured = _memory(tmp_path, chroma_use_configured_embedder=True)
    assert configured.search_long_term("legacy text") == []
    configured.store_long_term("configured text")
    reopened = _memory(tmp_path, chroma_use_configured_embedder=True)
    assert "configured text" in reopened.search_long_term("configured text")[0]["text"]
    assert "legacy text" in legacy.search_long_term("legacy text")[0]["text"]
    assert embedded_with == [SMALL, LARGE, LARGE, LARGE, LARGE, SMALL]


def test_legacy_model_routes_and_per_call_overrides_are_preserved(embedded_with, tmp_path):
    legacy = _memory(tmp_path, model="nomic-embed-text", provider="ollama")
    legacy.store_short_term("legacy text")
    assert legacy.search_short_term("legacy text")[0]["text"] == "legacy text"
    legacy.memory_adapter.store_long_term("explicit legacy override", embedding_model=None)
    legacy.memory_adapter.search_long_term("explicit legacy override", embedding_model="")
    assert embedded_with == [SMALL, "nomic-embed-text", None, ""]


def test_configured_model_is_routed_for_both_memory_tiers(embedded_with, tmp_path):
    memory = _memory(tmp_path, model="nomic-embed-text", provider="ollama", chroma_use_configured_embedder=True)
    memory.store_short_term("same model")
    assert memory.search_short_term("same model")[0]["text"] == "same model"
    memory.store_long_term("long term")
    assert memory.search_long_term("long term")
    assert embedded_with == ["ollama/nomic-embed-text"] * 4


def test_configured_collection_rejects_other_models_even_if_dimensions_match(embedded_with, tmp_path):
    memory = _memory(tmp_path, model="first-model", chroma_use_configured_embedder=True)
    memory.store_long_term("existing text")
    with pytest.raises(RuntimeError) as raised:
        _memory(tmp_path, model="second-model", chroma_use_configured_embedder=True)
    assert "different or unknown" in str(raised.value.__cause__)
    with pytest.raises(ValueError, match="must match"):
        memory.memory_adapter.store_long_term("other model", embedding_model="second-model")
    with pytest.raises(ValueError, match="must match"):
        memory.memory_adapter.search_long_term("other model", embedding_model=None)
    assert embedded_with == ["first-model"]


def test_unmarked_collection_is_never_adopted_as_configured(embedded_with, tmp_path):
    from praisonaiagents.memory.memory import Memory

    Memory(config={"provider": "chroma", "rag_db_path": str(tmp_path / "chroma" / "configured-embeddings-v1")})
    with pytest.raises(RuntimeError) as raised:
        _memory(tmp_path, chroma_use_configured_embedder=True)
    assert "different or unknown" in str(raised.value.__cause__)
    assert embedded_with == []


@pytest.mark.parametrize("tier", ["short", "long"])
def test_reset_recreates_model_bound_collection_and_refreshes_search(embedded_with, tmp_path, tier):
    memory = _memory(tmp_path, chroma_use_configured_embedder=True)
    memory.store_long_term("before reset")
    getattr(memory, f"reset_{tier}_term")()
    memory.store_long_term("after reset")
    results = getattr(memory, f"search_{tier}_term")("after reset")
    assert len(results) == 1 and "after reset" in results[0]["text"]
    assert embedded_with == [LARGE, LARGE, LARGE]


@pytest.mark.parametrize("tier", ["short", "long"])
def test_unavailable_configured_embedder_keeps_write_failure(embedded_with, tmp_path, tier, monkeypatch):
    memory = _memory(tmp_path, chroma_use_configured_embedder=True)

    def broken_embedding(*args, **kwargs):
        raise LookupError("embedder unavailable")

    embedding_module = importlib.import_module("praisonaiagents.embedding")
    monkeypatch.setattr(embedding_module, "embedding", broken_embedding)
    with pytest.raises(LookupError, match="embedder unavailable"):
        getattr(memory, f"store_{tier}_term")("fail")
    assert memory.chroma_col.rows == []


@pytest.mark.parametrize("tier", ["short", "long"])
def test_configured_async_writes_remain_in_chroma(embedded_with, tmp_path, tier, monkeypatch):
    memory = _memory(tmp_path, chroma_use_configured_embedder=True)
    fallback = Mock(return_value="sqlite-id")
    monkeypatch.setattr(memory._sqlite_adapter, f"store_{tier}_term", fallback)
    writer = getattr(memory, f"store_{tier}_term_async")

    ident = asyncio.run(writer(
        "configured async text", metadata={"origin": "test"}, quality_score=6.0,
        user_id="writer", embedding_model=LARGE,
    ))

    result, = getattr(memory, f"search_{tier}_term")("configured async text", user_id="writer")
    assert result["id"] == ident
    assert result["metadata"]["origin"] == "test"
    assert result["metadata"]["quality"] == 6.0
    fallback.assert_not_called()


@pytest.mark.parametrize("tier", ["short", "long"])
def test_configured_async_embedder_failure_reaches_caller(embedded_with, tmp_path, tier, monkeypatch):
    memory = _memory(tmp_path, chroma_use_configured_embedder=True)
    fallback = Mock(return_value="sqlite-id")
    monkeypatch.setattr(memory._sqlite_adapter, f"store_{tier}_term", fallback)
    embedding = importlib.import_module("praisonaiagents.embedding")
    monkeypatch.setattr(embedding, "embedding", Mock(side_effect=LookupError("embedder unavailable")))

    writer = getattr(memory, f"store_{tier}_term_async")
    with pytest.raises(LookupError, match="embedder unavailable"):
        asyncio.run(writer("configured async text", quality_score=9.0))

    assert memory.chroma_col.rows == []
    fallback.assert_not_called()


def test_configured_structured_write_returns_failure_without_fallback(embedded_with, tmp_path, monkeypatch):
    from praisonaiagents.memory.results import MemoryResultStatus

    memory = _memory(tmp_path, chroma_use_configured_embedder=True)
    fallback = Mock(return_value="sqlite-id")
    monkeypatch.setattr(memory._sqlite_adapter, "store_short_term", fallback)
    embedding = importlib.import_module("praisonaiagents.embedding")
    monkeypatch.setattr(embedding, "embedding", Mock(side_effect=LookupError("embedder unavailable")))

    result = memory.store_short_term_structured("configured structured text", quality_score=9.0)

    assert result.status is MemoryResultStatus.FAILED
    assert result.memory_id is None
    assert "embedder unavailable" in result.error_message
    assert memory.chroma_col.rows == []
    fallback.assert_not_called()


def test_configured_structured_write_returns_chroma_id(embedded_with, tmp_path, monkeypatch):
    from praisonaiagents.memory.results import MemoryResultStatus

    memory = _memory(tmp_path, chroma_use_configured_embedder=True)
    fallback = Mock(return_value="sqlite-id")
    monkeypatch.setattr(memory._sqlite_adapter, "store_short_term", fallback)

    result = memory.store_short_term_structured("configured structured text", user_id="writer", quality_score=6.0)

    assert result.status is MemoryResultStatus.SUCCESS
    found, = memory.search_short_term("configured structured text", user_id="writer")
    assert result.memory_id == found["id"]
    fallback.assert_not_called()


def test_legacy_async_long_term_keeps_sqlite_copy(embedded_with, tmp_path, monkeypatch):
    memory = _memory(tmp_path, model=SMALL)
    fallback = Mock(return_value="sqlite-id")
    monkeypatch.setattr(memory._sqlite_adapter, "store_long_term", fallback)

    ident = asyncio.run(memory.store_long_term_async("legacy async text", quality_score=6.0))

    result, = memory.search_long_term("legacy async text")
    assert result["id"] == ident
    fallback.assert_called_once()


def test_configured_long_term_search_never_reads_sqlite(embedded_with, tmp_path, monkeypatch):
    from praisonaiagents.memory.protocols import MemoryTrust

    memory = _memory(tmp_path, chroma_use_configured_embedder=True)
    sqlite_connection = Mock(side_effect=AssertionError("configured search accessed legacy SQLite"))
    monkeypatch.setattr(memory, "_get_ltm_conn", sqlite_connection)
    assert memory.search_long_term("configured text") == []

    expected = memory.store_long_term(
        "configured text", metadata={"team": "a", "quality": 8.0, "user_id": "writer"},
        trust=MemoryTrust.TRUSTED,
    )
    memory.store_long_term(
        "other team", metadata={"team": "b", "quality": 8.0, "user_id": "writer"},
        trust=MemoryTrust.TRUSTED,
    )
    memory.store_long_term(
        "untrusted text", metadata={"team": "a", "quality": 8.0, "user_id": "writer"},
        trust=MemoryTrust.UNTRUSTED,
    )
    memory.store_long_term(
        "low quality", metadata={"team": "a", "quality": 2.0, "user_id": "writer"},
        trust=MemoryTrust.TRUSTED,
    )
    found = memory.search_long_term(
        "configured text", user_id="writer", metadata_filter={"team": "a"},
        min_quality=7.0, min_trust=MemoryTrust.TRUSTED,
    )
    assert [row["id"] for row in found] == [expected]
    sqlite_connection.assert_not_called()


def test_agent_memory_config_opens_configured_chroma(embedded_with, tmp_path):
    from praisonaiagents import Agent, MemoryConfig

    agent = Agent(
        name="memory probe", instructions="Retain a test memory.", llm="gpt-4o-mini",
        memory=MemoryConfig(backend="chroma", config={
            "rag_db_path": str(tmp_path / "agent-chroma"),
            "embedder": {"provider": "openai", "config": {"model": LARGE}},
            "chroma_use_configured_embedder": True,
        }),
    )
    memory = agent._memory_instance
    assert memory.provider == "chroma"
    assert memory.memory_adapter.configured_embedding_model == LARGE

    agent.store_memory("configured Agent text")
    result, = memory.search_short_term("configured Agent text")
    assert result["text"] == "configured Agent text"
    assert embedded_with == [LARGE, LARGE]


@pytest.mark.parametrize("configured", [False, True])
def test_chroma_short_delete_entrypoints_remove_metadata_free_records(embedded_with, tmp_path, configured):
    memory = _memory(tmp_path, model=LARGE if configured else SMALL, chroma_use_configured_embedder=configured)
    first = memory.store_short_term("short term selected directly")
    second = memory.store_short_term("short term selected with tier")
    other = memory.store_long_term("unrelated long term")

    assert memory.delete_short_term(first) is True
    assert memory.delete_memory(second, memory_type="short_term") is True
    assert memory.delete_short_term(first) is False
    assert memory.delete_memory(second, memory_type="short_term") is False
    assert [row["id"] for row in memory.search_short_term("anything")] == [other]


@pytest.mark.parametrize("configured", [False, True])
def test_chroma_short_delete_is_scoped_and_keeps_legacy_sqlite_cleanup(embedded_with, tmp_path, configured):
    memory = _memory(
        tmp_path, model=LARGE if configured else SMALL, chroma_use_configured_embedder=configured,
        user_id="writer",
    )
    foreign = memory.store_short_term("other owner's Chroma row", metadata={"user_id": "other"})
    own = memory.store_short_term("writer's Chroma row")
    protocol = memory._sqlite_adapter.store_short_term("legacy protocol row", {"user_id": "writer"})
    foreign_sqlite = memory._sqlite_adapter.store_short_term("other legacy row", {"user_id": "other"})
    long_id = memory._sqlite_adapter.store_long_term("unrelated long row", {"user_id": "writer"})
    conn = memory._get_stm_conn()
    conn.execute("CREATE TABLE IF NOT EXISTS short_mem (id TEXT PRIMARY KEY, content TEXT, meta TEXT)")
    conn.execute("INSERT INTO short_mem VALUES (?, ?, ?)", ("legacy", "legacy direct row", '{"user_id":"writer"}'))
    conn.commit()

    assert memory.delete_short_term(foreign) is False
    assert memory.delete_memory(own, memory_type="short_term") is True
    assert memory.delete_short_term(foreign_sqlite) is False
    assert memory.delete_short_term("legacy") is True
    assert memory.delete_memory(protocol, memory_type="short_term") is True
    assert memory.delete_short_term(protocol) is False
    assert memory.chroma_col.get(ids=[foreign], include=[])["ids"] == [foreign]
    assert [row["id"] for row in memory._sqlite_adapter.search_short_term("")] == [foreign_sqlite]
    assert [row["id"] for row in memory._sqlite_adapter.search_long_term("")] == [long_id]


@pytest.mark.parametrize("configured", [False, True])
def test_chroma_delete_fails_closed_on_lookup_error(embedded_with, tmp_path, configured, monkeypatch):
    memory = _memory(tmp_path, model=LARGE if configured else SMALL, chroma_use_configured_embedder=configured)
    conn = memory._get_stm_conn()
    conn.execute("INSERT INTO short_mem VALUES (?, ?, ?, ?)", ("legacy", "legacy record", "{}", 0.0))
    conn.commit()
    with monkeypatch.context() as isolated:
        isolated.setattr(memory.chroma_col, "get", Mock(side_effect=RuntimeError("Chroma unavailable")))
        assert memory.delete_short_term("legacy") is False
        assert conn.execute("SELECT id FROM short_mem").fetchall() == [("legacy",)]
    assert memory.delete_short_term("legacy") is True
    assert memory.delete_short_term("legacy") is False


@pytest.mark.parametrize("tier", ["short", "long"])
def test_legacy_reset_refreshes_shared_chroma_delete_handle(embedded_with, tmp_path, tier):
    memory = _memory(tmp_path, model=SMALL)
    invalidated = memory.chroma_col
    memory.store_short_term("first collection")
    getattr(memory, f"reset_{tier}_term")()

    assert memory.chroma_col is memory.memory_adapter.collection
    assert memory.chroma_col is not invalidated
    new_id = memory.store_short_term("replacement collection")
    assert memory.delete_short_term(new_id) is True
    assert memory.search_short_term("replacement collection") == []



def test_memory_reset_still_delegates_without_chroma_state():
    from praisonaiagents.memory.memory import Memory

    memory = Memory.__new__(Memory)
    memory.memory_adapter = types.SimpleNamespace(reset_short_term=Mock(), reset_long_term=Mock())
    memory.reset_short_term()
    memory.reset_long_term()
    memory.memory_adapter.reset_short_term.assert_called_once_with()
    memory.memory_adapter.reset_long_term.assert_called_once_with()

@pytest.mark.parametrize("configured", [False, True])
def test_chroma_typed_deletion_preserves_disjoint_tiers(embedded_with, tmp_path, configured):
    model = LARGE if configured else SMALL
    memory = _memory(tmp_path, model=model, chroma_use_configured_embedder=configured)
    long_id = memory.store_long_term("long memory")
    short_id = memory.store_short_term("short memory")
    assert memory.delete_memory(long_id, memory_type="short_term") is False
    assert memory.delete_long_term(short_id) is False
    assert memory.delete_memories_matching("short memory", memory_type="short_term", limit=1) == 1
    assert memory.search_short_term("long memory")[0]["id"] == long_id
    assert memory.delete_long_term(long_id) is True


@pytest.mark.parametrize("configured", [False, True])
def test_chroma_unmarked_rows_are_not_typed_bulk_targets(embedded_with, tmp_path, configured):
    model = LARGE if configured else SMALL
    memory = _memory(tmp_path, model=model, chroma_use_configured_embedder=configured)
    original = "legacy-chroma"
    memory.chroma_col.add(documents=["legacy memory"], ids=[original], metadatas=None,
                          embeddings=[[0.1, 0.2, 0.3] if configured else [0.1, 0.2]])
    conn = memory._get_ltm_conn()
    conn.execute("INSERT INTO long_mem VALUES (?, ?, ?, ?)", (original, "legacy mirror", "{}", 0.0))
    conn.commit()
    assert memory.delete_short_term(original) is False
    assert memory.delete_memories_matching("legacy", memory_type="long_term") == 0
    if configured:
        assert memory.delete_long_term(original) is False
        assert memory.delete_memory(original) is True
    else:
        assert memory.delete_long_term(original) is True
    assert memory.chroma_col.get(ids=[original], include=[])["ids"] == []
    assert conn.execute("SELECT id FROM long_mem").fetchall() == []


def test_chroma_untyped_bulk_cleans_unmarked_rows_and_mirrors(embedded_with, tmp_path):
    memory = _memory(tmp_path, model=SMALL)
    ident = "legacy bulk id"
    memory.chroma_col.add(documents=["legacy data"], ids=[ident], metadatas=None, embeddings=[[0.1, 0.2]])
    conn = memory._get_ltm_conn()
    conn.execute("INSERT INTO long_mem VALUES (?, ?, ?, ?)", (ident, "legacy mirror", "{}", 0.0))
    conn.commit()
    assert memory.delete_memories_matching("legacy", limit=1) == 1
    assert memory.chroma_col.get(ids=[ident], include=[])["ids"] == []
    assert conn.execute("SELECT id FROM long_mem").fetchall() == []

@pytest.mark.parametrize("configured", [False, True])
def test_bulk_delete_uses_the_adapter_write_model(embedded_with, tmp_path, configured):
    memory = _memory(tmp_path, model=LARGE, chroma_use_configured_embedder=configured)
    expected = LARGE if configured else SMALL
    short_id = memory.store_short_term("short example")
    long_id = memory.store_long_term("long example")

    assert memory.delete_memories_matching("example", memory_type="short_term") == 1
    assert memory.delete_memories_matching("example", memory_type="long_term") == 1
    assert memory.chroma_col.get(ids=[short_id, long_id], include=[])["ids"] == []
    assert embedded_with == [expected] * 4


def test_legacy_bulk_delete_skips_other_models_and_unknown_model_rows(embedded_with, tmp_path):
    memory = _memory(tmp_path, model=SMALL)
    memory.owner_id = "writer"
    owner = {"user_id": "writer", "praisonai:record_embedding_model:v1": SMALL}
    override = memory.memory_adapter.store_short_term("override", metadata=owner, embedding_model="other-model")
    unknown = memory.memory_adapter.store_short_term("unknown", metadata=owner, embedding_model=None)
    default = memory.store_short_term("default")

    assert memory.delete_memories_matching("example", memory_type="short_term") == 1
    assert set(memory.chroma_col.get(ids=[default, override, unknown], include=[])["ids"]) == {override, unknown}
    assert memory.delete_short_term(override) is True
    assert memory.delete_short_term(unknown) is True
    assert embedded_with == ["other-model", None, SMALL, SMALL]
