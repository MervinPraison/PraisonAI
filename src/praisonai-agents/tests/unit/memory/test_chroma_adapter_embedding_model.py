"""Chroma model selection and legacy-store compatibility without provider calls."""
import importlib
import sys
import types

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

    def query(self, query_embeddings, n_results, include=None):
        if self.rows and len(query_embeddings[0]) != len(self.rows[0][3]):
            raise ValueError("query dimension differs from collection")
        rows = self.rows[:n_results]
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
