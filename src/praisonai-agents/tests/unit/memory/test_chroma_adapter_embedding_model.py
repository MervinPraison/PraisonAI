"""The Chroma memory adapter embeds with the model set in the memory config."""
import sys
import types

import pytest


class _Collection:
    def __init__(self):
        self.rows = []

    def add(self, documents, metadatas, ids, embeddings):
        self.rows.extend(zip(ids, documents, metadatas, embeddings))

    def query(self, query_embeddings, n_results, include=None):
        rows = self.rows[:n_results]
        return {
            "ids": [[r[0] for r in rows]],
            "documents": [[r[1] for r in rows]],
            "metadatas": [[r[2] for r in rows]],
            "distances": [[0.0 for _ in rows]],
        }


class _Client:
    def __init__(self, path=None, settings=None):
        self.collection = _Collection()

    def get_collection(self, name):
        return self.collection

    def create_collection(self, name, metadata=None):
        return self.collection


@pytest.fixture
def embedded_with(monkeypatch, tmp_path):
    chromadb = types.ModuleType("chromadb")
    chromadb.PersistentClient = _Client
    config = types.ModuleType("chromadb.config")
    config.Settings = lambda **kwargs: kwargs
    chromadb.config = config
    monkeypatch.setitem(sys.modules, "chromadb", chromadb)
    monkeypatch.setitem(sys.modules, "chromadb.config", config)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / ".praisonai"))
    monkeypatch.chdir(tmp_path)

    import importlib
    embedding_module = importlib.import_module("praisonaiagents.embedding")

    models = []

    def fake_embedding(text, model=None, **kwargs):
        models.append(model)
        return types.SimpleNamespace(embeddings=[[0.1, 0.2, 0.3]])

    monkeypatch.setattr(embedding_module, "embedding", fake_embedding, raising=False)
    return models


def _memory(tmp_path):
    from praisonaiagents.memory.memory import Memory
    return Memory(config={
        "provider": "chroma",
        "rag_db_path": str(tmp_path / "chroma"),
        "embedder": {"provider": "openai", "config": {"model": "text-embedding-3-large"}},
    })


def test_store_uses_configured_embedding_model(embedded_with, tmp_path):
    memory = _memory(tmp_path)
    from praisonaiagents.memory.adapters.factories import ChromaMemoryAdapter
    assert isinstance(memory.memory_adapter, ChromaMemoryAdapter)

    memory.store_long_term("the user prefers dark mode")
    memory.store_short_term("we are talking about themes")

    assert embedded_with == ["text-embedding-3-large", "text-embedding-3-large"]


def test_store_and_search_embed_with_the_same_model(embedded_with, tmp_path):
    memory = _memory(tmp_path)
    memory.store_long_term("the user prefers dark mode")
    results = memory.search_long_term("dark mode", limit=3)

    assert results and "dark mode" in results[0]["text"]
    assert embedded_with == ["text-embedding-3-large", "text-embedding-3-large"]


def test_per_call_embedding_model_still_wins(embedded_with, tmp_path):
    memory = _memory(tmp_path)
    memory.memory_adapter.store_long_term("x", embedding_model="custom-model")
    assert embedded_with == ["custom-model"]


def test_adapter_search_uses_configured_model_and_per_call_override(embedded_with, tmp_path):
    # Memory.search_long_term goes through the legacy Chroma path, so call the
    # adapter's own search method to cover it.
    memory = _memory(tmp_path)
    adapter = memory.memory_adapter
    adapter.store_long_term("the user prefers dark mode")

    assert "dark mode" in adapter.search_long_term("dark mode", limit=3)[0]["text"]
    adapter.search_long_term("dark mode", limit=3, embedding_model="custom-model")

    assert embedded_with == ["text-embedding-3-large", "text-embedding-3-large", "custom-model"]


def test_non_openai_embedder_is_routed_with_its_provider(embedded_with, tmp_path):
    from praisonaiagents.memory.memory import Memory
    memory = Memory(config={
        "provider": "chroma",
        "rag_db_path": str(tmp_path / "chroma"),
        "embedder": {"provider": "ollama", "config": {"model": "nomic-embed-text"}},
    })
    memory.store_long_term("the user prefers dark mode")
    memory.search_long_term("dark mode", limit=3)

    assert embedded_with == ["ollama/nomic-embed-text", "ollama/nomic-embed-text"]


def test_provider_without_model_keeps_the_default_model(embedded_with, tmp_path):
    from praisonaiagents.memory.memory import Memory
    memory = Memory(config={
        "provider": "chroma",
        "rag_db_path": str(tmp_path / "chroma"),
        "embedder": {"provider": "ollama"},
    })
    memory.store_long_term("the user prefers dark mode")
    assert embedded_with == ["text-embedding-3-small"]
