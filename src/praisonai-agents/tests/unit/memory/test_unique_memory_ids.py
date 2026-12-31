"""Memories that are stored at the same clock value must not share an id."""

import importlib
from types import SimpleNamespace

import pytest

from praisonaiagents.memory.adapters.factories import ChromaMemoryAdapter, MongoDBMemoryAdapter
from praisonaiagents.memory.memory import Memory


class Collection:
    """Records the ids that a Chroma or MongoDB collection receives."""

    def __init__(self):
        self.ids = []

    def add(self, ids, **fields):
        self.ids += ids

    def insert_one(self, doc):
        self.ids.append(doc["_id"])


@pytest.fixture(autouse=True)
def frozen_clock(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("time.time_ns", lambda: 123)


def test_chroma_memory_adapter(monkeypatch):
    package = importlib.import_module("praisonaiagents.embedding")
    monkeypatch.setattr(package, "embedding", lambda *a, **k: SimpleNamespace(embeddings=[[1.0, 0.0]]))
    adapter = ChromaMemoryAdapter.__new__(ChromaMemoryAdapter)
    adapter.configured_embedding_model = None
    adapter.collection = Collection()
    ids = [adapter.store_long_term(text) for text in ("first", "second")]
    assert len(set(ids)) == 2
    assert adapter.collection.ids == ids


def test_mongodb_memory_adapter():
    adapter = MongoDBMemoryAdapter.__new__(MongoDBMemoryAdapter)
    adapter.use_vector_search = False
    collection = Collection()
    ids = [adapter._store(collection, text, "long_term") for text in ("first", "second")]
    assert len(set(ids)) == 2
    assert collection.ids == ids


@pytest.mark.parametrize(
    ("collection_name", "store"),
    [
        ("mongo_short_term", lambda m, text: m.store_short_term(text)),
        ("mongo_long_term", lambda m, text: m.store_long_term(text)),
        ("mongo_users", lambda m, text: m.store_user_memory("u", text)),
    ],
)
def test_memory_that_writes_without_an_adapter(tmp_path, collection_name, store):
    memory = Memory({
        "provider": "sqlite",
        "short_db": str(tmp_path / "short.db"),
        "long_db": str(tmp_path / "long.db"),
    })
    collection = Collection()
    memory.memory_adapter = None
    memory.use_mongodb, memory.use_vector_search = True, False
    setattr(memory, collection_name, collection)
    for text in ("first", "second"):
        store(memory, text)
    assert len(set(collection.ids)) == 2
