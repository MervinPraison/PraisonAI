"""The Milvus vector store keeps the metadata of a document.

``pymilvus`` and a server are not needed: a stand-in keeps the rows in memory
and refuses what Milvus refuses.
"""

from __future__ import annotations

import datetime
import logging
import sys
import types
from types import SimpleNamespace

import pytest

from praisonai.persistence.knowledge.base import KnowledgeDocument

METADATA = {"source": "a.pdf", "page": 7, "tags": ["x", "é"]}
OLD_FIELDS = ["id", "content", "content_hash", "created_at", "vector"]


@pytest.fixture
def collections(monkeypatch):
    """The stored collections: name -> (field names, rows by id)."""
    stored = {}

    class Collection:
        def __init__(self, name, schema=None):
            if schema is not None:
                stored.setdefault(name, ([field.name for field in schema.fields], {}))
            self.names, self.rows = stored[name]
            self.schema = SimpleNamespace(fields=[SimpleNamespace(name=n) for n in self.names])

        def create_index(self, **kwargs):
            pass

        load = flush = lambda self: None

        def insert(self, data):
            assert len(data) == len(self.names), "The data doesn't match with schema fields"
            for values in zip(*data):
                self.rows[values[0]] = dict(zip(self.names, values))

        upsert = insert

        def _found(self, output_fields):
            assert set(output_fields) <= set(self.names), "field not exist"
            return [{name: row[name] for name in output_fields} for row in self.rows.values()]

        def query(self, expr, output_fields):
            return self._found(output_fields)

        def search(self, output_fields, **kwargs):
            return [[SimpleNamespace(score=0.9, entity=row) for row in self._found(output_fields)]]

    pymilvus = types.ModuleType("pymilvus")
    pymilvus.connections = SimpleNamespace(connect=lambda **kwargs: None)
    pymilvus.Collection = Collection
    pymilvus.FieldSchema = lambda name, **options: SimpleNamespace(name=name, **options)
    pymilvus.CollectionSchema = lambda fields, description: SimpleNamespace(fields=fields)
    pymilvus.DataType = SimpleNamespace(VARCHAR="varchar", DOUBLE="double", FLOAT_VECTOR="vector")
    pymilvus.utility = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "pymilvus", pymilvus)
    return stored


@pytest.fixture
def store(collections):
    from praisonai.persistence.knowledge.milvus import MilvusKnowledgeStore

    return MilvusKnowledgeStore()


def _old_collection(collections):
    """A collection as earlier versions made it, with one document in it."""
    row = {"id": "old", "content": "old", "content_hash": "h", "created_at": 1.0, "vector": [1.0, 0.0]}
    collections["docs"] = (list(OLD_FIELDS), {"old": row})


def _document(metadata=METADATA):
    return KnowledgeDocument(id="1", content="text", embedding=[1.0, 0.5], metadata=metadata)


@pytest.mark.parametrize("save", ["insert", "upsert"])
def test_metadata_comes_back(store, save):
    store.create_collection("docs", dimension=2)
    assert getattr(store, save)("docs", [_document()]) == ["1"]
    (saved,) = store.get("docs", ["1"])
    (found,) = store.search("docs", [1.0, 0.5])
    assert saved.metadata == found.metadata == METADATA
    assert (saved.content, saved.embedding, found.embedding) == ("text", [1.0, 0.5], None)


def test_upsert_replaces_metadata_and_accepts_dates(store):
    store.create_collection("docs", dimension=2)
    store.insert("docs", [_document({"day": datetime.date(2026, 1, 2)})])
    assert store.get("docs", ["1"])[0].metadata == {"day": "2026-01-02"}
    store.upsert("docs", [_document(None)])
    assert store.get("docs", ["1"])[0].metadata == {}


def test_a_collection_without_the_field_still_works(store, collections, caplog):
    _old_collection(collections)
    with caplog.at_level(logging.WARNING):
        store.insert("docs", [_document(None)])
        assert "Metadata is not saved" not in caplog.text
        store.insert("docs", [_document()])
        store.upsert("docs", [_document()])
    assert caplog.text.count("Metadata is not saved") == 1
    assert [(d.id, d.metadata) for d in store.get("docs", ["old", "1"])] == [("old", {}), ("1", {})]
    assert [(d.id, d.metadata) for d in store.search("docs", [1.0, 0.0])] == [("old", {}), ("1", {})]


def test_metadata_too_large_for_the_field_does_not_fail_the_save(store, collections, caplog):
    store.create_collection("docs", dimension=2)
    store.insert("docs", [_document({"text": "é" * 40000})])
    assert collections["docs"][1]["1"]["metadata"] == "{}"
    assert "Metadata of document 1 is not saved" in caplog.text
