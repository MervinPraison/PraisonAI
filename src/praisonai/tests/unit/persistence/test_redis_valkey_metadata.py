"""The Redis and Valkey vector stores keep the metadata of a document.

No server and no client package are needed: a dict stands in for the hashes.
"""

from __future__ import annotations

import datetime
import types

import pytest

from praisonai.persistence.knowledge.base import (
    KnowledgeDocument,
    metadata_from_text,
    metadata_to_text,
)

METADATA = {"source": "a.pdf", "page": 7, "tags": ["x", "é"], "nested": {"ok": True, "none": None}}


def test_metadata_text_round_trip():
    assert metadata_from_text(metadata_to_text(METADATA)) == METADATA
    assert metadata_from_text(metadata_to_text(METADATA).encode()) == METADATA


def test_metadata_with_a_value_json_does_not_know():
    text = metadata_to_text({"day": datetime.date(2026, 1, 2)})
    assert metadata_from_text(text) == {"day": "2026-01-02"}


@pytest.mark.parametrize("value", [None, "", b"", "{}", "not json", "[1]", "null", float("nan")])
def test_missing_or_broken_metadata_reads_as_empty(value):
    assert metadata_from_text(value) == {}


class _Hashes(dict):
    """Hashes in memory, with the calls of both clients that the stores use."""

    def hset(self, key, mapping):
        encoded = {k.encode(): v if isinstance(v, bytes) else str(v).encode() for k, v in mapping.items()}
        self.setdefault(key, {}).update(encoded)

    # redis
    def pipeline(self):
        return self

    def execute(self):
        return []

    def hgetall(self, key):
        return self.get(key, {})

    def ft(self, index):
        return self

    def search(self, query, query_params):
        docs = [
            types.SimpleNamespace(id=key, score="0.1", **_returned(fields, query.fields))
            for key, fields in self.items()
        ]
        return types.SimpleNamespace(docs=docs)

    # valkey
    def exec(self, batch, raise_on_error):
        answers = []
        for name, *arguments in batch.commands:
            answers.append(getattr(self, name)(*arguments))
        return answers


def _returned(fields, wanted):
    """Only the fields that were asked for and exist, as a server answers."""
    return {name: fields[name.encode()].decode() for name in wanted if name.encode() in fields}


class _Query:
    def __init__(self, text):
        self.fields = ()

    def return_fields(self, *fields):
        self.fields = fields
        return self

    def __getattr__(self, name):  # sort_by, paging, dialect
        return lambda *args, **kwargs: self


class _Batch:
    def __init__(self, is_atomic):
        self.commands = []

    def hset(self, key, mapping):
        self.commands.append(("hset", key, mapping))

    def hgetall(self, key):
        self.commands.append(("hgetall", key))


@pytest.fixture(params=["redis", "valkey"])
def store(request, monkeypatch):
    if request.param == "redis":
        from praisonai.persistence.knowledge.redis_vector import RedisVectorKnowledgeStore

        store = object.__new__(RedisVectorKnowledgeStore)
        store.prefix, store._client, store._Query = "praison:vec:", _Hashes(), _Query
        return store

    from praisonai.persistence.knowledge import valkey_vector

    def search(client, index, query, options):
        rows = {
            key.encode(): {k.encode(): v.encode() for k, v in _returned(f, options["return_fields"]).items()}
            for key, f in client.items()
        }
        return [len(rows), rows]

    monkeypatch.setattr(valkey_vector, "ft", types.SimpleNamespace(search=search))
    monkeypatch.setattr(valkey_vector, "Batch", _Batch)
    monkeypatch.setattr(valkey_vector, "ReturnField", lambda name: name)
    monkeypatch.setattr(valkey_vector, "FtSearchLimit", lambda *args: args, raising=False)
    monkeypatch.setattr(valkey_vector, "FtSearchOptions", lambda **options: options)
    store = valkey_vector.ValkeyVectorKnowledgeStore()
    store._client = _Hashes()
    return store


def _document(metadata):
    return KnowledgeDocument(id="1", content="text", embedding=[1.0, 0.5], metadata=metadata)


def test_metadata_comes_back(store):
    store.insert("docs", [_document(METADATA)])
    assert store.get("docs", ["1"])[0].metadata == METADATA
    assert store.search("docs", [1.0, 0.5])[0].metadata == METADATA


def test_upsert_replaces_metadata(store):
    store.insert("docs", [_document(METADATA)])
    store.upsert("docs", [_document(None)])
    assert store.get("docs", ["1"])[0].metadata == {}


def test_documents_saved_without_the_field_are_readable(store):
    store.insert("docs", [_document(METADATA)])
    for fields in store._client.values():
        fields.pop(b"metadata", None)
    assert store.get("docs", ["1"])[0].metadata == {}
    assert store.search("docs", [1.0, 0.5])[0].metadata == {}
