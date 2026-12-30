"""The Redis and Valkey vector stores load and return what was asked for.

No server and no client package are needed: stand-in modules keep the hashes in
memory and answer the vector search the way Redis does, ten rows by default.
"""

from __future__ import annotations

import struct
import sys
import types

import pytest

from praisonai.persistence.knowledge.base import KnowledgeDocument


class _Query:
    def __init__(self, text):
        self.text, self.fields, self.offset, self.number = text, (), 0, 10

    def return_fields(self, *fields):
        self.fields = fields
        return self

    def sort_by(self, field):
        return self

    def paging(self, offset, number):
        self.offset, self.number = offset, number
        return self

    def dialect(self, version):
        return self


class _Redis:
    """Hashes in memory. Doubles as its own pipeline and search object."""

    def __init__(self, **kwargs):
        self.options = kwargs
        self.hashes = {}

    def ping(self):
        return True

    def pipeline(self):
        return self

    def execute(self):
        return []

    def ft(self, index):
        self.prefix = index.removesuffix("idx")
        return self

    def hset(self, key, mapping):
        encoded = {k.encode(): v if isinstance(v, bytes) else str(v).encode() for k, v in mapping.items()}
        self.hashes.setdefault(key, {}).update(encoded)

    def hgetall(self, key):
        return self.hashes.get(key, {})

    def search(self, query, query_params):
        wanted = struct.unpack("2f", query_params["vec"])
        rows = []
        for key, fields in self.hashes.items():
            vector = struct.unpack("2f", fields[b"embedding"])
            score = sum((a - b) ** 2 for a, b in zip(wanted, vector))
            values = {f: fields[f.encode()].decode() for f in query.fields if f.encode() in fields}
            rows.append(types.SimpleNamespace(id=key, **{**values, "score": str(score)}))
        rows.sort(key=lambda row: float(row.score))
        nearest = rows[: int(query.text.split("KNN ")[1].split()[0])]
        return types.SimpleNamespace(docs=nearest[query.offset : query.offset + query.number])


def _install(monkeypatch, definition_module):
    names = ["redis", "redis.commands", "redis.commands.search"]
    names += [f"redis.commands.search.{n}" for n in ("field", "query", definition_module)]
    modules = {name: types.ModuleType(name) for name in names}
    for name in names[:3]:
        modules[name].__path__ = []
    modules["redis"].Redis = _Redis
    modules["redis"].from_url = lambda url, **kwargs: _Redis(**kwargs)
    field = modules["redis.commands.search.field"]
    field.VectorField = field.TextField = field.NumericField = lambda *args: args
    modules["redis.commands.search.query"].Query = _Query
    definition = modules[f"redis.commands.search.{definition_module}"]
    definition.IndexDefinition = lambda **kwargs: kwargs
    definition.IndexType = types.SimpleNamespace(HASH=1)
    for name in list(sys.modules):
        if name == "redis" or name.startswith("redis."):
            monkeypatch.delitem(sys.modules, name)
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)


@pytest.fixture(params=["index_definition", "indexDefinition"], ids=["redis6", "redis5"])
def store(request, monkeypatch):
    _install(monkeypatch, request.param)
    # numpy is not part of praisonai[redis]; the store must work without it.
    monkeypatch.setitem(sys.modules, "numpy", None)
    from praisonai.persistence.knowledge.redis_vector import RedisVectorKnowledgeStore

    return RedisVectorKnowledgeStore(url="redis://localhost")


def _documents(count):
    return [
        KnowledgeDocument(id=f"file:{i}", content=f"text {i}", embedding=[1.0, i / 4]) for i in range(count)
    ]


def test_a_document_is_saved_and_read_back(store):
    assert store.insert("docs", _documents(2)) == ["file:0", "file:1"]
    (document,) = store.get("docs", ["file:1"])
    assert (document.id, document.content, document.embedding) == ("file:1", "text 1", [1.0, 0.25])


def test_search_returns_as_many_documents_as_asked_for(store):
    store.insert("docs", _documents(15))
    assert len(store.search("docs", [1.0, 0.0], limit=12)) == 12
    assert len(store.search("docs", [1.0, 0.0], limit=3)) == 3


def test_search_returns_the_id_that_was_saved(store):
    store.insert("docs", _documents(3))
    (found,) = store.search("docs", [1.0, 0.0], limit=1)
    assert found.id == "file:0"
    assert store.get("docs", [found.id])[0].content == "text 0"


@pytest.mark.parametrize("address", [{"url": "redis://localhost"}, {"host": "localhost"}], ids=["url", "host"])
def test_the_connection_uses_resp2(monkeypatch, address):
    """redis 8.0 finds no rows in a RESP3 search reply that is not decoded."""
    _install(monkeypatch, "index_definition")
    from praisonai.persistence.knowledge.redis_vector import RedisVectorKnowledgeStore

    assert RedisVectorKnowledgeStore(**address)._client.options["protocol"] == 2


def test_a_missing_client_says_what_to_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "redis", None)
    from praisonai.persistence.knowledge.redis_vector import RedisVectorKnowledgeStore

    with pytest.raises(ImportError, match="pip install redis"):
        RedisVectorKnowledgeStore()


def test_valkey_asks_for_as_many_rows_as_wanted(monkeypatch):
    from praisonai.persistence.knowledge import valkey_vector

    sent = {}

    def search(client, index, query, options):
        sent.update(options)
        return [0, {}]

    monkeypatch.setattr(valkey_vector, "ft", types.SimpleNamespace(search=search))
    monkeypatch.setattr(valkey_vector, "ReturnField", lambda name: name)
    monkeypatch.setattr(valkey_vector, "FtSearchLimit", lambda offset, count: (offset, count))
    monkeypatch.setattr(valkey_vector, "FtSearchOptions", lambda **options: options)
    store = valkey_vector.ValkeyVectorKnowledgeStore()
    store._client = object()

    assert store.search("docs", [1.0, 0.0], limit=20) == []
    assert sent["limit"] == (0, 20)
