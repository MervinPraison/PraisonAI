"""Documents that the Cosmos DB vector store writes and reads, on fake clients for both API modes."""

from types import SimpleNamespace

import pytest

from praisonai.persistence.knowledge.base import KnowledgeDocument
from praisonai.persistence.knowledge.cosmosdb_vector import CosmosDBVectorKnowledgeStore


class _Collection:
    """The MongoDB collection and SQL container calls that the store uses."""

    def __init__(self, key):
        self._key = key
        self.items = {}
        self.queries = []

    def insert_one(self, item):
        if item[self._key] in self.items:
            raise ValueError("duplicate")
        self.items[item[self._key]] = item

    create_item = insert_one

    def replace_one(self, match, item, upsert):
        assert match == {"_id": item["_id"]} and upsert is True
        self.items[item["_id"]] = item

    def upsert_item(self, item):
        self.items[item["id"]] = item

    def find_one(self, match):
        return self.items.get(match["_id"])

    def read_item(self, item, partition_key):
        assert item == partition_key
        return self.items[item]

    def _hits(self, score_field):
        scores = {"d1": 0.9, "d2": 0.2}
        return [{**item, score_field: scores[key]} for key, item in self.items.items()]

    def aggregate(self, pipeline):
        self.queries.append(pipeline)
        return self._hits("similarityScore")

    def query_items(self, query, parameters, enable_cross_partition_query):
        self.queries.append((" ".join(query.split()), parameters))
        return self._hits("score")


@pytest.fixture(params=["mongodb", "sql"])
def store(request):
    store = CosmosDBVectorKnowledgeStore(connection_string="x", api_mode=request.param, text_field="body")
    collection = _Collection("_id" if request.param == "mongodb" else "id")
    store._db = {"docs": collection} if request.param == "mongodb" else SimpleNamespace(
        get_container_client={"docs": collection}.__getitem__
    )
    store._initialized = True
    store.fake = collection
    return store


def _document(doc_id="d1", **values):
    return KnowledgeDocument(**{
        "id": doc_id, "content": "text", "embedding": [0.1, 0.2], "metadata": {"k": "v"},
        "content_hash": "h", "created_at": 5.0, **values,
    })


@pytest.mark.parametrize("write", ["insert", "upsert"])
def test_written_item(store, write):
    assert getattr(store, write)("docs", [_document(), _document("d2", metadata=None)]) == ["d1", "d2"]
    key = "_id" if store.api_mode == "mongodb" else "id"
    assert store.fake.items["d1"] == {
        key: "d1", "body": "text", "embedding": [0.1, 0.2], "metadata": {"k": "v"},
        "content_hash": "h", "created_at": 5.0,
    }
    assert store.fake.items["d2"]["metadata"] == {}


def test_insert_keeps_and_upsert_replaces_an_existing_document(store, caplog):
    store.insert("docs", [_document()])
    assert store.insert("docs", [_document(content="new"), _document("d2")]) == ["d2"]
    assert "Failed to insert d1: duplicate" in caplog.text
    assert store.fake.items["d1"]["body"] == "text"
    assert store.upsert("docs", [_document(content="new")]) == ["d1"]
    assert store.fake.items["d1"]["body"] == "new"


def test_failed_upsert_is_logged_and_left_out(store, caplog, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("busy")

    monkeypatch.setattr(_Collection, "replace_one", fail)
    monkeypatch.setattr(_Collection, "upsert_item", fail)
    assert store.upsert("docs", [_document()]) == []
    assert "Failed to upsert d1: busy" in caplog.text


def test_get_returns_the_stored_fields(store):
    store.insert("docs", [_document()])
    assert store.get("docs", ["d1", "missing"]) == [_document()]


def test_search_adds_the_score_and_applies_the_threshold(store):
    store.insert("docs", [_document(), _document("d2", metadata=None)])
    found = store.search("docs", [0.1, 0.2], limit=2)
    assert [(d.id, d.content, d.metadata, d.embedding, d.content_hash, d.created_at) for d in found] == [
        ("d1", "text", {"k": "v", "score": 0.9}, None, "h", 5.0),
        ("d2", "text", {"score": 0.2}, None, "h", 5.0),
    ]
    assert [d.id for d in store.search("docs", [0.1, 0.2], score_threshold=0.5)] == ["d1"]


def test_search_failure_is_logged_and_empty(store, caplog):
    store.fake.aggregate = store.fake.query_items = None
    assert store.search("docs", [0.1]) == []
    assert "Vector search failed" in caplog.text
