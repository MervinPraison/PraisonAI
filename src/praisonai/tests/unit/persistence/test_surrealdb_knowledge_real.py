"""SurrealDBVectorKnowledgeStore with the real client. ``mem://`` runs the database in the process."""

from unittest import mock

import pytest

from praisonai.persistence.knowledge.base import KnowledgeDocument
from praisonai.persistence.knowledge.surrealdb_vector import SurrealDBVectorKnowledgeStore


@pytest.fixture
def store():
    surrealdb = pytest.importorskip("surrealdb")
    # A new database in memory has no users. Empty values skip the sign-in.
    store = SurrealDBVectorKnowledgeStore(url="mem://", username="", password="")
    try:
        store._init_client()
    except surrealdb.errors.SurrealError as error:  # client 3.x needs surrealdb[embedded] for mem://
        pytest.skip(str(error))
    yield store
    store.close()


def _doc(doc_id, *embedding, content="text", **metadata):
    return KnowledgeDocument(id=doc_id, content=content, embedding=list(embedding), metadata=metadata, created_at=1.0)


def test_insert_get_and_upsert(store):
    assert store.insert("docs", [_doc("a-1", 1.0, 0.0, source="a.pdf"), _doc("b:2", 0.0, 1.0)]) == ["a-1", "b:2"]
    found = store.get("docs", ["b:2", "a-1", "missing"])
    assert [(d.id, d.content, d.embedding, d.metadata) for d in found] == [
        ("b:2", "text", [0.0, 1.0], {}), ("a-1", "text", [1.0, 0.0], {"source": "a.pdf"}),
    ]
    assert store.insert("docs", [_doc("a-1", 1.0, 0.0)]) == []  # the ID is taken

    assert store.upsert("docs", [_doc("a-1", 1.0, 0.0, content="new"), _doc("c", 1.0, 1.0)]) == ["a-1", "c"]
    assert store.get("docs", ["a-1"])[0].content == "new"
    assert store.count("docs") == 3


def test_search_orders_by_score(store):
    store.insert("docs", [_doc("far", 0.0, 1.0), _doc("near", 1.0, 0.1, source="a.pdf"), _doc("same", 1.0, 0.0)])
    found = store.search("docs", [1.0, 0.0], limit=2)
    assert [d.id for d in found] == ["same", "near"]
    assert found[0].metadata["score"] == pytest.approx(1.0)
    assert found[1].metadata["source"] == "a.pdf"
    assert [d.id for d in store.search("docs", [1.0, 0.0], score_threshold=0.999)] == ["same"]


def test_delete_counts_what_was_deleted(store):
    store.insert("docs", [_doc(i, 1.0, 0.0) for i in "abc"])
    assert store.delete("docs", ids=["a", "missing"]) == 1
    assert store.count("docs") == 2


def test_collections(store):
    assert store.list_collections() == []
    assert (store.collection_exists("docs"), store.count("docs")) == (False, 0)
    store.insert("docs", [_doc("a", 1.0)])
    assert (store.list_collections(), store.collection_exists("docs")) == (["docs"], True)
    assert store.delete_collection("docs") is True
    assert store.collection_exists("docs") is False


@pytest.fixture
def offline():
    store = SurrealDBVectorKnowledgeStore(username="u", password="p")
    store._client, store._initialized = mock.MagicMock(), True
    return store


@pytest.mark.parametrize("kwargs", [{}, {"ids": []}, {"ids": None, "filters": {}}])
def test_nothing_to_delete_sends_nothing(offline, kwargs):
    assert offline.delete("docs", **kwargs) == 0
    assert offline._client.mock_calls == []


@pytest.mark.parametrize("ids", [None, []])
def test_filters_alone_are_refused(offline, ids):
    with pytest.raises(NotImplementedError, match="cannot apply filters to a delete"):
        offline.delete("docs", ids=ids, filters={"source": "a.pdf"})
    assert offline._client.mock_calls == []


def test_a_new_collection_exists_before_the_first_insert(store):
    store.create_collection("fresh", dimension=2)
    assert store.collection_exists("fresh")
    assert store.count("fresh") == 0
