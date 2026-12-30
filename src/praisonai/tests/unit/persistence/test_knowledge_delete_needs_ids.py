"""delete() with no ids must never empty a collection. No database is needed."""

from unittest import mock

import pytest

from praisonai.persistence.knowledge.singlestore_vector import SingleStoreVectorKnowledgeStore
from praisonai.persistence.knowledge.upstash_vector import UpstashVectorKnowledgeStore


def _store(cls):
    """A store that is connected to a stand-in; returns the store and the stand-in."""
    store, client = object.__new__(cls), mock.MagicMock()
    store._init_client = lambda: None
    store.table_prefix = "p_"
    store._conn = store._index = client
    return store, client


@pytest.fixture(params=[SingleStoreVectorKnowledgeStore, UpstashVectorKnowledgeStore], ids=["singlestore", "upstash"])
def store_and_client(request):
    return _store(request.param)


@pytest.mark.parametrize("kwargs", [{}, {"ids": []}, {"ids": None, "filters": {}}])
def test_nothing_to_delete_sends_nothing(store_and_client, kwargs):
    store, client = store_and_client
    assert store.delete("docs", **kwargs) == 0
    assert client.mock_calls == []


@pytest.mark.parametrize("ids", [None, []])
def test_filters_alone_are_refused(store_and_client, ids):
    store, client = store_and_client
    with pytest.raises(NotImplementedError, match="Filter-based deletion is not supported"):
        store.delete("docs", ids=ids, filters={"source": "a.pdf"})
    assert client.mock_calls == []


def test_listed_ids_are_deleted():
    store, client = _store(SingleStoreVectorKnowledgeStore)
    cursor = client.cursor.return_value.__enter__.return_value
    cursor.rowcount = 2
    assert store.delete("docs", ids=["1", "2"]) == 2
    cursor.execute.assert_called_once_with("DELETE FROM p_docs WHERE id IN (%s,%s)", ["1", "2"])

    store, client = _store(UpstashVectorKnowledgeStore)
    assert store.delete("docs", ids=["1", "2"]) == 2
    client.delete.assert_called_once_with(["1", "2"], namespace="docs")
