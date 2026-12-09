"""PineconeVectorStore.query must return each match's stored vector."""

from praisonai.adapters.vector_stores import PineconeVectorStore


class _FakeIndex:
    def __init__(self, response):
        self.response = response
        self.kwargs = None

    def query(self, **kwargs):
        self.kwargs = kwargs
        return self.response


def _store(response):
    store = object.__new__(PineconeVectorStore)  # skip client construction
    store.namespace = "default"
    store._index = _FakeIndex(response)
    return store


def test_query_returns_stored_vectors_not_query_vector():
    meta_a = {"text": "alpha", "src": "a"}
    response = {
        "matches": [
            {"id": "a", "score": 0.9, "values": [1.0, 0.0, 0.0], "metadata": meta_a},
            {"id": "b", "score": 0.5, "values": [0.0, 1.0, 0.0], "metadata": {"text": "beta"}},
        ]
    }
    store = _store(response)
    query_vec = [0.5, 0.5, 0.0]

    records = store.query(query_vec, top_k=2)

    assert store._index.kwargs["include_values"] is True
    assert [r.embedding for r in records] == [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    assert all(r.embedding != query_vec for r in records)
    assert records[0].text == "alpha"
    assert records[0].metadata == {"src": "a"}
    # The client's response dict is not mutated.
    assert meta_a == {"text": "alpha", "src": "a"}


def test_query_handles_missing_values_and_metadata():
    store = _store({"matches": [{"id": "x", "score": 0.1}]})

    (record,) = store.query([0.1, 0.2], top_k=1)

    assert record.embedding == []
    assert record.text == ""
    assert record.metadata == {}
