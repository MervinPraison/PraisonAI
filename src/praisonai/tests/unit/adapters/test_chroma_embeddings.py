from unittest.mock import Mock

import pytest

from praisonai.adapters.vector_stores import ChromaVectorStore


@pytest.mark.parametrize("method", ["query", "get"])
def test_chroma_accepts_numpy_embeddings(method):
    np = pytest.importorskip("numpy")
    store = object.__new__(ChromaVectorStore)
    store._get_collection = Mock()
    collection = store._get_collection.return_value
    values = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    collection.query.return_value = {
        "ids": [["a", "b"]],
        "embeddings": values[np.newaxis, :, :],
    }
    collection.get.return_value = {"ids": ["a", "b"], "embeddings": values}

    argument = [0.5, 0.5] if method == "query" else ["a", "b"]
    records = getattr(store, method)(argument)
    assert [record.id for record in records] == ["a", "b"]
    assert all(isinstance(record.embedding, list) for record in records)
    assert all(isinstance(value, float) for record in records for value in record.embedding)
    assert [record.embedding for record in records] == [[1.0, 0.0], [0.0, 1.0]]
