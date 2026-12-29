"""HybridRetriever must apply dense_weight / sparse_weight when fusing."""

from unittest.mock import MagicMock

from praisonai.adapters.retrievers import HybridRetriever
from praisonaiagents.knowledge.index import KeywordIndex


def _hit(text, hit_id):
    hit = MagicMock()
    hit.text = text
    hit.score = 0.9
    hit.metadata = {}
    hit.id = hit_id
    return hit


def _retriever(**weights):
    # Dense and sparse search each rank a different document first.
    vector_store = MagicMock()
    vector_store.query.return_value = [_hit("dense answer", "d1")]
    keyword_index = KeywordIndex()
    keyword_index.add_documents(texts=["python keyword answer"], ids=["s1"])
    return HybridRetriever(
        vector_store=vector_store,
        embedding_fn=lambda q: [0.1, 0.2],
        keyword_index=keyword_index,
        **weights,
    )


def test_dense_weight_ranks_dense_hit_first():
    results = _retriever(dense_weight=0.9, sparse_weight=0.1).retrieve("python", top_k=2)
    assert [r.text for r in results] == ["dense answer", "python keyword answer"]
    assert results[0].score > results[1].score


def test_sparse_weight_ranks_keyword_hit_first():
    results = _retriever(dense_weight=0.1, sparse_weight=0.9).retrieve("python", top_k=2)
    assert [r.text for r in results] == ["python keyword answer", "dense answer"]
    assert results[0].score > results[1].score


def test_equal_weights_keep_plain_rrf_scores():
    results = _retriever().retrieve("python", top_k=2)
    assert [round(r.score, 6) for r in results] == [round(1 / 61, 6)] * 2
