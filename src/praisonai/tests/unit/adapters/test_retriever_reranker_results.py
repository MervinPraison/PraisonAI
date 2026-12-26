"""Which fields each retriever fills, and that the async calls match the sync ones."""

import asyncio
import sys
import threading
from types import SimpleNamespace

import pytest

from praisonai.adapters import rerankers, retrievers

HITS = [
    SimpleNamespace(id="c1", text="one", score=0.9, metadata={"doc_id": "d1", "chunk_index": 0}),
    SimpleNamespace(id="c2", text="two", score=0.8, metadata={"doc_id": "d2", "chunk_index": 4}),
]


class _VectorStore:
    def __init__(self, hits):
        self._hits = hits
        self.threads = []
        self.calls = []

    def query(self, embedding, top_k, filter):
        self.threads.append(threading.current_thread())
        self.calls.append((embedding, top_k, filter))
        return self._hits[:top_k]


def _retriever(name, hits=HITS):
    return getattr(retrievers, name)(vector_store=_VectorStore(hits), embedding_fn=lambda text: [1.0], top_k=5)


def _fields(results):
    return [(r.text, r.metadata, r.doc_id, r.chunk_index) for r in results]


RETRIEVERS = ["BasicRetriever", "FusionRetriever", "RecursiveRetriever", "AutoMergeRetriever", "HybridRetriever"]


@pytest.mark.parametrize("name, doc_ids, chunk_indexes", [
    ("BasicRetriever", ["c1", "c2"], [0, 4]),
    ("FusionRetriever", ["c1", "c2"], [None, None]),
    ("RecursiveRetriever", ["c1", "c2"], [None, None]),
    ("AutoMergeRetriever", ["d1", "d2"], [0, 4]),
    ("HybridRetriever", ["c1", "c2"], [None, None]),
])
def test_retriever_fields(name, doc_ids, chunk_indexes):
    assert _fields(_retriever(name).retrieve("q")) == [
        (hit.text, hit.metadata, doc_id, chunk_index)
        for hit, doc_id, chunk_index in zip(HITS, doc_ids, chunk_indexes)
    ]


@pytest.mark.parametrize("name", ["BasicRetriever", "FusionRetriever", "AutoMergeRetriever", "HybridRetriever"])
def test_hit_without_attributes_is_its_text(name):
    assert _fields(_retriever(name, ["plain"]).retrieve("q")) == [("plain", {}, None, None)]


@pytest.mark.parametrize("name", ["BasicRetriever", "RecursiveRetriever", "AutoMergeRetriever", "HybridRetriever"])
def test_score_is_taken_from_the_hit_or_is_one(name):
    assert [r.score for r in _retriever(name).retrieve("q")] == [0.9, 0.8]
    assert [r.score for r in _retriever(name, [SimpleNamespace(id="c", text="t")]).retrieve("q")] == [1.0]


@pytest.mark.parametrize("name", RETRIEVERS)
def test_aretrieve_matches_retrieve_in_a_worker_thread(name):
    retriever = _retriever(name)
    expected = retriever.retrieve("q", 1, {"k": "v"})
    store = retriever.vector_store
    sync_calls, store.calls, store.threads = store.calls, [], []

    assert asyncio.run(retriever.aretrieve("q", 1, {"k": "v"})) == expected
    assert store.calls == sync_calls
    assert threading.main_thread() not in store.threads


def _reranker(name, monkeypatch):
    score = {"a": 0.1, "b": 0.9}.get
    if name == "LLMReranker":
        return rerankers.LLMReranker(llm=SimpleNamespace(chat=lambda prompt: "9" if "Document: b" in prompt else "1"))
    if name == "CrossEncoderReranker":
        model = SimpleNamespace(predict=lambda pairs: [score(doc) for _, doc in pairs])
        monkeypatch.setattr(rerankers, "_check_sentence_transformers", lambda: True)
        monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(CrossEncoder=lambda _: model))
        return rerankers.CrossEncoderReranker()
    if name == "CohereReranker":
        def rerank(query, documents, top_n, model):
            order = sorted(range(len(documents)), key=lambda i: -score(documents[i]))[:top_n]
            return SimpleNamespace(
                results=[SimpleNamespace(index=i, relevance_score=score(documents[i])) for i in order]
            )
        monkeypatch.setattr(rerankers, "_check_cohere", lambda: True)
        monkeypatch.setitem(sys.modules, "cohere", SimpleNamespace(Client=lambda _: SimpleNamespace(rerank=rerank)))
        return rerankers.CohereReranker(api_key="key")
    reranker = rerankers.AssetFeedReranker(api_key="key")
    monkeypatch.setattr(reranker, "_rerank_batch", lambda query, docs, top_k: [(i, score(d)) for i, d in enumerate(docs)])
    return reranker


@pytest.mark.parametrize("name", ["LLMReranker", "CrossEncoderReranker", "CohereReranker", "AssetFeedReranker"])
def test_arerank_matches_rerank_in_a_worker_thread(name, monkeypatch):
    reranker = _reranker(name, monkeypatch)
    expected = reranker.rerank("q", ["a", "b"], 1)
    assert [(r.text, r.score, r.original_index) for r in expected] == [("b", 0.9, 1)]
    assert len(asyncio.run(reranker.arerank("q", ["a", "b"]))) == 2

    threads = []
    rerank = reranker.rerank

    def recorded(*args, **kwargs):
        threads.append(threading.current_thread())
        return rerank(*args, **kwargs)

    monkeypatch.setattr(reranker, "rerank", recorded)
    assert asyncio.run(reranker.arerank("q", ["a", "b"], top_k=1)) == expected
    assert threads and threading.main_thread() not in threads
