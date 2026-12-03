"""Tests for AssetFeedReranker with simulated vendor responses."""

import json
import socket
from unittest.mock import patch

import httpx
import pytest

from praisonai.adapters.rerankers import AssetFeedReranker

_FETCH = "praisonaiagents.tools.url_safety.safe_fetch"


def _response(results):
    return httpx.Response(200, content=json.dumps({"results": results}))


def test_requires_api_key(monkeypatch):
    monkeypatch.delenv("ASSETFEED_API_KEY", raising=False)
    with pytest.raises(ValueError):
        AssetFeedReranker()


def test_rerank_maps_results_and_sends_request(monkeypatch):
    monkeypatch.setenv("ASSETFEED_API_KEY", "k")
    docs = ["a", "b", "c"]
    with patch(_FETCH, return_value=_response(
        [{"index": 2, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.1}]
    )) as fetch:
        out = AssetFeedReranker().rerank("q", docs, top_k=2)
    assert [(r.text, r.original_index, r.score) for r in out] == [("c", 2, 0.9), ("a", 0, 0.1)]
    assert fetch.call_args.args == ("https://api.assetfeed.com/api/v1/models/rerank",)
    assert fetch.call_args.kwargs["method"] == "POST"
    assert fetch.call_args.kwargs["json"] == {
        "model": "assetfeed/assetfeed-rerank-v1",
        "query": "q",
        "documents": docs,
        "top_n": 2,
    }
    assert fetch.call_args.kwargs["headers"]["Authorization"] == "Bearer k"
    assert fetch.call_args.kwargs["allow_local"] is False
    assert fetch.call_args.kwargs["max_redirects"] == 0


def _fake_api(score_of):
    """Score every document in the request with score_of(doc)."""
    calls = []

    def fetch(_url, *, json, **kwargs):
        body = json
        calls.append(body)
        ranked = sorted(
            ({"index": i, "relevance_score": score_of(d)} for i, d in enumerate(body["documents"])),
            key=lambda r: r["relevance_score"], reverse=True,
        )[: body["top_n"]]
        return _response(ranked)

    return fetch, calls


def test_up_to_100_documents_is_one_request(monkeypatch):
    monkeypatch.setenv("ASSETFEED_API_KEY", "k")
    fetch, calls = _fake_api(lambda d: int(d) / 1000)
    with patch(_FETCH, fetch):
        out = AssetFeedReranker().rerank("q", [str(i) for i in range(100)], top_k=3)
    assert len(calls) == 1 and len(calls[0]["documents"]) == 100
    assert [r.original_index for r in out] == [99, 98, 97]


def test_more_than_100_documents_are_all_scored(monkeypatch):
    monkeypatch.setenv("ASSETFEED_API_KEY", "k")
    fetch, calls = _fake_api(lambda d: int(d) / 1000)
    docs = [str(i) for i in range(250)]
    with patch(_FETCH, fetch):
        out = AssetFeedReranker().rerank("q", docs, top_k=5)
    assert [len(c["documents"]) for c in calls] == [100, 100, 50]
    # top_n applies globally: the best candidates are in the last batch
    assert [r.original_index for r in out] == [249, 248, 247, 246, 245]
    assert [r.text for r in out] == ["249", "248", "247", "246", "245"]
    with patch(_FETCH, fetch):
        everything = AssetFeedReranker().rerank("q", docs)
    assert sorted(r.original_index for r in everything) == list(range(250))
    assert everything[0].original_index == 249


def test_registered_adapter_reaches_api(monkeypatch):
    """Configured entry point: register_default_adapters() + the core registry."""
    from praisonai import adapters
    from praisonai.adapters import readers, rerankers
    from praisonaiagents.knowledge.readers import ReaderRegistry
    from praisonaiagents.knowledge.rerankers import RerankerRegistry, get_reranker_registry
    from praisonaiagents.knowledge.retrieval import RetrieverRegistry

    monkeypatch.setenv("ASSETFEED_API_KEY", "k")
    monkeypatch.setattr(adapters, "_defaults_registered", False)
    for registry in (ReaderRegistry, RerankerRegistry, RetrieverRegistry):
        monkeypatch.setattr(registry, "_instance", None)
    monkeypatch.setattr(readers, "_MARKITDOWN_AVAILABLE", False)
    monkeypatch.setattr(readers, "_LLAMA_INDEX_AVAILABLE", False)
    monkeypatch.setattr(rerankers, "_SENTENCE_TRANSFORMERS_AVAILABLE", False)
    monkeypatch.setattr(rerankers, "_COHERE_AVAILABLE", False)
    adapters.register_default_adapters()
    reranker = get_reranker_registry().get("assetfeed")
    assert isinstance(reranker, AssetFeedReranker)
    fetch, calls = _fake_api(lambda d: int(d))
    with patch(_FETCH, fetch):
        out = reranker.rerank("q", [str(i) for i in range(120)], top_k=2)
    assert len(calls) == 2
    assert [r.original_index for r in out] == [119, 118]


@pytest.mark.parametrize(
    ("status", "hint"),
    [(401, "invalid or missing API key"), (402, "not enough credits"), (429, "rate limit exceeded")],
)
def test_http_errors_are_mapped(status, hint):
    with patch(_FETCH, return_value=httpx.Response(status)):
        with pytest.raises(RuntimeError, match=f"HTTP {status}.*{hint}"):
            AssetFeedReranker(api_key="k").rerank("q", ["a"])


@pytest.mark.parametrize("top_k", [0, -1])
def test_top_k_zero_makes_no_request(monkeypatch, top_k):
    monkeypatch.setenv("ASSETFEED_API_KEY", "k")
    with patch(_FETCH) as fetch:
        assert AssetFeedReranker().rerank("q", ["a", "b"], top_k=top_k) == []
    fetch.assert_not_called()


@pytest.mark.parametrize("index", [-1, 100, True, 0.0])
def test_invalid_index_cannot_select_another_batch(index):
    with patch(_FETCH, return_value=_response([{"index": index, "relevance_score": 0.5}])):
        with pytest.raises(RuntimeError, match="batch index"):
            AssetFeedReranker(api_key="k").rerank("q", ["text"] * 101, top_k=1)


@pytest.mark.parametrize("score", [float("nan"), float("inf"), "0.5", True])
def test_invalid_score_is_rejected(score):
    with patch(_FETCH, return_value=_response([{"index": 0, "relevance_score": score}])):
        with pytest.raises(RuntimeError, match="relevance score"):
            AssetFeedReranker(api_key="k").rerank("q", ["text"])


def test_duplicate_index_is_rejected():
    repeated = {"index": 0, "relevance_score": 0.5}
    with patch(_FETCH, return_value=_response([repeated, repeated])):
        with pytest.raises(RuntimeError, match="duplicate batch index"):
            AssetFeedReranker(api_key="k").rerank("q", ["a", "b"])


@pytest.mark.parametrize(
    ("body", "error"),
    [(b'{"results":[]}', "expected 1 results"), (b"not JSON", "invalid JSON")],
)
def test_incomplete_or_malformed_response_is_rejected(body, error):
    with patch(_FETCH, return_value=httpx.Response(200, content=body)):
        with pytest.raises(RuntimeError, match=error):
            AssetFeedReranker(api_key="k").rerank("q", ["text"])


def test_request_does_not_follow_redirect():
    addresses = [(socket.AF_INET, socket.SOCK_STREAM, 0, "", ("93.184.216.34", 443))]

    def respond(request):
        assert request.url.host == "93.184.216.34"
        assert request.headers["Host"] == "api.assetfeed.com"
        assert request.headers["Authorization"] == "Bearer k"
        assert json.loads(request.content)["documents"] == ["text"]
        return httpx.Response(307, headers={"Location": "https://elsewhere.invalid/rerank"})

    with (
        patch("praisonaiagents.tools.url_safety.socket.getaddrinfo", return_value=addresses) as resolve,
        patch.object(httpx.HTTPTransport, "handle_request", side_effect=respond) as transport,
    ):
        with pytest.raises(RuntimeError, match="HTTP 307"):
            AssetFeedReranker(api_key="k").rerank("q", ["text"])
    resolve.assert_called_once_with("api.assetfeed.com", 443, type=socket.SOCK_STREAM)
    transport.assert_called_once()
