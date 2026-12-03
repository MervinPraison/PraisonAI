"""Tests for AssetFeedReranker (no network: urllib is mocked)."""

import io
import json
import urllib.error
import urllib.response
from email.message import Message
from unittest.mock import patch

import pytest

from praisonai.adapters.rerankers import AssetFeedReranker

_OPEN = "urllib.request.OpenerDirector.open"


def _response(results):
    return io.BytesIO(json.dumps({"results": results}).encode())


def test_requires_api_key(monkeypatch):
    monkeypatch.delenv("ASSETFEED_API_KEY", raising=False)
    with pytest.raises(ValueError):
        AssetFeedReranker()


def test_rerank_maps_results_and_sends_request(monkeypatch):
    monkeypatch.setenv("ASSETFEED_API_KEY", "k")
    docs = ["a", "b", "c"]
    with patch(_OPEN, return_value=_response(
        [{"index": 2, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.1}]
    )) as urlopen:
        out = AssetFeedReranker().rerank("q", docs, top_k=2)
    assert [(r.text, r.original_index, r.score) for r in out] == [("c", 2, 0.9), ("a", 0, 0.1)]
    req = urlopen.call_args[0][0]
    body = json.loads(req.data)
    assert req.full_url == "https://api.assetfeed.com/api/v1/models/rerank"
    assert body["model"] == "assetfeed/assetfeed-rerank-v1" and body["top_n"] == 2
    assert req.get_header("Authorization") == "Bearer k"
    assert not req.get_header("User-agent").startswith("Python-urllib")


def _fake_api(score_of):
    """Score every document in the request with score_of(doc)."""
    calls = []

    def open_request(_opener, req, timeout=None):
        body = json.loads(req.data)
        calls.append(body)
        ranked = sorted(
            ({"index": i, "relevance_score": score_of(d)} for i, d in enumerate(body["documents"])),
            key=lambda r: r["relevance_score"], reverse=True,
        )[: body["top_n"]]
        return _response(ranked)

    return open_request, calls


def test_up_to_100_documents_is_one_request(monkeypatch):
    monkeypatch.setenv("ASSETFEED_API_KEY", "k")
    urlopen, calls = _fake_api(lambda d: int(d) / 1000)
    with patch(_OPEN, urlopen):
        out = AssetFeedReranker().rerank("q", [str(i) for i in range(100)], top_k=3)
    assert len(calls) == 1 and len(calls[0]["documents"]) == 100
    assert [r.original_index for r in out] == [99, 98, 97]


def test_more_than_100_documents_are_all_scored(monkeypatch):
    monkeypatch.setenv("ASSETFEED_API_KEY", "k")
    urlopen, calls = _fake_api(lambda d: int(d) / 1000)
    docs = [str(i) for i in range(250)]
    with patch(_OPEN, urlopen):
        out = AssetFeedReranker().rerank("q", docs, top_k=5)
    assert [len(c["documents"]) for c in calls] == [100, 100, 50]
    # top_n applies globally: the best candidates are in the last batch
    assert [r.original_index for r in out] == [249, 248, 247, 246, 245]
    assert [r.text for r in out] == ["249", "248", "247", "246", "245"]
    with patch(_OPEN, urlopen):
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
    urlopen, calls = _fake_api(lambda d: int(d))
    with patch(_OPEN, urlopen):
        out = reranker.rerank("q", [str(i) for i in range(120)], top_k=2)
    assert len(calls) == 2
    assert [r.original_index for r in out] == [119, 118]


def test_http_errors_are_mapped(monkeypatch):
    monkeypatch.setenv("ASSETFEED_API_KEY", "k")
    err = urllib.error.HTTPError("u", 402, "Payment Required", {}, None)
    with patch(_OPEN, side_effect=err):
        with pytest.raises(RuntimeError, match="402"):
            AssetFeedReranker().rerank("q", ["a"])


@pytest.mark.parametrize("top_k", [0, -1])
def test_top_k_zero_makes_no_request(monkeypatch, top_k):
    monkeypatch.setenv("ASSETFEED_API_KEY", "k")
    with patch(_OPEN) as urlopen:
        assert AssetFeedReranker().rerank("q", ["a", "b"], top_k=top_k) == []
    urlopen.assert_not_called()


@pytest.mark.parametrize("index", [-1, 100, True, 0.0])
def test_invalid_index_cannot_select_another_batch(index):
    with patch(_OPEN, return_value=_response([{"index": index, "relevance_score": 0.5}])):
        with pytest.raises(RuntimeError, match="batch index"):
            AssetFeedReranker(api_key="k").rerank("q", ["text"] * 101, top_k=1)


@pytest.mark.parametrize("score", [float("nan"), float("inf"), "0.5", True])
def test_invalid_score_is_rejected(score):
    with patch(_OPEN, return_value=_response([{"index": 0, "relevance_score": score}])):
        with pytest.raises(RuntimeError, match="relevance score"):
            AssetFeedReranker(api_key="k").rerank("q", ["text"])


def test_duplicate_index_is_rejected():
    repeated = {"index": 0, "relevance_score": 0.5}
    with patch(_OPEN, return_value=_response([repeated, repeated])):
        with pytest.raises(RuntimeError, match="duplicate batch index"):
            AssetFeedReranker(api_key="k").rerank("q", ["a", "b"])


@pytest.mark.parametrize(
    ("body", "error"),
    [(b'{"results":[]}', "expected 1 results"), (b"not JSON", "invalid JSON")],
)
def test_incomplete_or_malformed_response_is_rejected(body, error):
    with patch(_OPEN, return_value=io.BytesIO(body)):
        with pytest.raises(RuntimeError, match=error):
            AssetFeedReranker(api_key="k").rerank("q", ["text"])


def test_request_does_not_follow_redirect():
    headers = Message()
    headers["Location"] = "https://elsewhere.invalid/rerank"
    response = urllib.response.addinfourl(io.BytesIO(), headers, "https://api.assetfeed.com", 302)
    response.msg = "Found"

    with patch("urllib.request.HTTPSHandler.https_open", return_value=response) as request:
        with pytest.raises(RuntimeError, match="HTTP 302"):
            AssetFeedReranker(api_key="k").rerank("q", ["text"])
    request.assert_called_once()
