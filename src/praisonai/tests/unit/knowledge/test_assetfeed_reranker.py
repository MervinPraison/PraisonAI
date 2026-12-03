"""Tests for AssetFeedReranker (no network: urllib is mocked)."""

import io
import urllib.error
import json
from unittest.mock import patch

import pytest

from praisonai.adapters.rerankers import AssetFeedReranker


def _response(results):
    return io.BytesIO(json.dumps({"results": results}).encode())


def test_requires_api_key(monkeypatch):
    monkeypatch.delenv("ASSETFEED_API_KEY", raising=False)
    with pytest.raises(ValueError):
        AssetFeedReranker()


def test_rerank_maps_results_and_sends_request(monkeypatch):
    monkeypatch.setenv("ASSETFEED_API_KEY", "k")
    docs = ["a", "b", "c"]
    with patch("urllib.request.urlopen", return_value=_response(
        [{"index": 2, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.1}]
    )) as urlopen:
        out = AssetFeedReranker().rerank("q", docs, top_k=2)
    assert [(r.text, r.original_index, r.score) for r in out] == [("c", 2, 0.9), ("a", 0, 0.1)]
    req = urlopen.call_args[0][0]
    body = json.loads(req.data)
    assert body["model"] == "assetfeed/assetfeed-rerank-v1" and body["top_n"] == 2
    assert req.get_header("Authorization") == "Bearer k"
    assert not req.get_header("User-agent").startswith("Python-urllib")


def _fake_api(score_of):
    """urlopen stand-in: scores every document in the request with score_of(doc)."""
    calls = []

    def urlopen(req, timeout=None):
        body = json.loads(req.data)
        calls.append(body)
        ranked = sorted(
            ({"index": i, "relevance_score": score_of(d)} for i, d in enumerate(body["documents"])),
            key=lambda r: r["relevance_score"], reverse=True,
        )[: body["top_n"]]
        return _response(ranked)

    return urlopen, calls


def test_up_to_100_documents_is_one_request(monkeypatch):
    monkeypatch.setenv("ASSETFEED_API_KEY", "k")
    urlopen, calls = _fake_api(lambda d: int(d) / 1000)
    with patch("urllib.request.urlopen", urlopen):
        out = AssetFeedReranker().rerank("q", [str(i) for i in range(100)], top_k=3)
    assert len(calls) == 1 and len(calls[0]["documents"]) == 100
    assert [r.original_index for r in out] == [99, 98, 97]


def test_more_than_100_documents_are_all_scored(monkeypatch):
    monkeypatch.setenv("ASSETFEED_API_KEY", "k")
    urlopen, calls = _fake_api(lambda d: int(d) / 1000)
    docs = [str(i) for i in range(250)]
    with patch("urllib.request.urlopen", urlopen):
        out = AssetFeedReranker().rerank("q", docs, top_k=5)
    assert [len(c["documents"]) for c in calls] == [100, 100, 50]
    # top_n applies globally: the best candidates are in the last batch
    assert [r.original_index for r in out] == [249, 248, 247, 246, 245]
    assert [r.text for r in out] == ["249", "248", "247", "246", "245"]
    with patch("urllib.request.urlopen", urlopen):
        everything = AssetFeedReranker().rerank("q", docs)
    assert sorted(r.original_index for r in everything) == list(range(250))
    assert everything[0].original_index == 249


def test_registered_adapter_reaches_api(monkeypatch):
    """Configured entry point: register_default_adapters() + the core registry."""
    from praisonai.adapters import register_default_adapters
    from praisonaiagents.knowledge.rerankers import get_reranker_registry

    monkeypatch.setenv("ASSETFEED_API_KEY", "k")
    register_default_adapters()
    reranker = get_reranker_registry().get("assetfeed")
    assert isinstance(reranker, AssetFeedReranker)
    urlopen, calls = _fake_api(lambda d: int(d))
    with patch("urllib.request.urlopen", urlopen):
        out = reranker.rerank("q", [str(i) for i in range(120)], top_k=2)
    assert len(calls) == 2
    assert [r.original_index for r in out] == [119, 118]


def test_http_errors_are_mapped(monkeypatch):
    monkeypatch.setenv("ASSETFEED_API_KEY", "k")
    err = urllib.error.HTTPError("u", 402, "Payment Required", {}, None)
    with patch("urllib.request.urlopen", side_effect=err):
        with pytest.raises(RuntimeError, match="402"):
            AssetFeedReranker().rerank("q", ["a"])


@pytest.mark.parametrize("top_k", [0, -1])
def test_top_k_zero_makes_no_request(monkeypatch, top_k):
    monkeypatch.setenv("ASSETFEED_API_KEY", "k")
    with patch("urllib.request.urlopen") as urlopen:
        assert AssetFeedReranker().rerank("q", ["a", "b"], top_k=top_k) == []
    urlopen.assert_not_called()
