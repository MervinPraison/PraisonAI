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


def test_documents_clamped_to_100(monkeypatch):
    monkeypatch.setenv("ASSETFEED_API_KEY", "k")
    docs = [str(i) for i in range(150)]
    with patch("urllib.request.urlopen", return_value=_response([])) as urlopen:
        AssetFeedReranker().rerank("q", docs, top_k=500)
    body = json.loads(urlopen.call_args[0][0].data)
    assert len(body["documents"]) == 100 and body["top_n"] == 100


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
