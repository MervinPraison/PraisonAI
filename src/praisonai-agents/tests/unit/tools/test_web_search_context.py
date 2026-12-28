"""Unit tests for search_web's Context.dev provider."""

from types import SimpleNamespace

import pytest
import requests

from praisonaiagents.tools import web_search


class _FakeResponse:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


def test_check_context_requires_api_key(monkeypatch):
    monkeypatch.delenv("CONTEXT_DEV_API_KEY", raising=False)
    monkeypatch.delenv("CONTEXT_API_KEY", raising=False)
    ok, reason = web_search._check_context()
    assert not ok
    assert "CONTEXT_DEV_API_KEY" in reason

    monkeypatch.setenv("CONTEXT_API_KEY", "ctxt-fallback")
    ok, reason = web_search._check_context()
    assert ok
    assert reason is None


def test_search_context_normalizes_results_and_disables_redirects(monkeypatch):
    monkeypatch.setenv("CONTEXT_DEV_API_KEY", "ctxt-test-key")
    monkeypatch.delenv("CONTEXT_DEV_BASE_URL", raising=False)
    captured = {}

    def fake_post(url, headers=None, json=None, timeout=None, allow_redirects=None):
        captured.update(
            url=url,
            headers=headers,
            json=json,
            timeout=timeout,
            allow_redirects=allow_redirects,
        )
        return _FakeResponse(
            {
                "results": [
                    {
                        "title": "Context Docs",
                        "url": "https://docs.context.dev/search/web",
                        "description": "Search the web with Context.dev.",
                    },
                    {
                        "title": "Highlights Example",
                        "url": "https://example.com/highlights",
                        "highlights": ["First passage", "Second passage"],
                    },
                ]
            }
        )

    monkeypatch.setattr(requests, "post", fake_post)
    results = web_search._search_context("ai search", max_results=2)

    assert results == [
        {
            "title": "Context Docs",
            "url": "https://docs.context.dev/search/web",
            "snippet": "Search the web with Context.dev.",
            "provider": "context",
        },
        {
            "title": "Highlights Example",
            "url": "https://example.com/highlights",
            "snippet": "First passage\nSecond passage",
            "provider": "context",
        },
    ]
    assert captured["url"] == "https://api.context.dev/v1/search"
    assert captured["headers"]["Authorization"] == "Bearer ctxt-test-key"
    assert captured["json"] == {
        "query": "ai search",
        "index": {"id": "web"},
        "limit": 2,
    }
    assert captured["allow_redirects"] is False


def test_search_context_rejects_redirects(monkeypatch):
    monkeypatch.setenv("CONTEXT_DEV_API_KEY", "ctxt-test-key")
    monkeypatch.setattr(
        requests,
        "post",
        lambda *args, **kwargs: _FakeResponse({}, status_code=302),
    )

    with pytest.raises(RuntimeError, match="redirect"):
        web_search._search_context("ai search", max_results=3)


def test_search_web_uses_context_results(monkeypatch):
    monkeypatch.setenv("CONTEXT_DEV_API_KEY", "ctxt-test-key")
    monkeypatch.setattr(web_search, "_check_provider_egress", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        requests,
        "post",
        lambda *args, **kwargs: _FakeResponse(
            {
                "results": [
                    {
                        "title": "Context Result",
                        "url": "https://example.com/context",
                        "description": "Context snippet",
                    }
                ]
            }
        ),
    )

    results = web_search.search_web("python", max_results=1, providers=["context"])

    assert results == [
        {
            "title": "Context Result",
            "url": "https://example.com/context",
            "snippet": "Context snippet",
            "provider": "context",
        }
    ]


def test_search_context_handles_empty_and_insecure_base_url(monkeypatch):
    monkeypatch.setenv("CONTEXT_DEV_API_KEY", "ctxt-test-key")
    monkeypatch.setenv("CONTEXT_DEV_BASE_URL", "   ")
    captured = {}

    def fake_post(url, headers=None, json=None, timeout=None, allow_redirects=None):
        captured["url"] = url
        return _FakeResponse({"results": []})

    monkeypatch.setattr(requests, "post", fake_post)
    assert web_search._search_context("q", max_results=1) == []
    assert captured["url"] == "https://api.context.dev/v1/search"

    monkeypatch.setenv("CONTEXT_DEV_BASE_URL", "http://insecure.example/v1/search")
    with pytest.raises(ValueError, match="https://"):
        web_search._search_context("q", max_results=1)
