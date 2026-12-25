"""search_web's Exa provider asks for page contents in a way the Exa SDK accepts."""

import sys
import types
from types import SimpleNamespace
from typing import ClassVar

import pytest

from praisonaiagents.tools import web_search


class _FakeExa:
    """Mirrors exa_py.Exa: search() has keyword-only options and no text= option."""

    calls: ClassVar[list[dict]] = []

    def __init__(self, api_key=None):
        pass

    def search(self, query, *, num_results=None, contents=None, include_domains=None):
        raise AssertionError("search_web should ask for contents through search_and_contents")

    def search_and_contents(self, query, **kwargs):
        self.calls.append(kwargs)
        result = SimpleNamespace(
            title="Exa result",
            url="https://example.com/page",
            text="full page text",
            highlights=["a highlight"],
        )
        return SimpleNamespace(results=[result])


@pytest.fixture
def fake_exa(monkeypatch):
    _FakeExa.calls = []
    monkeypatch.setitem(sys.modules, "exa_py", types.SimpleNamespace(Exa=_FakeExa))
    monkeypatch.setenv("EXA_API_KEY", "test-key")
    return _FakeExa


def test_exa_full_text_returns_page_text(fake_exa):
    results = web_search._search_exa("python", max_results=3)

    assert results == [{
        "title": "Exa result",
        "url": "https://example.com/page",
        "snippet": "full page text",
        "provider": "exa",
    }]
    assert fake_exa.calls == [{"num_results": 3, "text": True}]


def test_exa_highlights_only_requests_highlights(fake_exa):
    results = web_search._search_exa("python", max_results=2, full_text=False)

    assert results[0]["snippet"] == "a highlight"
    assert fake_exa.calls == [{"num_results": 2, "highlights": True, "text": False}]


def test_search_web_uses_exa_results(fake_exa, monkeypatch):
    monkeypatch.setattr(web_search, "_check_provider_egress", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        web_search, "SELECTABLE_SEARCH_PROVIDERS",
        [("exa", lambda: (True, None), web_search._search_exa)],
    )

    results = web_search.search_web("python", max_results=1, providers=["exa"])

    assert results[0]["provider"] == "exa"
    assert results[0]["snippet"] == "full page text"
