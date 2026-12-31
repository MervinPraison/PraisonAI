"""``crawl`` fetches each page once, however many ``#fragment`` links point at it.

A fragment only names a spot inside a document; the server never sees it.
Skip links (``#main``), back-to-top links (``#top``) and in-page anchors are on
most real pages, so treating ``page#x`` as a new URL made the crawler fetch the
same page again and return it several times, using up ``max_pages``.
"""

from types import SimpleNamespace
from urllib.parse import urldefrag

import pytest
from praisonaiagents.tools import url_safety
from praisonaiagents.tools.spider_tools import SpiderTools

pytest.importorskip("bs4")
pytest.importorskip("lxml")

HOME = "https://example.com/"
ABOUT = "https://example.com/about"

PAGES = {
    HOME: (
        "<html><head><title>Home</title></head><body>"
        '<a href="#main">Skip to content</a>'
        '<a href="/about">About</a>'
        '<a href="/about#team">Team</a>'
        "</body></html>"
    ),
    ABOUT: (
        "<html><head><title>About</title></head><body>"
        '<a href="#top">Back to top</a>'
        '<a href="/">Home</a>'
        "</body></html>"
    ),
}


@pytest.fixture
def fetched(monkeypatch):
    calls = []

    def fake_fetch(url, **kwargs):
        calls.append(url)
        page = urldefrag(url)[0]
        if page not in PAGES:
            raise AssertionError(f"unexpected fetch: {url}")
        # Like safe_fetch, the response URL is the requested URL.
        return SimpleNamespace(
            url=url,
            status_code=200,
            encoding="utf-8",
            headers={},
            text=PAGES[page],
            raise_for_status=lambda: None,
        )

    monkeypatch.setattr(url_safety, "safe_fetch", fake_fetch)
    monkeypatch.setattr(SpiderTools, "_validate_url", lambda self, url: True)
    return calls


def test_crawl_ignores_fragment_links(fetched):
    results = SpiderTools().crawl(HOME, max_pages=10, delay=0)

    assert sorted(r["url"] for r in results) == [HOME, ABOUT]
    assert sorted(fetched) == [HOME, ABOUT]
