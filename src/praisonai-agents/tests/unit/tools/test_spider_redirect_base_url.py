"""Links found on a redirected page resolve against the page's final URL.

``safe_fetch`` follows redirects, so ``http://example.com/docs`` can be served
from ``https://www.example.com/docs/``. Relative ``href``/``src`` values must be
joined with that final URL (as a browser does), and the same-domain filters in
``extract_links`` / ``crawl`` must accept the host the page was served from.
"""

from types import SimpleNamespace

import pytest
from praisonaiagents.tools import url_safety
from praisonaiagents.tools.spider_tools import SpiderTools

pytest.importorskip("bs4")
pytest.importorskip("lxml")

START = "http://example.com/docs"
FINAL = "https://www.example.com/docs/"

PAGES = {
    FINAL: (
        '<html><head><title>Docs</title></head><body>'
        '<a href="intro.html">Intro</a>'
        '<a href="/about">About</a>'
        '<a href="https://other.org/x">Elsewhere</a>'
        '<a href="./">Docs home</a>'
        '<img src="logo.png">'
        '</body></html>'
    ),
    "https://www.example.com/docs/intro.html": "<html><body>intro</body></html>",
    "https://www.example.com/about": "<html><body>about</body></html>",
}
REDIRECTS = {START: FINAL}


@pytest.fixture
def spider(monkeypatch):
    def fake_fetch(url, **kwargs):
        final = REDIRECTS.get(url, url)
        if final not in PAGES:
            raise AssertionError(f"unexpected fetch: {url}")
        return SimpleNamespace(
            url=final,
            status_code=200,
            encoding="utf-8",
            headers={},
            text=PAGES[final],
            raise_for_status=lambda: None,
        )

    monkeypatch.setattr(url_safety, "safe_fetch", fake_fetch)
    monkeypatch.setattr(SpiderTools, "_validate_url", lambda self, url: True)
    return SpiderTools()


def test_scrape_page_resolves_relative_urls_against_final_url(spider):
    result = spider.scrape_page(START, extract_links=True, extract_images=True)

    assert result["url"] == FINAL
    assert [link["url"] for link in result["links"]] == [
        "https://www.example.com/docs/intro.html",
        "https://www.example.com/about",
        "https://other.org/x",
        FINAL,
    ]
    assert [img["src"] for img in result["images"]] == [
        "https://www.example.com/docs/logo.png"
    ]


def test_extract_links_keeps_links_on_redirected_host(spider):
    links = spider.extract_links(START)

    assert [link["url"] for link in links] == [
        "https://www.example.com/docs/intro.html",
        "https://www.example.com/about",
        FINAL,
    ]


def test_crawl_follows_links_on_redirected_host(spider):
    results = spider.crawl(START, max_pages=5, delay=0)

    # The start page links back to itself ("./" -> FINAL); it is returned once.
    assert sorted(r["url"] for r in results) == sorted(PAGES)
