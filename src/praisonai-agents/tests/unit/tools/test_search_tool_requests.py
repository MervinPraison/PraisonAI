"""What the Exa, Tavily, DuckDuckGo and SearxNG tools send, and what they hand back."""

import asyncio
import sys
import types

import pytest

from praisonaiagents.tools import (
    duckduckgo_tools, exa_tools, searxng_tools, tavily_tools, url_safety, web_search,
)

BASE = {"url": "u", "id": "i", "title": "t", "published_date": None, "author": None}
CONTENT = {"text": "body", "highlights": ["h"], "highlight_scores": [0.5]}
FILTERS = {
    "include_domains": ["a.com"], "exclude_domains": ["b.com"],
    "start_crawl_date": "2024-01-01", "end_crawl_date": "2024-01-02",
    "start_published_date": "2024-01-03", "end_published_date": "2024-01-04",
    "category": "news",
}
WORDS = {"type": "fast", "include_text": ["x"], "exclude_text": ["y"]}
CONTENTS = {"text": {"max_characters": 9}, "highlights": True}


@pytest.fixture
def sent(monkeypatch):
    """Fake Exa and Tavily packages that record each request."""
    calls = []

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        def __getattr__(self, name):
            def call(**kwargs):
                calls.append((name, kwargs))
                if kwargs.get("query") == "fail":
                    raise RuntimeError("quota")
                item = types.SimpleNamespace(url="u", id="i", title="t", summary="s", **CONTENT)
                empty = types.SimpleNamespace(url="u", id="i", title="t", text="", highlights=None)
                return types.SimpleNamespace(
                    results=[item, empty], request_id="r", answer="42", citations=[item, empty],
                )
            return call

    class AsyncClient(Client):
        def __getattr__(self, name):
            call = super().__getattr__(name)

            async def acall(**kwargs):
                return call(**kwargs)
            return acall

    monkeypatch.setitem(sys.modules, "exa_py", types.SimpleNamespace(Exa=Client))
    monkeypatch.setitem(sys.modules, "tavily", types.SimpleNamespace(TavilyClient=Client, AsyncTavilyClient=AsyncClient))
    monkeypatch.setattr(exa_tools.util, "find_spec", lambda name: object())
    monkeypatch.setenv("EXA_API_KEY", "k")
    monkeypatch.setenv("TAVILY_API_KEY", "k")
    return calls


@pytest.mark.parametrize("method, options, defaults, extra, fields", [
    ("search", {**FILTERS, **WORDS, "additional_queries": ["z"]}, {}, {"autopromptString": None}, {}),
    ("search_and_contents", {**FILTERS, **WORDS, **CONTENTS, "summary": {"query": "s"}}, {"text": True}, {}, {**CONTENT, "summary": "s"}),
    ("find_similar", {**FILTERS, "exclude_source_domain": True}, {}, {}, {}),
    ("find_similar_and_contents", {**FILTERS, **CONTENTS, "exclude_source_domain": True}, {"text": True}, {}, CONTENT),
])
def test_exa_sends_only_the_given_options(sent, method, options, defaults, extra, fields):
    subject = {"url" if "similar" in method else "query": "q"}
    run = getattr(exa_tools.ExaTools(), method)

    assert run(**subject, num_results=3, **options) == {
        "results": [{**BASE, **fields}, BASE], "requestId": "r", **extra,
    }
    run(**subject)
    run(**subject, **{name: type(value)() for name, value in options.items()})
    assert sent == [
        (method, {**subject, "num_results": 3, **options}),
        (method, {**subject, "num_results": 10, **defaults}),
        (method, {**subject, "num_results": 10}),
    ]


@pytest.mark.parametrize("call, prefix", [
    (lambda: exa_tools.exa_search("fail"), "Exa search"),
    (lambda: exa_tools.exa_search_contents("fail"), "Exa search_and_contents"),
    (lambda: exa_tools.exa_answer("fail"), "Exa answer"),
    (lambda: tavily_tools.tavily_search("fail"), "Tavily search"),
    (lambda: asyncio.run(tavily_tools.tavily_search_async("fail")), "Tavily async search"),
])
def test_a_failed_request_is_named(sent, call, prefix):
    assert call() == {"error": f"{prefix} error: quota"}


@pytest.mark.parametrize("call", [
    lambda: exa_tools.exa_search("q"), lambda: exa_tools.exa_search_contents("q"),
    lambda: exa_tools.exa_find_similar("q"), lambda: exa_tools.exa_answer("q"),
])
def test_exa_functions_say_that_the_key_is_missing(sent, monkeypatch, call):
    monkeypatch.delenv("EXA_API_KEY")
    assert call() == {"error": "EXA_API_KEY environment variable is not set. Please set it to use Exa tools."}
    assert sent == []


def test_exa_functions_pass_their_arguments_on(sent):
    exa_tools.exa_search("q", 2, "fast", "news", ["a"], ["b"], "s", "e")
    exa_tools.exa_search_contents("q", False, True, 2, "fast", "news", ["a"], ["b"])
    exa_tools.exa_find_similar("q")
    shared = {"num_results": 2, "type": "fast", "category": "news", "include_domains": ["a"], "exclude_domains": ["b"]}
    assert sent == [
        ("search", {"query": "q", **shared, "start_published_date": "s", "end_published_date": "e"}),
        ("search_and_contents", {"query": "q", "highlights": True, **shared}),
        ("find_similar", {"url": "q", "num_results": 10, "exclude_source_domain": True}),
    ]
    assert exa_tools.exa_answer("q", text=True)["citations"] == [{**BASE, "text": "body"}, BASE]


def test_tavily_sync_and_async_send_the_same_search(sent):
    options = {
        "search_depth": "advanced", "topic": "news", "max_results": 2, "include_answer": True,
        "include_raw_content": True, "include_images": True,
        "include_domains": ["a"], "exclude_domains": ["b"], "time_range": "day",
    }
    tavily_tools.tavily_search("q", **options)
    asyncio.run(tavily_tools.tavily_search_async("q", **options))
    tavily_tools.tavily_search("q")
    asyncio.run(tavily_tools.tavily_search_async("q"))
    default = {
        "query": "q", "search_depth": "basic", "topic": "general", "max_results": 5,
        "include_answer": False, "include_images": False,
    }
    assert sent == [
        ("search", {"query": "q", **options}),
        ("search", {"query": "q", **options}),
        ("search", {**default, "include_raw_content": True}),
        ("search", {**default, "include_raw_content": False}),
    ]


def test_duckduckgo_results_name_their_provider_only_in_web_search(monkeypatch):
    class DDGS:
        def text(self, query, max_results):
            return [{"title": query, "href": "u", "body": "b"}] * max_results

    monkeypatch.setitem(sys.modules, "ddgs", types.SimpleNamespace(DDGS=DDGS))
    monkeypatch.setattr(duckduckgo_tools.util, "find_spec", lambda name: object())
    item = {"title": "q", "url": "u", "snippet": "b"}
    assert duckduckgo_tools.internet_search("q", 2) == [item, item]
    assert web_search._search_duckduckgo("q", 1) == [{**item, "provider": "duckduckgo"}]


def test_searxng_request_and_results(monkeypatch):
    seen = []

    def fetch(url, **options):
        seen.append((url, options))
        body = {"results": [{"title": "t", "url": "u", "content": "c"}, {}, {}]}
        return types.SimpleNamespace(raise_for_status=lambda: None, json=lambda: body)

    monkeypatch.setattr(url_safety, "safe_fetch", fetch)
    monkeypatch.setenv("SEARXNG_URL", "http://127.0.0.1:9/search")
    first, second = {"title": "t", "url": "u", "snippet": "c"}, {"title": "", "url": "", "snippet": ""}
    assert searxng_tools.searxng_search("q", 2) == [first, second]
    assert web_search._search_searxng("q", 2) == [
        {**first, "provider": "searxng"}, {**second, "provider": "searxng"},
    ]
    request = {
        "params": {"q": "q", "format": "json", "engines": "google,bing,duckduckgo", "safesearch": "1"},
        "timeout": 10,
        "allowlist": url_safety.searxng_allowlist(),
    }
    # Both searxng_search and web_search honor SEARXNG_URL.
    assert seen == [("http://127.0.0.1:9/search", request), ("http://127.0.0.1:9/search", request)]
