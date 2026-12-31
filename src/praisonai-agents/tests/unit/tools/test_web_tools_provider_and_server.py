"""TOOL-16: web tools honor the given provider and server address.

Covers search_web, exa_tools, searxng_tools and web_crawl without network calls.
"""

from __future__ import annotations

import importlib.machinery
import sys
import types

import pytest

from praisonaiagents.policy import PolicyEngine, create_network_policy
from praisonaiagents.tools import (
    exa_tools,
    searxng_tools,
    url_safety,
    web_crawl_tools,
    web_search,
)
from praisonaiagents.tools.url_safety import egress_policy_scope


def _only(host: str):
    engine = PolicyEngine()
    engine.add_policy(create_network_policy(allow_hosts=[host]))
    return egress_policy_scope(engine)


def _fake_exa(monkeypatch):
    """Install a fake exa_py package that records Exa(...) constructor args."""
    inits = []

    class FakeExa:
        def __init__(self, *args, **kwargs):
            inits.append((args, kwargs))

        def search(self, **kwargs):
            return types.SimpleNamespace(results=[], autoprompt_string=None, request_id="r")

        def search_and_contents(self, **kwargs):
            item = types.SimpleNamespace(url="https://example.com", id="1", title="T", text="body")
            return types.SimpleNamespace(results=[item], request_id="r")

    mod = types.ModuleType("exa_py")
    mod.__spec__ = importlib.machinery.ModuleSpec("exa_py", None)
    mod.Exa = FakeExa
    monkeypatch.setitem(sys.modules, "exa_py", mod)
    monkeypatch.setenv("EXA_API_KEY", "exa-test-key")
    return inits


# ---------------------------------------------------------------------------
# search_web provider selection
# ---------------------------------------------------------------------------

def test_search_web_rejects_unknown_provider_without_fallback(monkeypatch):
    called = []

    def fake_ddg(q, m=5):
        called.append("duckduckgo")
        return [{"title": "t", "url": "u", "snippet": "s", "provider": "duckduckgo"}]

    providers = [("duckduckgo", lambda: (True, None), fake_ddg)]
    monkeypatch.setattr(web_search, "SEARCH_PROVIDERS", providers)
    monkeypatch.setattr(web_search, "SELECTABLE_SEARCH_PROVIDERS", providers)
    monkeypatch.delenv("WEB_SEARCH_PROVIDER", raising=False)

    res = web_search.search_web("ai news", providers="nonexistent")
    assert called == []
    assert "error" in res[0]
    assert "nonexistent" in res[0]["error"]

    res_list = web_search.search_web("ai news", providers=["foo", "bar"])
    assert called == []
    assert "foo" in res_list[0]["error"] and "bar" in res_list[0]["error"]


def test_search_web_rejects_unknown_env_provider_without_fallback(monkeypatch):
    called = []

    def fake_ddg(q, m=5):
        called.append("duckduckgo")
        return [{"title": "t", "url": "u", "snippet": "s", "provider": "duckduckgo"}]

    providers = [("duckduckgo", lambda: (True, None), fake_ddg)]
    monkeypatch.setattr(web_search, "SEARCH_PROVIDERS", providers)
    monkeypatch.setattr(web_search, "SELECTABLE_SEARCH_PROVIDERS", providers)
    monkeypatch.setenv("WEB_SEARCH_PROVIDER", "not_a_provider")

    res = web_search.search_web("ai news")
    assert called == []
    assert "error" in res[0]
    assert "not_a_provider" in res[0]["error"]


def test_search_web_blank_provider_uses_default_order(monkeypatch):
    called = []

    def fake_ddg(q, m=5):
        called.append("duckduckgo")
        return [{"title": "t", "url": "u", "snippet": "s", "provider": "duckduckgo"}]

    providers = [("duckduckgo", lambda: (True, None), fake_ddg)]
    monkeypatch.setattr(web_search, "SEARCH_PROVIDERS", providers)
    monkeypatch.setattr(web_search, "SELECTABLE_SEARCH_PROVIDERS", providers)
    monkeypatch.setenv("WEB_SEARCH_PROVIDER", "   ")

    res = web_search.search_web("ai news")
    assert called == ["duckduckgo"]
    assert res[0]["provider"] == "duckduckgo"


def test_check_searxng_requires_httpx_not_requests(monkeypatch):
    monkeypatch.setattr(web_search.util, "find_spec", lambda name: object() if name == "httpx" else None)
    assert web_search._check_searxng() == (True, None)

    monkeypatch.setattr(web_search.util, "find_spec", lambda name: object() if name == "requests" else None)
    ok, reason = web_search._check_searxng()
    assert not ok and "httpx" in reason


# ---------------------------------------------------------------------------
# Exa custom server address (EXA_BASE_URL and ExaTools(base_url=...))
# ---------------------------------------------------------------------------

def test_exa_uses_exa_base_url_env_in_web_search_and_exa_tools(monkeypatch):
    inits = _fake_exa(monkeypatch)
    monkeypatch.setenv("EXA_BASE_URL", "https://exa.mycorp.example")

    exa_tools.ExaTools().search("hello")
    res = web_search._search_exa("hello")

    assert res[0]["provider"] == "exa"
    assert inits == [
        (("exa-test-key",), {"base_url": "https://exa.mycorp.example"}),
        (("exa-test-key",), {"base_url": "https://exa.mycorp.example"}),
    ]


def test_exa_omits_base_url_when_unset_or_blank(monkeypatch):
    inits = _fake_exa(monkeypatch)
    monkeypatch.setenv("EXA_BASE_URL", "   ")

    exa_tools.ExaTools().search("hello")
    web_search._search_exa("hello")

    assert inits == [(("exa-test-key",), {}), (("exa-test-key",), {})]


def test_exa_tools_explicit_base_url_overrides_env_and_checks_egress(monkeypatch):
    inits = _fake_exa(monkeypatch)
    monkeypatch.setenv("EXA_BASE_URL", "https://env.example.com")

    tools = exa_tools.ExaTools(api_key="given-key", base_url="https://explicit.example.com")
    with _only("env.example.com"):
        denied = tools.search("hello")
    assert "error" in denied and "explicit.example.com" in denied["error"]
    assert inits == []

    with _only("explicit.example.com"):
        ok = tools.search("hello")
    assert "error" not in ok
    assert inits == [(("given-key",), {"base_url": "https://explicit.example.com"})]

    # Cached client keeps checking its own host even if EXA_BASE_URL changes later.
    monkeypatch.setenv("EXA_BASE_URL", "https://other.example.com")
    with _only("other.example.com"):
        blocked_later = tools.search("again")
    assert "error" in blocked_later and "explicit.example.com" in blocked_later["error"]


# ---------------------------------------------------------------------------
# SearxNG custom server address (SEARXNG_URL and searxng_url)
# ---------------------------------------------------------------------------

def test_searxng_search_honors_env_and_explicit_override(monkeypatch):
    seen = []

    def fake_fetch(url, **kwargs):
        seen.append(url)
        return types.SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"results": [{"title": "T", "url": "https://example.com", "content": "C"}]},
        )

    monkeypatch.setattr(url_safety, "safe_fetch", fake_fetch)
    monkeypatch.setenv("SEARXNG_URL", "http://127.0.0.1:18080/search")

    assert searxng_tools.searxng_search("q")[0]["title"] == "T"
    assert searxng_tools.searxng("q")[0]["title"] == "T"
    assert searxng_tools.searxng_search("q", searxng_url="http://127.0.0.1:19090/search")[0]["title"] == "T"

    assert seen == [
        "http://127.0.0.1:18080/search",
        "http://127.0.0.1:18080/search",
        "http://127.0.0.1:19090/search",
    ]


def test_searxng_blank_env_falls_back_to_default_and_ssrf_stays_enforced(monkeypatch):
    seen = []

    def fake_fetch(url, **kwargs):
        seen.append(url)
        return types.SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"results": [{"title": "T", "url": "https://example.com", "content": "C"}]},
        )

    monkeypatch.setattr(url_safety, "safe_fetch", fake_fetch)
    monkeypatch.setenv("SEARXNG_URL", "   ")

    searxng_tools.searxng_search("q")
    web_search._search_searxng("q")
    assert seen == [web_search.DEFAULT_SEARXNG_URL, web_search.DEFAULT_SEARXNG_URL]

    # SSRF guard remains enforced on SEARXNG_URL.
    monkeypatch.delenv("ALLOW_LOCAL_CRAWL", raising=False)
    monkeypatch.setenv("SEARXNG_URL", "http://169.254.169.254/latest/meta-data/")
    blocked = searxng_tools.searxng_search("q")
    assert "blocked" in blocked[0]["error"].lower()
    assert len(seen) == 2


# ---------------------------------------------------------------------------
# web_crawl provider selection
# ---------------------------------------------------------------------------

def test_web_crawl_honors_explicit_provider_and_refuses_unavailable(monkeypatch):
    crawl_calls = []
    monkeypatch.setattr(web_crawl_tools, "_is_safe_crawl_url", lambda u: True)
    monkeypatch.setattr(
        web_crawl_tools,
        "_crawl_with_httpx",
        lambda urls: crawl_calls.append(("httpx", urls))
        or [{"url": u, "content": "ok", "title": "", "provider": "httpx"} for u in urls],
    )
    monkeypatch.setattr(
        web_crawl_tools,
        "_crawl_with_crawl4ai",
        lambda urls: crawl_calls.append(("crawl4ai", urls))
        or [{"url": u, "content": "ok", "title": "", "provider": "crawl4ai"} for u in urls],
    )
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.setenv("SPIDER_API_KEY", "spider-key")

    # Unimplemented spider is not advertised even when SPIDER_API_KEY is set.
    assert "spider" not in web_crawl_tools.get_available_crawl_providers()

    # Requesting an unavailable provider returns an error instead of falling back.
    tavily_err = web_crawl_tools.web_crawl("https://example.com", provider="tavily")
    assert "error" in tavily_err and "tavily" in tavily_err["error"].lower()
    assert "TAVILY_API_KEY" in tavily_err["error"]

    # Requesting an unknown / unimplemented provider returns an error.
    for bad in ("bogus", "spider"):
        err = web_crawl_tools.web_crawl("https://example.com", provider=bad)
        assert "error" in err and bad in err["error"].lower()

    assert crawl_calls == []

    # Case-insensitive / padded explicit provider selects that provider, not available[0].
    monkeypatch.setattr(web_crawl_tools, "_get_available_crawl_providers", lambda: ["crawl4ai", "httpx"])
    res = web_crawl_tools.web_crawl("https://example.com", provider=" HTTPX ")
    assert res["provider"] == "httpx"
    assert crawl_calls == [("httpx", ["https://example.com"])]


def test_web_crawl_refuses_explicit_tavily_when_blocked_by_egress(monkeypatch):
    crawl_calls = []
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")
    monkeypatch.setattr(web_crawl_tools, "_is_safe_crawl_url", lambda u: True)
    monkeypatch.setattr(
        web_crawl_tools,
        "_crawl_with_httpx",
        lambda urls: crawl_calls.append("httpx") or [{"url": u, "content": "x", "title": "", "provider": "httpx"} for u in urls],
    )
    mod = types.ModuleType("tavily")
    mod.__spec__ = importlib.machinery.ModuleSpec("tavily", None)
    monkeypatch.setitem(sys.modules, "tavily", mod)

    with _only("example.com"):
        res = web_crawl_tools.web_crawl("https://example.com", provider="tavily")

    assert "error" in res
    assert "tavily" in res["error"].lower()
    assert "api.tavily.com" in res["error"]
    assert crawl_calls == []
