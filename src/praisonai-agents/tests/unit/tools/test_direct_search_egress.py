"""The search tools that name their provider ask the egress policy, as search_web does."""
import asyncio
import importlib.machinery
import sys
import types
from unittest.mock import MagicMock

import pytest

from praisonaiagents.policy import PolicyEngine, create_network_policy
from praisonaiagents.tools import duckduckgo_tools, exa_tools, tavily_tools, web_crawl_tools, youdotcom_tools
from praisonaiagents.tools.url_safety import egress_policy_scope


def _only(host):
    engine = PolicyEngine()
    engine.add_policy(create_network_policy(allow_hosts=[host]))
    return egress_policy_scope(engine)


@pytest.fixture
def sent(monkeypatch):
    """Provider packages that record each request instead of sending it."""
    calls = []

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        def __getattr__(self, name):
            def request(*args, **kwargs):
                calls.append((name, kwargs))
                return MagicMock()
            return request

    class DDGS:
        def text(self, query, **kwargs):
            calls.append(("text", kwargs))
            return [{"title": "t", "href": "u", "body": "b"}]

    class You(Client):
        search = types.SimpleNamespace(
            unified=lambda **kw: calls.append(("search", kw)), contents=lambda **kw: calls.append(("contents", kw)))
        livenews = types.SimpleNamespace(get=lambda **kw: calls.append(("news", kw)))
        images = types.SimpleNamespace(get=lambda **kw: calls.append(("images", kw)))

    def module(name, **content):
        fake = types.ModuleType(name)
        fake.__spec__ = importlib.machinery.ModuleSpec(name, None)
        for key, value in content.items():
            setattr(fake, key, value)
        monkeypatch.setitem(sys.modules, name, fake)

    module("ddgs", DDGS=DDGS)
    module("ddgs.engines", ENGINES={"text": {"duckduckgo": object}})
    module("tavily", TavilyClient=Client, AsyncTavilyClient=Client)
    module("exa_py", Exa=Client)
    module("youdotcom", You=You)
    for name in ("TAVILY_API_KEY", "EXA_API_KEY", "YDC_API_KEY"):
        monkeypatch.setenv(name, "key")
    monkeypatch.delenv("EXA_BASE_URL", raising=False)
    return calls


CALLS = {
    "duckduckgo": [lambda: duckduckgo_tools.internet_search("q"), lambda: duckduckgo_tools.duckduckgo("q")],
    "tavily": [
        lambda: tavily_tools.tavily_search("q"), lambda: tavily_tools.tavily_extract("https://example.com"),
        lambda: tavily_tools.tavily_crawl("https://example.com"), lambda: tavily_tools.tavily_map("https://example.com"),
        lambda: asyncio.run(tavily_tools.tavily_search_async("q"))],
    "exa": [
        lambda: exa_tools.exa_search("q"), lambda: exa_tools.exa_search_contents("q"),
        lambda: exa_tools.exa_find_similar("https://example.com"), lambda: exa_tools.exa_answer("q"),
        lambda: asyncio.run(exa_tools.exa_search_async("q")),
        lambda: asyncio.run(exa_tools.exa_search_contents_async("q")),
        lambda: asyncio.run(exa_tools.exa_answer_async("q"))],
    "youdotcom": [
        lambda: youdotcom_tools.ydc_search("q"), lambda: youdotcom_tools.ydc_contents(["https://example.com"]),
        lambda: youdotcom_tools.ydc_news("q"), lambda: youdotcom_tools.ydc_images("q")],
}
HOSTS = {"duckduckgo": "html.duckduckgo.com", "tavily": "api.tavily.com",
         "exa": "api.exa.ai", "youdotcom": "ydc-index.io"}
EACH = [pytest.param(name, call, id=f"{name}-{i}") for name, calls in CALLS.items() for i, call in enumerate(calls)]


@pytest.mark.parametrize("provider, call", EACH)
def test_no_request_leaves_when_the_policy_refuses_the_host(sent, provider, call):
    with _only("intranet.example"):
        result = call()
    assert sent == []
    assert HOSTS[provider] in str(result)


@pytest.mark.parametrize("provider, call", EACH)
def test_a_request_leaves_when_the_policy_allows_the_host(sent, provider, call):
    with _only(HOSTS[provider]):
        call()
    assert len(sent) == 1


@pytest.mark.parametrize("provider, call", EACH)
def test_nothing_changes_without_a_policy(sent, provider, call):
    call()
    assert len(sent) == 1


def test_duckduckgo_keeps_to_the_checked_engine_only_under_a_policy(sent):
    duckduckgo_tools.internet_search("q")
    with _only("html.duckduckgo.com"):
        duckduckgo_tools.internet_search("q")
    assert [call[1] for call in sent] == [{"max_results": 5}, {"max_results": 5, "backend": "duckduckgo"}]


def test_a_client_made_before_the_policy_asks_it_too(sent):
    tools = tavily_tools.TavilyTools()
    tools.search("q")
    with _only("intranet.example"):
        tools.search("q")
    assert len(sent) == 1


def test_web_crawl_leaves_out_a_refused_tavily(sent):
    assert "tavily" in web_crawl_tools.get_available_crawl_providers()
    with _only("example.com"):
        assert "tavily" not in web_crawl_tools.get_available_crawl_providers()
