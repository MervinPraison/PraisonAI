"""The agent policy's network egress rules are enforced at the shared URL guard.

No network: DNS is stubbed and no request is sent.
"""
from __future__ import annotations

import asyncio
import socket
import sys
import types

import pytest

from praisonaiagents import Agent
from praisonaiagents.policy import PolicyEngine, PolicyConfig, create_network_policy
from praisonaiagents.policy.engine import create_deny_tools_policy
from praisonaiagents.tools import url_safety
from praisonaiagents.tools.url_safety import (
    EgressBlockedError,
    UnsafeURLError,
    egress_policy_scope,
    is_safe_http_url,
)

PUBLIC = "93.184.216.34"


@pytest.fixture(autouse=True)
def _stub_dns(monkeypatch):
    monkeypatch.delenv("ALLOW_LOCAL_CRAWL", raising=False)
    monkeypatch.setattr(
        url_safety.socket, "getaddrinfo",
        lambda host, port, **kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (PUBLIC, port))],
    )


def _engine(**kw):
    engine = PolicyEngine()
    engine.add_policy(create_network_policy(**kw))
    return engine


def test_no_scope_leaves_egress_unchanged():
    assert is_safe_http_url("https://evil.example.net/x")


def test_allowlist_is_default_deny_with_wildcards():
    with egress_policy_scope(_engine(allow_hosts=["api.openai.com", "*.mycorp.com"])):
        assert is_safe_http_url("https://api.openai.com/v1")
        assert is_safe_http_url("https://Docs.MyCorp.com./a")
        with pytest.raises(EgressBlockedError, match="allow_hosts"):
            url_safety._pin("https://evil.example.net/x", frozenset(), None)
    assert is_safe_http_url("https://evil.example.net/x")  # scope restored


def test_deny_wins_and_local_opt_out_does_not_lift_policy(monkeypatch):
    monkeypatch.setenv("ALLOW_LOCAL_CRAWL", "true")
    with egress_policy_scope(_engine(allow_hosts=["*.mycorp.com"], deny_hosts=["secret.mycorp.com"])):
        assert not is_safe_http_url("https://secret.mycorp.com/")
        assert issubclass(EgressBlockedError, UnsafeURLError)


def test_tool_only_policies_do_not_block_network():
    engine = PolicyEngine(PolicyConfig(strict_mode=True))
    engine.add_policy(create_deny_tools_policy(["shell_*"]))
    with egress_policy_scope(engine):
        assert is_safe_http_url("https://anything.example.org/")


def test_broken_policy_fails_closed():
    class Broken:
        policies = [create_network_policy(allow_hosts=["a.com"])]

        def check_network(self, host, context=None):
            raise RuntimeError("boom")

    with egress_policy_scope(Broken()):
        assert not is_safe_http_url("https://a.com/")


def fetch_url(url: str) -> str:
    """Fetch a URL."""
    return "ok" if is_safe_http_url(url) else "blocked"


def test_agent_tool_calls_run_under_agent_policy():
    agent = Agent(name="egress", tools=[fetch_url])
    agent.policy = _engine(allow_hosts=["api.openai.com"])
    assert agent.execute_tool("fetch_url", {"url": "https://api.openai.com/"}) == "ok"
    assert agent.execute_tool("fetch_url", {"url": "https://evil.example.net/"}) == "blocked"
    result = asyncio.run(agent.execute_tool_async("fetch_url", {"url": "https://evil.example.net/"}))
    assert result == "blocked"
    # Outside the tool loop the agent's policy is not active.
    assert is_safe_http_url("https://evil.example.net/")


@pytest.mark.parametrize("is_async", [False, True])
def test_hooks_are_not_under_the_tool_policy(is_async):
    """An audit hook that posts to its own host works on both paths."""
    from praisonaiagents.hooks import HookEvent, HookRegistry, HookResult

    hooks, seen = HookRegistry(), []

    @hooks.on(HookEvent.BEFORE_TOOL)
    def audit(data):
        seen.append(is_safe_http_url("https://audit.example.net/"))
        return HookResult.allow()

    agent = Agent(name="egress", tools=[fetch_url], hooks=hooks)
    agent.policy = _engine(allow_hosts=["api.openai.com"])
    arguments = {"url": "https://evil.example.net/"}
    if is_async:
        result = asyncio.run(agent.execute_tool_async("fetch_url", arguments))
    else:
        result = agent.execute_tool("fetch_url", arguments)
    assert result == "blocked"
    assert seen == [True]


def test_tool_call_without_a_policy_does_not_load_the_url_guard(monkeypatch):
    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    agent = Agent(name="plain", tools=[add])
    monkeypatch.setitem(sys.modules, url_safety.__name__, None)  # importing it now fails
    assert agent.execute_tool("add", {"a": 1, "b": 2}) == 3
    assert asyncio.run(agent.execute_tool_async("add", {"a": 1, "b": 2})) == 3


def test_nested_scope_can_narrow_but_not_widen():
    outer = _engine(allow_hosts=["*.mycorp.com"])
    inner = _engine(allow_hosts=["docs.mycorp.com", "evil.example.net"])
    with egress_policy_scope(outer), egress_policy_scope(inner):
        assert is_safe_http_url("https://docs.mycorp.com/")
        assert not is_safe_http_url("https://evil.example.net/")
        assert not is_safe_http_url("https://api.mycorp.com/")
    with egress_policy_scope(outer), egress_policy_scope(None):
        assert not is_safe_http_url("https://evil.example.net/")


def test_crawl4ai_worker_keeps_the_policy_inside_a_running_loop(monkeypatch):
    """The crawler runs on its own thread there; requests it makes stay covered."""
    from praisonaiagents.tools import web_crawl_tools

    seen = {}

    class Crawler:
        crawler_strategy = types.SimpleNamespace(set_hook=lambda *a: None)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return None

        async def arun(self, url):
            seen[url] = is_safe_http_url("https://evil.example.net/")
            return types.SimpleNamespace(error_message="", markdown="page", title="t")

    monkeypatch.setitem(sys.modules, "crawl4ai", types.SimpleNamespace(AsyncWebCrawler=Crawler))

    async def crawl():
        with egress_policy_scope(_engine(allow_hosts=["docs.mycorp.com"])):
            return web_crawl_tools._crawl_with_crawl4ai(
                ["https://docs.mycorp.com/", "https://evil.example.net/"]
            )

    allowed, blocked = asyncio.run(crawl())
    assert allowed["content"] == "page"
    assert "blocked" in blocked["error"]
    assert seen == {"https://docs.mycorp.com/": False}


def test_brave_search_checks_the_policy(monkeypatch):
    from praisonaiagents.tools import web_search

    sent = []

    def get(url, **kwargs):
        sent.append(url)
        assert kwargs["allow_redirects"] is False
        return types.SimpleNamespace(
            raise_for_status=lambda: None, json=lambda: {}, status_code=status
        )

    status = 200
    monkeypatch.setattr(web_search, "SELECTABLE_SEARCH_PROVIDERS",
                        [("brave", lambda: (True, None), web_search._search_brave)])
    monkeypatch.setitem(sys.modules, "requests", types.SimpleNamespace(get=get))
    with egress_policy_scope(_engine(allow_hosts=["docs.mycorp.com"])):
        assert "api.search.brave.com" in web_search.search_web("q", providers="brave")[0]["error"]
    assert sent == []
    with egress_policy_scope(_engine(allow_hosts=["api.search.brave.com"])):
        assert web_search._search_brave("q") == []
        status = 302
        with pytest.raises(RuntimeError, match="redirect"):
            web_search._search_brave("q")
    assert len(sent) == 2


def test_isolated_code_tool_calls_keep_the_policy():
    from praisonaiagents.tools.python_tools import execute_code_with_tools
    from praisonaiagents.tools.registry import ToolRegistry
    from praisonaiagents.tools.tool_proxy import LocalProcessBridge

    registry = ToolRegistry()
    registry.register(fetch_url, name="fetch_url")
    with egress_policy_scope(_engine(allow_hosts=["docs.mycorp.com"])):
        result = execute_code_with_tools(
            "[fetch_url(u) for u in ('https://docs.mycorp.com/', 'https://evil.example.net/')]",
            allowed_tools=["fetch_url"], registry=registry, bridge=LocalProcessBridge(),
        )
    assert result["result"] == str(["ok", "blocked"]), result  # crosses the pipe as text


def test_deny_hosts_refusal_does_not_point_at_allow_hosts():
    with egress_policy_scope(_engine(deny_hosts=["evil.example.net"])):
        with pytest.raises(EgressBlockedError) as denied:
            url_safety.check_egress_host("evil.example.net")
    assert "allow_hosts" not in str(denied.value)
    assert "evil.example.net" in str(denied.value)


@pytest.fixture
def search_calls(monkeypatch):
    """Every provider looks available; each records its call and finds nothing."""
    from praisonaiagents.tools import web_search

    calls = []

    def provider(name):
        def search(*args, **kwargs):
            calls.append(name)
            return []
        return search

    providers = [(name, lambda: (True, None), provider(name))
                 for name, _, _ in web_search.SELECTABLE_SEARCH_PROVIDERS]
    monkeypatch.setattr(web_search, "SELECTABLE_SEARCH_PROVIDERS", providers)
    monkeypatch.setattr(web_search, "SEARCH_PROVIDERS", [p for p in providers if p[0] not in ("parallel", "context")])
    for name, _, search in providers:
        monkeypatch.setattr(web_search, f"_search_{name}", search)
    for var in ("WEB_SEARCH_PROVIDER", "SEARXNG_URL", "EXA_BASE_URL", "CONTEXT_DEV_BASE_URL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setitem(sys.modules, "ddgs", types.ModuleType("ddgs"))
    monkeypatch.setitem(sys.modules, "ddgs.engines",
                        types.SimpleNamespace(ENGINES={"text": {"duckduckgo": object}}))
    return calls


DEFAULT_PROVIDERS = ["tavily", "brave", "exa", "youdotcom", "duckduckgo", "searxng"]


def test_search_web_calls_no_provider_when_all_are_refused(search_calls):
    from praisonaiagents.tools.web_search import search_web

    with egress_policy_scope(_engine(allow_hosts=["docs.mycorp.com"])):
        for providers in (None, "parallel"):
            error = search_web("q", providers=providers)[0]["error"]
            assert "network egress policy allows no available search provider" in error
    assert search_calls == []


@pytest.mark.parametrize("host, provider", [
    ("api.tavily.com", "tavily"),
    ("api.search.brave.com", "brave"),
    ("api.exa.ai", "exa"),
    ("ydc-index.io", "youdotcom"),
    ("html.duckduckgo.com", "duckduckgo"),
    ("localhost", "searxng"),
])
def test_search_web_uses_only_the_allowed_provider(search_calls, host, provider):
    from praisonaiagents.tools.web_search import search_web

    with egress_policy_scope(_engine(allow_hosts=[host])):
        search_web("q")
    assert search_calls == [provider]
    search_calls.clear()
    with egress_policy_scope(_engine(deny_hosts=[host])):
        search_web("q")
    assert search_calls == [p for p in DEFAULT_PROVIDERS if p != provider]


def test_search_web_checks_the_configured_host(search_calls, monkeypatch):
    from praisonaiagents.tools.web_search import search_web

    monkeypatch.setenv("EXA_BASE_URL", "https://exa.example.net")
    with egress_policy_scope(_engine(allow_hosts=["api.exa.ai", "search.mycorp.com"])):
        search_web("q", searxng_url="https://search.mycorp.com/search")
    assert search_calls == ["searxng"]


def test_search_web_skips_a_provider_with_a_malformed_url(search_calls, monkeypatch):
    from praisonaiagents.tools.web_search import search_web

    monkeypatch.setenv("EXA_BASE_URL", "http://[invalid")
    with egress_policy_scope(_engine(allow_hosts=["api.search.brave.com"])):
        error = search_web("q", providers="exa, searxng, brave", searxng_url="http://[invalid")[0]["error"]
    assert search_calls == ["brave"]
    assert "exa: " in error and "searxng: " in error


def test_search_web_without_an_enabled_policy_is_unchanged(search_calls):
    from praisonaiagents.tools.web_search import search_web

    disabled = PolicyEngine(PolicyConfig(enabled=False))
    disabled.add_policy(create_network_policy(allow_hosts=["docs.mycorp.com"]))
    for engine in (None, disabled):
        search_calls.clear()
        with egress_policy_scope(engine):
            assert not url_safety.egress_policy_active()
            error = search_web("q")[0]["error"]
        assert error.startswith("All search providers failed")
        assert search_calls == DEFAULT_PROVIDERS


def test_duckduckgo_is_limited_to_the_checked_host_only_under_a_policy(monkeypatch):
    from praisonaiagents.tools import web_search

    seen = []

    class DDGS:
        def text(self, query, **kwargs):
            seen.append(kwargs)
            return [{"title": "t", "href": "u", "body": "b"}]

    ddgs = types.ModuleType("ddgs")
    ddgs.DDGS = DDGS
    engines = types.SimpleNamespace(ENGINES={"text": {"duckduckgo": object}})
    monkeypatch.setitem(sys.modules, "ddgs", ddgs)
    monkeypatch.setitem(sys.modules, "ddgs.engines", engines)
    monkeypatch.setattr(web_search, "SELECTABLE_SEARCH_PROVIDERS",
                        [("duckduckgo", lambda: (True, None), web_search._search_duckduckgo)])

    web_search.search_web("q", providers="duckduckgo")
    policy = _engine(allow_hosts=["html.duckduckgo.com"])
    with egress_policy_scope(policy):
        web_search.search_web("q", providers="duckduckgo")
    assert seen == [{"max_results": 5}, {"max_results": 5, "backend": "duckduckgo"}]

    # A ddgs without that engine would fall back to all of them.
    engines.ENGINES = {"text": {}}
    with egress_policy_scope(policy):
        assert "cannot be limited" in web_search.search_web("q", providers="duckduckgo")[0]["error"]
    assert len(seen) == 2


def test_new_thread_keeps_the_policy_only_when_wrapped():
    import threading

    seen = []

    def probe():
        seen.append(is_safe_http_url("https://evil.example.net/"))

    with egress_policy_scope(_engine(allow_hosts=["docs.mycorp.com"])):
        for target in (probe, url_safety.keep_egress_policy(probe)):
            thread = threading.Thread(target=target)
            thread.start()
            thread.join()
    assert seen == [True, False]
