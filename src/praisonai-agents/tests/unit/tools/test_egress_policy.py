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
    monkeypatch.setitem(sys.modules, "requests", types.SimpleNamespace(get=get))
    with egress_policy_scope(_engine(allow_hosts=["docs.mycorp.com"])):
        with pytest.raises(EgressBlockedError):
            web_search._search_brave("q")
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
