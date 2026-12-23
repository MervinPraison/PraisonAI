"""The agent policy's network egress rules are enforced at the shared URL guard.

No network: DNS is stubbed and no request is sent.
"""
from __future__ import annotations

import asyncio
import socket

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
