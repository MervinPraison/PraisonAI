"""An answer that says the account has no credit is final: the built-in OpenAI client sends the request once."""

import asyncio
import json
import os

import pytest

from praisonaiagents import Agent
from praisonaiagents.agent.retry_utils import RetryBackoffConfig
from praisonaiagents.hooks import HookEvent, HookRegistry
from praisonaiagents.llm import _fast_client
from praisonaiagents.llm.error_classifier import _is_billing_response

from .test_native_retry_off_and_404_hint import HITS, _isolated, _server  # noqa: F401  (fixture)

pytestmark = pytest.mark.filterwarnings("ignore:Agent .*the LLM call failed:FutureWarning")

ASK = {
    "chat": lambda agent: agent.chat("hi"),
    "achat": lambda agent: asyncio.run(agent.achat("hi")),
    "start-stream": lambda agent: list(agent.start("hi", stream=True)) or None,
    "iter_stream": lambda agent: list(agent.iter_stream("hi")) or None,
}


@pytest.fixture
def refuse(monkeypatch):
    """``refuse(code)`` starts a server that answers every request with a 429 of that code."""
    servers = []
    monkeypatch.delenv("PRAISONAI_NATIVE", raising=False)
    monkeypatch.setattr("openai._base_client.INITIAL_RETRY_DELAY", 0.001)  # as many retries, less waiting

    def start(code):
        body = json.dumps({"error": {"code": code, "type": code, "message": "You exceeded your current quota."}})
        server, root = _server(429, body.encode())
        servers.append(server)
        monkeypatch.setenv("OPENAI_BASE_URL", root + "/v1")

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def _agent(**options):
    """The agent, the events of its ON_ERROR hook and the calls of its ``on_error``."""
    events, calls, hooks = [], [], HookRegistry()
    hooks.register_function(HookEvent.ON_ERROR, lambda data: events.append(data.error_type))
    agent = Agent(instructions="x", model="gpt-4o-mini", output="silent", hooks=hooks, **options)
    agent.on_error = calls.append
    return agent, events, calls


@pytest.mark.parametrize("ask", ASK.values(), ids=ASK)
def test_no_credit_is_sent_once(refuse, ask):
    refuse("insufficient_quota")
    agent, events, calls = _agent()
    assert ask(agent) is None
    assert len(HITS) == 1
    assert agent._last_error is not None
    assert (len(events), len(calls)) == (1, 1)


def test_rate_limit_is_still_repeated(refuse):
    refuse("rate_limit_exceeded")
    agent, events, _ = _agent(retry=RetryBackoffConfig(max_retries=1, base_delay=0.01, max_delay=0.02))
    assert agent.chat("hi") is None
    assert len(HITS) == 4  # sent 3 times by the SDK, then the retry of the agent
    assert len(events) == 1


def test_failed_stream_of_a_rate_limit_is_still_asked_again_without_streaming(refuse):
    refuse("rate_limit_exceeded")
    agent, _, _ = _agent(retry=RetryBackoffConfig(max_retries=1, base_delay=0.01, max_delay=0.02))
    assert list(agent.iter_stream("hi")) == []
    assert len(HITS) == 7  # the stream, sent 3 times by the SDK, then the 4 requests of chat()


@pytest.mark.parametrize("private", [True, False], ids=["sdk-helpers", "public-rules"])
def test_no_credit_is_sent_once_on_the_fast_path(refuse, monkeypatch, private):
    from praisonaiagents.llm._fast_transport import FastTransport

    refuse("insufficient_quota")
    for name in list(os.environ):  # these would send the call through the SDK
        if name.upper() in _fast_client._SDK_ONLY_ENV or (
                name.upper().startswith("OPENAI_") and name.upper() not in _fast_client._OPENAI_ENV):
            monkeypatch.delenv(name)
    monkeypatch.setenv("PRAISONAI_NATIVE", "1")
    monkeypatch.setattr(_fast_client, "_transport", FastTransport())
    tools = _fast_client._SdkErrors()
    if not private:
        tools._private = None
    monkeypatch.setattr(_fast_client, "_SDK_TOOLS", tools)
    asked, should_retry = [], tools.should_retry
    monkeypatch.setattr(tools, "should_retry", lambda response: asked.append(should_retry(response)) or asked[-1])

    agent, _, _ = _agent()
    assert agent.chat("hi") is None
    assert len(HITS) == 1
    assert asked == [False]  # the fast path sent it, not the SDK


def test_hooks_of_the_sdk_client_are_kept(monkeypatch):
    import openai
    from praisonaiagents.llm import openai_client

    def own(response):
        pass

    def make(**settings):
        client = openai.OpenAI(**settings)
        client._client.event_hooks = {"response": [own]}
        return client

    monkeypatch.delenv("PRAISONAI_NATIVE", raising=False)
    monkeypatch.setattr(openai_client, "_get_openai_classes", lambda: (make, openai.AsyncOpenAI))
    client = openai_client.OpenAIClient(base_url="http://127.0.0.1:9/v1").sync_client
    try:
        assert client._client.event_hooks["response"] == [own, openai_client._no_retry_without_credit]
    finally:
        client.close()


@pytest.fixture(scope="module")
def http():
    """The HTTP library of the installed SDK: httpx or httpx2."""
    return _fast_client._SdkErrors().hx


@pytest.mark.parametrize("status, body, expected", [
    (429, b'{"error": {"code": "insufficient_quota"}}', True),
    (429, b'{"code": "credit_balance_exhausted", "message": "no wrapper"}', True),
    (429, b'{"error": {"code": null, "type": "insufficient_quota"}}', True),
    (403, b'{"error": {"code": "billing_not_active"}}', True),
    (429, b'{"error": {"code": "rate_limit_exceeded", "type": "requests"}}', False),
    (200, b'{"error": {"code": "insufficient_quota"}}', False),
    (429, b"", False),
    (429, b"<html>insufficient_quota</html>", False),
    (429, b'["insufficient_quota"]', False),
    (429, b'{"error": "insufficient_quota"}', False),
    (429, b'{"error": {"code": 429, "type": ["insufficient_quota"]}}', False),
    (429, b"\xff\xfe\xfa", False),
])
def test_is_billing_response(http, status, body, expected):
    assert _is_billing_response(http.Response(status, content=body)) is expected
