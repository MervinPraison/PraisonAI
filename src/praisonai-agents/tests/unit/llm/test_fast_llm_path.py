"""PRAISONAI_NATIVE=1 fast path: same requests, results, errors and retries as the openai SDK.

Every scenario runs twice against a local stub server: once through the SDK
(flag off) and once through FastOpenAIClient, with both the minimal test
transport and the built-in one.
"""

import asyncio
import functools
import importlib
import importlib.machinery
import json
import os
import time
import socket
import subprocess
import sys
import textwrap
import types
from unittest.mock import MagicMock

import pytest

from praisonaiagents.llm import _fast_client, openai_client
from praisonaiagents.llm.openai_client import OpenAIClient

from praisonaiagents.llm._fast_transport import FastTransport

from ._fake_llm_transport import FakeLLMTransport, ScriptedServer, completion, recording

TOOL_CALL = {"id": "call_1", "type": "function",
             "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}


@pytest.fixture(params=["fake", "builtin"])
def transport(request, monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    for name in list(os.environ):
        if name.upper().startswith("OPENAI_") or name.upper() in _fast_client._SDK_ONLY_ENV:
            monkeypatch.delenv(name)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-local-fake")
    monkeypatch.setattr(openai_client, "_global_client", None)
    monkeypatch.setattr(openai_client, "_global_client_params", None)
    chosen = FakeLLMTransport() if request.param == "fake" else recording(FastTransport)()
    monkeypatch.setattr(_fast_client, "_transport", chosen)
    return chosen


def _set_mode(monkeypatch, fast):
    if fast:
        monkeypatch.delenv("PRAISONAI_NATIVE", raising=False)  # the default
    else:
        monkeypatch.setenv("PRAISONAI_NATIVE", "0")


def _both(monkeypatch, transport, script, run):
    """Run ``run(base_url)`` in SDK mode then fast mode; return both (result, server)."""
    out = []
    for fast in (False, True):
        _set_mode(monkeypatch, fast)
        monkeypatch.setattr(openai_client, "_global_client", None)
        server = ScriptedServer(script)
        transport.calls.clear()
        try:
            try:
                result = run(server.url)
            except Exception as e:  # noqa: BLE001 - the error itself is compared
                result = e
        finally:
            server.close()
        assert bool(transport.calls) is fast, "the fast path must engage only with the flag on"
        out.append((result, server))
    return out


@pytest.fixture
def quick_retries(monkeypatch):
    """The SDK still retries as often, without its half-second back-off."""
    monkeypatch.setattr("openai._base_client.INITIAL_RETRY_DELAY", 0.001)


def _bodies(server):
    return [body for _, _, body in server.requests]


# -- seam ------------------------------------------------------------------

def test_flag_off_or_no_transport_builds_the_real_sdk_client(monkeypatch, transport):
    import openai
    _set_mode(monkeypatch, False)
    assert isinstance(OpenAIClient(base_url="http://127.0.0.1:9/v1").sync_client, openai.OpenAI)
    _set_mode(monkeypatch, True)
    monkeypatch.setattr(_fast_client, "_transport", None)
    assert isinstance(OpenAIClient(base_url="http://127.0.0.1:9/v1").sync_client, openai.OpenAI)
    monkeypatch.setattr(_fast_client, "_transport", transport)
    assert isinstance(OpenAIClient(base_url="http://127.0.0.1:9/v1").sync_client, _fast_client.FastOpenAIClient)


@pytest.mark.parametrize("value, fast", [(None, True), ("", True), ("1", True), ("on", True),
                                         ("0", False), ("false", False), ("off", False), ("maybe", False)])
def test_the_fast_path_is_the_default_and_can_be_turned_off(monkeypatch, transport, value, fast):
    import openai
    if value is None:
        monkeypatch.delenv("PRAISONAI_NATIVE", raising=False)
    else:
        monkeypatch.setenv("PRAISONAI_NATIVE", value)
    client = OpenAIClient(base_url="http://127.0.0.1:9/v1")
    assert isinstance(client.sync_client, _fast_client.FastOpenAIClient if fast else openai.OpenAI)
    assert isinstance(client.async_client, _fast_client.AsyncFastOpenAIClient if fast else openai.AsyncOpenAI)


def test_replaced_sdk_classes_keep_the_sdk_route(monkeypatch, transport):
    _set_mode(monkeypatch, True)
    monkeypatch.setattr(openai_client, "_get_openai_classes", lambda: (lambda **kw: "stub", None))
    assert OpenAIClient(base_url="http://127.0.0.1:9/v1").sync_client == "stub"


def test_cached_global_client_follows_the_flag(monkeypatch, transport):
    _set_mode(monkeypatch, False)
    first = openai_client.get_openai_client(base_url="http://127.0.0.1:9/v1")
    _set_mode(monkeypatch, True)
    assert openai_client.get_openai_client(base_url="http://127.0.0.1:9/v1") is not first


# -- parity: requests and results -----------------------------------------------

def _plain_create(url, **extra):
    client = OpenAIClient(base_url=url)
    return client.sync_client.chat.completions.create(
        model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}], response_format=None, **extra)


def test_plain_chat_matches_the_sdk(monkeypatch, transport):
    (sdk, s1), (fast, s2) = _both(monkeypatch, transport, [(200, {}, completion())], _plain_create)
    assert type(fast).__name__ == "FastView"
    assert _bodies(s1) == _bodies(s2)  # key order differs between SDK versions; JSON is equal
    assert _bodies(s2)[0]["response_format"] is None  # nulls are sent, as the SDK does
    assert s2.requests[0][0] == s1.requests[0][0] == "/v1/chat/completions"
    assert s2.requests[0][1]["authorization"] == s1.requests[0][1]["authorization"] == "Bearer sk-local-fake"
    if isinstance(transport, FastTransport):  # the header set the built-in transport sends, pinned
        assert set(s2.requests[0][1]) == {"host", "user-agent", "accept-encoding", "authorization",
                                          "content-type", "accept", "content-length"}
        assert s2.requests[0][1]["user-agent"] == "praisonaiagents"
        assert s2.requests[0][1]["accept-encoding"] == "gzip, deflate"
    assert str(fast) == str(sdk) and repr(fast) == repr(sdk)
    assert fast.model_dump() == sdk.model_dump()
    assert fast.choices[0].message.content == sdk.choices[0].message.content == "hello"
    assert fast.choices[0].message.tool_calls is None and sdk.choices[0].message.tool_calls is None
    assert fast.usage.prompt_tokens_details.cached_tokens == 3
    assert fast.usage.completion_tokens_details is None
    with pytest.raises(AttributeError):
        fast.choices[0].message.reasoning_content


def test_local_runtime_base_url_matches_the_sdk(monkeypatch, transport):
    """An Ollama/LM Studio-shaped setup: ``localhost`` host, dummy key, local model tag."""
    monkeypatch.setenv("OPENAI_API_KEY", "ollama")

    def run(url):
        client = OpenAIClient(base_url=url.replace("127.0.0.1", "localhost"))
        return client.sync_client.chat.completions.create(
            model="llama3.2:3b", messages=[{"role": "user", "content": "hi"}])

    (sdk, s1), (fast, s2) = _both(monkeypatch, transport, [(200, {}, completion())], run)
    assert _bodies(s1) == _bodies(s2) and _bodies(s2)[0]["model"] == "llama3.2:3b"
    assert s2.requests[0][1]["host"].startswith("localhost:")
    assert s2.requests[0][1]["authorization"] == s1.requests[0][1]["authorization"] == "Bearer ollama"
    assert fast.model_dump() == sdk.model_dump()


def test_views_take_assignment_and_rebuild_the_sdk_object(monkeypatch, transport):
    (_, _), (fast, _) = _both(monkeypatch, transport, [(200, {}, completion())], _plain_create)
    message = fast.choices[0].message
    str(fast)
    message.content = "changed"
    assert message.content == "changed" and "changed" in str(fast)
    assert message.model_dump()["content"] == "changed"


def test_async_chat_matches_the_sdk(monkeypatch, transport):
    import asyncio

    def run(url):
        client = OpenAIClient(base_url=url)

        async def go():
            return await client.async_client.chat.completions.create(
                model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}])
        return asyncio.run(go())

    (sdk, s1), (fast, s2) = _both(monkeypatch, transport, [(200, {}, completion())], run)
    assert str(fast) == str(sdk) and _bodies(s1) == _bodies(s2)


def _agent_run(monkeypatch, tools=None):
    from praisonaiagents import Agent

    def run(url):
        monkeypatch.setenv("OPENAI_BASE_URL", url)
        agent = Agent(instructions="Be brief.", llm="gpt-4o-mini", tools=tools or [], output="silent")
        return agent.start("weather in Paris?"), agent
    return run


def test_agent_plain_chat_matches_the_sdk(monkeypatch, transport):
    (sdk, s1), (fast, s2) = _both(monkeypatch, transport, [(200, {}, completion("Sunny."))], _agent_run(monkeypatch))
    assert sdk[0] == fast[0] == "Sunny."
    assert _bodies(s1) == _bodies(s2)


def test_agent_tool_round_trip_matches_the_sdk(monkeypatch, transport):
    seen = []

    def get_weather(city: str) -> str:
        """Weather for a city."""
        seen.append(city)
        return f"sunny in {city}"

    script = [(200, {}, completion(None, [TOOL_CALL])), (200, {}, completion("It is sunny."))]
    (sdk, s1), (fast, s2) = _both(monkeypatch, transport, script, _agent_run(monkeypatch, [get_weather]))
    assert sdk[0] == fast[0] == "It is sunny." and seen == ["Paris", "Paris"]
    assert len(s1.requests) == len(s2.requests) == 2
    assert _bodies(s1) == _bodies(s2)  # the second request re-sends the tool call
    assert _bodies(s2)[1]["messages"][-2]["tool_calls"][0]["function"]["name"] == "get_weather"
    sdk_usage, fast_usage = sdk[1]._openai_client.last_token_metrics, fast[1]._openai_client.last_token_metrics
    assert repr(sdk_usage) == repr(fast_usage)


def test_after_llm_hook_sees_the_sdk_repr(monkeypatch, transport):
    from praisonaiagents.hooks import HookEvent, HookRegistry

    def run(url):
        seen = []
        registry = HookRegistry()
        registry.register_function(HookEvent.AFTER_LLM, lambda event: seen.append(event.response))
        from praisonaiagents import Agent
        from praisonaiagents.config.feature_configs import HooksConfig
        monkeypatch.setenv("OPENAI_BASE_URL", url)  # base_url= would pick litellm when installed
        agent = Agent(instructions="x", llm="gpt-4o-mini", output="silent", hooks=HooksConfig(registry=registry))
        agent.chat("hi")
        return seen

    (sdk, _), (fast, _) = _both(monkeypatch, transport, [(200, {}, completion("ok"))], run)
    assert sdk == fast and sdk


# -- parity: errors and retries ---------------------------------------------

def _error_create(max_retries):
    def run(url):
        client = OpenAIClient(base_url=url, max_retries=max_retries)
        return client.sync_client.chat.completions.create(model="m", messages=[{"role": "user", "content": "x"}])
    return run


def _same_error(sdk, fast):
    assert type(sdk) is type(fast) and isinstance(fast, Exception)
    assert str(sdk) == str(fast)
    for attr in ("status_code", "body", "code", "type", "param"):
        assert getattr(sdk, attr, None) == getattr(fast, attr, None)


@pytest.mark.parametrize("status,headers", [
    (400, {}), (401, {}), (404, {}), (429, {"retry-after-ms": "5"}), (500, {"retry-after-ms": "5"}),
    (503, {"x-should-retry": "false"}), (429, {"retry-after": "100000"}),
])
def test_status_errors_and_retries_match_the_sdk(monkeypatch, transport, status, headers):
    body = {"error": {"message": f"stub {status}", "type": "server_error", "code": "c", "param": None}}
    (sdk, s1), (fast, s2) = _both(monkeypatch, transport, [(status, headers, body)], _error_create(2))
    _same_error(sdk, fast)
    assert len(s1.requests) == len(s2.requests)
    if "retry-after" not in headers:  # openai 1.x backs off past 60 s; 3.x gives up past 120 s
        assert len(s2.requests) == (3 if "retry-after-ms" in headers else 1)


@pytest.mark.parametrize("status,headers", [
    (400, {}), (401, {}), (403, {}), (404, {}), (409, {"x-should-retry": "false"}), (422, {}),
    (429, {"retry-after-ms": "5"}), (500, {"retry-after-ms": "5"}), (503, {"x-should-retry": "false"}),
])
def test_public_fallback_when_sdk_internals_move(monkeypatch, transport, status, headers):
    """A later openai without the private helpers still gets the SDK's errors and retries."""
    import openai
    tools = _fast_client._SdkErrors()
    tools._private = None
    monkeypatch.setattr(_fast_client, "_SDK_TOOLS", tools)
    body = {"error": {"message": f"stub {status}", "type": "server_error", "code": "c", "param": None}}
    (sdk, s1), (fast, s2) = _both(monkeypatch, transport, [(status, headers, body)], _error_create(2))
    assert type(sdk) is type(fast) and fast.status_code == sdk.status_code and fast.body == sdk.body
    if int(openai.__version__.split(".")[0]) >= 3:  # 1.x put the whole body in the message
        assert str(fast) == str(sdk)
    assert len(s1.requests) == len(s2.requests)


def test_retry_then_success_matches_the_sdk(monkeypatch, transport):
    script = [(500, {"retry-after-ms": "5"}, {"error": {"message": "x"}}), (200, {}, completion())]
    (sdk, s1), (fast, s2) = _both(monkeypatch, transport, script, _error_create(2))
    assert str(sdk) == str(fast) and len(s1.requests) == len(s2.requests) == 2


def test_backoff_wait_comes_from_the_sdk(monkeypatch, transport):
    waits = []
    monkeypatch.setattr(_fast_client, "_sleep", waits.append)
    script = [(500, {}, {"error": {"message": "x"}})]
    _set_mode(monkeypatch, True)
    server = ScriptedServer(script)
    try:
        with pytest.raises(Exception):
            _error_create(2)(server.url)
    finally:
        server.close()
    assert len(waits) == 2 and 0.375 <= waits[0] <= 0.5 and 0.75 <= waits[1] <= 1.0


def test_retry_false_is_one_attempt_in_both_modes(monkeypatch, transport):
    from praisonaiagents import Agent

    def run(url):
        monkeypatch.setenv("OPENAI_BASE_URL", url)
        agent = Agent(instructions="x", llm="gpt-4o-mini", retry=False, output="silent")
        with pytest.warns(FutureWarning):
            return agent.start("hi"), type(agent._last_error)

    (sdk, s1), (fast, s2) = _both(monkeypatch, transport, [(500, {}, {"error": {"message": "x"}})], run)
    assert sdk == fast and len(s1.requests) == len(s2.requests) == 1


def test_refused_connection_matches_the_sdk(monkeypatch, transport):
    from praisonaiagents.llm.error_classifier import _is_connection_refused, is_replay_unsafe
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    results = []
    for fast in (False, True):
        _set_mode(monkeypatch, fast)
        with pytest.raises(Exception) as caught:
            _error_create(0)(f"http://127.0.0.1:{port}/v1")
        results.append(caught.value)
    sdk, fast = results
    _same_error(sdk, fast)
    assert _is_connection_refused(sdk) and _is_connection_refused(fast)
    assert is_replay_unsafe(sdk) == is_replay_unsafe(fast)
    assert len(transport.calls) == 1


def test_agent_does_not_retry_a_refused_connection(monkeypatch, transport, request):
    """``Agent.chat()`` used to retry it for about 48 s: the threaded route lost the refusal."""
    from praisonaiagents import Agent
    from praisonaiagents.llm.error_classifier import _is_connection_refused
    # Bound but never listening: it refuses, and no other process can take the port.
    sock = socket.socket()
    request.addfinalizer(sock.close)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    if sys.platform == "darwin":
        sock.close()  # macOS may ignore a connection to such a port instead of refusing it
    monkeypatch.setenv("OPENAI_BASE_URL", f"http://127.0.0.1:{port}/v1")
    monkeypatch.setenv("OPENAI_MAX_RETRIES", "0")
    errors = []
    for fast in (False, True):
        _set_mode(monkeypatch, fast)
        monkeypatch.setattr(openai_client, "_global_client", None)
        agent = Agent(name="r", instructions="x", llm="gpt-4o-mini", output="silent",
                      retry={"max_retries": 2, "base_delay": 0.01, "max_delay": 0.02, "jitter_ratio": 0.0})
        with pytest.warns(FutureWarning):
            assert agent.chat("hi") is None
        errors.append(agent._last_error)
    sdk, fast = errors
    assert len(transport.calls) == 1, "a refused connection was retried"
    assert type(fast) is type(sdk) and type(fast.__cause__) is type(sdk.__cause__)
    assert str(fast.__cause__) == str(sdk.__cause__)
    assert _is_connection_refused(sdk) and _is_connection_refused(fast)


# -- fallback to the SDK ------------------------------------------------------

@pytest.mark.parametrize("extra", [
    {"extra_headers": {"X-A": "1"}}, {"extra_body": {"a": 1}}, {"extra_query": {"a": "1"}},
    {"prompt_cache_key": "k"}, {"metadata": {"d": object()}}, {"temperature": float("nan")},
])
def test_ineligible_calls_go_to_the_sdk(monkeypatch, transport, extra):
    _set_mode(monkeypatch, True)
    server = ScriptedServer([(200, {}, completion())])
    try:
        client = OpenAIClient(base_url=server.url)
        try:
            client.sync_client.chat.completions.create(model="m", messages=[{"role": "user", "content": "x"}],
                                                       **extra)
        except Exception:  # noqa: BLE001 - only the route matters here
            pass
    finally:
        server.close()
    assert transport.calls == []
    assert client.sync_client._sdk_client is not None


@pytest.mark.parametrize("env", [
    {"OPENAI_CUSTOM_HEADERS": "x"}, {"OPENAI_LOG": "info"},
    # proxy and CA settings: the minimal transport ignores them; the built-in one reads the
    # forms httpx and httpx2 agree on, so these are ones it can't vouch for
    {"HTTPS_PROXY": "x", "HTTP_PROXY": "socks5://127.0.0.1:9"},
    {"no_proxy": "10.0.0.0/8", "HTTP_PROXY": "http://127.0.0.1:9"},
    {"ALL_PROXY": "https://127.0.0.1:9"},
    {"SSL_CERT_FILE": "/nonexistent/ca.pem"},
])
def test_sdk_only_environment_goes_to_the_sdk(monkeypatch, transport, quick_retries, env):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    _set_mode(monkeypatch, True)
    server = ScriptedServer([(200, {}, completion())])
    try:
        try:
            _plain_create(server.url)
        except Exception:  # noqa: BLE001 - only the route matters here
            pass
    finally:
        server.close()
    assert transport.calls == []


@pytest.mark.parametrize("scenario", ["forward", "tunnel", "no_proxy", "ca_only"])
def test_proxy_and_ca_environment_match_the_sdk(monkeypatch, transport, tmp_path, scenario):
    if not hasattr(transport, "env_reason"):
        pytest.skip("the minimal test transport leaves proxies and CAs to the SDK")
    from ._fake_llm_transport import LocalProxy, tls_files
    tls = None
    if scenario in ("tunnel", "ca_only"):
        ca, cert, key = tls_files(tmp_path)
        monkeypatch.setenv("SSL_CERT_FILE", ca)
        tls = (cert, key)
    proxy = LocalProxy()
    with_auth = proxy.url.replace("http://", "http://user:p%40ss@")
    if scenario == "forward":
        monkeypatch.setenv("http_proxy", with_auth)
    elif scenario == "tunnel":
        monkeypatch.setenv("HTTPS_PROXY", with_auth)
    elif scenario == "no_proxy":
        monkeypatch.setenv("ALL_PROXY", proxy.url)
        monkeypatch.setenv("NO_PROXY", "example.com, 127.0.0.1")
    out = []
    try:
        for fast in (False, True):
            _set_mode(monkeypatch, fast)
            server = ScriptedServer([(200, {}, completion())], tls=tls)
            transport.calls.clear()
            seen = len(proxy.seen)
            try:
                result = _plain_create(server.url)
            finally:
                server.close()
            assert bool(transport.calls) is fast
            port = server.url.rsplit(":", 1)[1].split("/")[0]
            out.append((str(result), [(m, t.replace(port, "PORT"), a) for m, t, a in proxy.seen[seen:]],
                        _bodies(server)))
    finally:
        proxy.close()
    (sdk, sdk_proxy, sdk_bodies), (fast, fast_proxy, fast_bodies) = out
    assert sdk == fast and sdk_bodies == fast_bodies
    assert sdk_proxy == fast_proxy
    expected = {"forward": "GET-or-POST", "tunnel": "CONNECT", "no_proxy": None, "ca_only": None}[scenario]
    if expected is None:
        assert fast_proxy == []
    else:
        assert fast_proxy and fast_proxy[0][2] == "Basic dXNlcjpwQHNz"  # user:p@ss
        assert fast_proxy[0][0] == ("CONNECT" if expected == "CONNECT" else "POST")


def test_info_http_logging_goes_to_the_sdk(monkeypatch, transport):
    import logging
    http_logger = logging.getLogger("httpx")
    old_level = http_logger.level
    http_logger.setLevel(logging.INFO)
    _set_mode(monkeypatch, True)
    server = ScriptedServer([(200, {}, completion())])
    try:
        _plain_create(server.url)
    finally:
        server.close()
        http_logger.setLevel(old_level)
    assert transport.calls == []


def test_views_in_history_are_sent_as_sdk_objects_on_the_sdk_route(monkeypatch, transport):
    _set_mode(monkeypatch, True)
    server = ScriptedServer([(200, {}, completion(None, [TOOL_CALL])), (200, {}, completion())])
    try:
        client = OpenAIClient(base_url=server.url)
        first = client.sync_client.chat.completions.create(model="m", messages=[{"role": "user", "content": "x"}])
        history = [{"role": "user", "content": "x"},
                   {"role": "assistant", "content": None, "tool_calls": first.choices[0].message.tool_calls},
                   {"role": "tool", "tool_call_id": "call_1", "content": "sunny"}]
        client.sync_client.chat.completions.create(model="m", messages=history, extra_headers={"X-A": "1"})
    finally:
        server.close()
    assert len(transport.calls) == 1
    assert server.requests[1][2]["messages"][1]["tool_calls"] == [TOOL_CALL]


def test_other_attributes_and_close_do_not_build_the_sdk_needlessly(monkeypatch, transport):
    _set_mode(monkeypatch, True)
    client = OpenAIClient(base_url="http://127.0.0.1:9/v1")
    fast_sync = client.sync_client
    client.close()
    assert fast_sync._sdk_client is None
    assert not hasattr(_fast_client.AsyncFastOpenAIClient("k", None, None, None, None), "aclose")
    assert fast_sync.embeddings is fast_sync._sdk_client.embeddings  # delegated, built on first use


def _tool_reply(**message_extra):
    tool_call = dict(TOOL_CALL, function=dict(TOOL_CALL["function"]))
    body = completion(None, [tool_call])
    body["choices"][0]["message"].update(message_extra)
    return body


@pytest.mark.parametrize("extra", [{}, {"reasoning_content": "think", "provider": {"n": [1, {"a": None}]}}])
def test_plain_model_dump_of_parts_matches_the_sdk(monkeypatch, transport, extra):
    """The tool loop dumps messages and tool calls; the fast path builds those dumps itself."""
    script = [(200, {}, _tool_reply(**extra))]
    (sdk, _), (fast, _) = _both(monkeypatch, transport, script, _plain_create)
    pairs = [(fast.choices[0], sdk.choices[0]), (fast.choices[0].message, sdk.choices[0].message),
             (fast.choices[0].message.tool_calls[0], sdk.choices[0].message.tool_calls[0]),
             (fast.choices[0].message.tool_calls[0].function, sdk.choices[0].message.tool_calls[0].function)]
    for f, s in pairs:
        assert f.model_dump() == s.model_dump()
        assert list(f.model_dump()) == list(s.model_dump())  # same key order
        assert f.model_dump(exclude_none=True) == s.model_dump(exclude_none=True)  # arguments: the SDK's own
    from praisonaiagents.llm._fast_views import FastView

    def no_sdk(self):
        raise AssertionError("plain model_dump() fell back to the SDK")
    expected = [s.model_dump() for _, s in pairs]
    with monkeypatch.context() as m:
        m.setattr(FastView, "_sdk_object", no_sdk)  # proves the native route ran
        assert [f.model_dump() for f, _ in pairs] == expected
        with pytest.raises(AssertionError, match="fell back"):
            pairs[1][0].model_dump(exclude_none=True)  # arguments still go to the SDK
    dumped = fast.choices[0].message.model_dump()
    dumped["tool_calls"][0]["function"]["name"] = "edited"  # a copy, as from the SDK
    assert fast.choices[0].message.tool_calls[0].function.name == "get_weather"


def test_plain_model_dump_follows_edits_like_the_sdk(monkeypatch, transport):
    script = [(200, {}, _tool_reply())]
    (sdk, _), (fast, _) = _both(monkeypatch, transport, script, _plain_create)
    for response in (fast, sdk):
        message = response.choices[0].message
        message.content = "now"
        message.tool_calls[0].function.arguments = "{}"
        message.tool_calls.append(message.tool_calls[0])
        message.reasoning_content = "added"  # an extra the reply didn't carry
    assert fast.choices[0].message.model_dump() == sdk.choices[0].message.model_dump()
    assert fast.choices[0].message.model_dump()["reasoning_content"] == "added"
    for response in (fast, sdk):  # a plain dict set on an SDK-only field after parsing: both dump it as given
        response.choices[0].logprobs = {"content": []}
    assert fast.choices[0].model_dump() == sdk.choices[0].model_dump()
    sdk_call = sdk.choices[0].message.tool_calls[0]
    fast.choices[0].message.tool_calls[1] = sdk_call  # an SDK object put into a view: the SDK dumps it
    sdk.choices[0].message.tool_calls[1] = sdk_call
    assert fast.choices[0].message.model_dump() == sdk.choices[0].message.model_dump()


def test_plain_model_dump_matches_the_sdk_when_required_fields_are_missing(monkeypatch, transport):
    """Some OpenAI-compatible servers leave out index, finish_reason, role, a tool call id or arguments.

    (A tool call without ``type`` is never a view, so the SDK dumps it.)"""
    body = _tool_reply()
    choice = body["choices"][0]
    call = choice["message"]["tool_calls"][0]
    del choice["index"], choice["finish_reason"], choice["message"]["role"], call["id"], call["function"]["arguments"]
    (sdk, _), (fast, _) = _both(monkeypatch, transport, [(200, {}, body)], _plain_create)
    assert type(fast).__name__ == "FastView"
    for f, s in [(fast.choices[0], sdk.choices[0]),
                 (fast.choices[0].message, sdk.choices[0].message),
                 (fast.choices[0].message.tool_calls[0], sdk.choices[0].message.tool_calls[0]),
                 (fast.choices[0].message.tool_calls[0].function, sdk.choices[0].message.tool_calls[0].function)]:
        assert f.model_dump() == s.model_dump()
        assert list(f.model_dump()) == list(s.model_dump())


def test_custom_tool_calls_stay_sdk_objects(monkeypatch, transport):
    """openai 2+ has non-function tool calls; their replies are never views, so never dumped natively."""
    custom = {"id": "call_2", "type": "custom", "custom": {"name": "grep", "input": "x"}}
    _set_mode(monkeypatch, True)
    server = ScriptedServer([(200, {}, completion(None, [custom]))])
    try:
        fast = _plain_create(server.url)
    finally:
        server.close()
    assert type(fast).__name__ != "FastView"
    assert fast.model_dump()["choices"][0]["message"]["tool_calls"][0]["type"] == "custom"


# -- the point of the fast path -----------------------------------------------

@pytest.mark.parametrize("tools", [False, True])
@pytest.mark.parametrize("run", ["agent.start('ping')", "asyncio.run(agent.astart('ping'))"])
@pytest.mark.parametrize("register", ["_fast_client.register_llm_transport(FakeLLMTransport())",
                                      "pass  # the built-in transport"])
def test_plain_chat_never_imports_openai(tmp_path, register, run, tools):
    here = os.path.dirname(__file__)
    script = textwrap.dedent(f"""
        import asyncio, os, sys
        sys.path[:0] = [{os.path.dirname(os.path.dirname(here))!r}, {_fast_client.__file__.rsplit(os.sep, 3)[0]!r}]
        from unit.llm._fake_llm_transport import FakeLLMTransport, ScriptedServer, completion
        from praisonaiagents.llm import _fast_client
        from praisonaiagents import Agent
        {register}
        def get_weather(city: str) -> str:
            '''Get the weather for a city.'''
            return "sunny"
        replies = [(200, {{}}, completion("pong"))]
        if {tools!r}:
            replies.insert(0, (200, {{}}, completion(None, [{TOOL_CALL!r}])))
        server = ScriptedServer(replies)
        os.environ["OPENAI_BASE_URL"] = server.url
        agent = Agent(instructions="x", llm="gpt-4o-mini", output="silent",
                      tools=[get_weather] if {tools!r} else None)
        print({run}, "openai" in sys.modules, "aiohttp" in sys.modules)
    """)
    env = {k: v for k, v in os.environ.items()
           if not k.upper().startswith("OPENAI_") and k.upper() not in _fast_client._SDK_ONLY_ENV}
    env.update(PRAISONAI_NATIVE="1", OPENAI_API_KEY="sk-local-fake", PRAISONAI_HOME=str(tmp_path),
               PRAISONAI_TELEMETRY_DISABLED="true")
    done = subprocess.run([sys.executable, "-c", script], env=env, cwd=tmp_path, capture_output=True,
                          text=True, timeout=120)
    # A lone sync caller on the built-in transport never loads aiohttp (any host); a plain
    # asyncio caller, 3.10 without the thread-loop Runner, or Windows (no threaded route
    # there yet) takes the aiohttp path.
    aiohttp = "built-in" in register and ("asyncio" in run or sys.version_info < (3, 11)
                                          or sys.platform == "win32")
    assert done.stdout.strip().splitlines()[-1] == f"pong False {aiohttp}", done.stderr[-2000:]


# -- drift guards against the installed SDK -----------------------------------

def _model_types(annotation):
    import typing
    import pydantic
    if isinstance(annotation, type) and issubclass(annotation, pydantic.BaseModel):
        return [annotation]
    return [m for arg in typing.get_args(annotation) for m in _model_types(arg)]


def test_tables_match_the_installed_sdk():
    import inspect
    from openai.resources.chat.completions import Completions
    from openai.types.chat import ChatCompletion, ChatCompletionChunk
    from praisonaiagents.llm._fast_views import _CHILD, _FIELDS, _LATER, _LISTS, _SDK_ONLY

    assert _fast_client._CHAT_FIELDS <= set(inspect.signature(Completions.create).parameters)
    checked = set()

    def walk(kind, cls):  # every nested model of ChatCompletion has a view or goes to the SDK
        checked.add(kind)
        assert set(_FIELDS[kind]) <= set(cls.model_fields) <= set(_FIELDS[kind]) | set(_LATER.get(kind, ())), kind
        for name, field in cls.model_fields.items():
            models = _model_types(field.annotation)
            if not models or name in _SDK_ONLY.get(kind, ()):
                continue
            assert (kind, name) in _CHILD, (kind, name)
            assert ((kind, name) in _LISTS) == ("List" in str(field.annotation) or "list" in str(field.annotation))
            for model in models:
                if kind == "Message" and name == "tool_calls" and "function" not in model.model_fields:
                    continue  # openai 2+: other tool call types are returned as SDK objects
                walk(_CHILD[kind, name], model)

    walk("ChatCompletion", ChatCompletion)
    walk("ChatCompletionChunk", ChatCompletionChunk)
    assert checked == set(_FIELDS)
    from praisonaiagents.llm._fast_views import _NATIVE_DUMP
    for kind in _NATIVE_DUMP:  # dumps built without the SDK need every version's fields, in its order
        assert kind not in _LATER and all(_CHILD[k] in _NATIVE_DUMP for k in _CHILD if k[0] == kind), kind
    from openai._constants import DEFAULT_MAX_RETRIES, DEFAULT_TIMEOUT
    assert DEFAULT_MAX_RETRIES == _fast_client._SDK_DEFAULT_MAX_RETRIES
    assert (DEFAULT_TIMEOUT.connect, DEFAULT_TIMEOUT.read) == _fast_client._SDK_DEFAULT_TIMEOUT


def test_private_sdk_symbols_used_still_exist():
    import inspect

    import openai
    from openai import _base_client
    from openai._models import FinalRequestOptions, construct_type

    tools = _fast_client._sdk_tools()
    assert tools._private is not None, "the SDK's private helpers moved; the public fallback is in use"
    assert tools.hx is (getattr(_base_client, "httpx2", None) or _base_client.httpx)
    hx, options = tools.hx, FinalRequestOptions
    for name, params in [("_should_retry", ["self", "response"]),
                         ("_calculate_retry_timeout", ["self", "remaining_retries", "options", "response_headers"]),
                         ("_make_status_error_from_response", ["self", "response"])]:
        assert list(inspect.signature(getattr(openai.OpenAI, name)).parameters) == params, name
    assert {"type_", "value"} <= set(inspect.signature(construct_type).parameters)
    opts = FinalRequestOptions.construct(method="post", url="/chat/completions", max_retries=2)
    assert (opts.method, opts.url, opts.max_retries) == ("post", "/chat/completions", 2)
    for cls_name in _fast_client._HTTPX_ERRORS.values():
        assert issubclass(getattr(hx, cls_name), hx.HTTPError), cls_name
    assert {"request"} <= set(inspect.signature(openai.APIConnectionError.__init__).parameters)
    assert {"request"} <= set(inspect.signature(openai.APITimeoutError.__init__).parameters)
    for module, names in _fast_client._PATCH_POINTS.items():  # the patch check looks at real classes
        if module.startswith("openai") or module == hx.__name__:
            assert all(isinstance(getattr(importlib.import_module(module), n), type) for n in names), module
    assert not _fast_client._sdk_patched()


@pytest.mark.parametrize("env,per_call,expected", [
    (None, {}, (5.0, 600.0)), ("7", {}, (7.0, 7.0)), ("7", {"timeout": 3}, (3, 3)),
    (None, {"timeout": None}, (None, None)),
])
def test_timeouts_follow_the_sdk(monkeypatch, transport, env, per_call, expected):
    if env:
        monkeypatch.setenv("OPENAI_TIMEOUT", env)
    _set_mode(monkeypatch, True)
    server = ScriptedServer([(200, {}, completion())])
    try:
        _plain_create(server.url, **per_call)
    finally:
        server.close()
    assert transport.calls[0][4] == expected


# -- review follow-ups ----------------------------------------------------------

def _sdk_plain(url, **options):
    import openai
    return openai.OpenAI(api_key="sk-local-fake", base_url=url, **options)


def test_assigned_client_options_reach_both_routes(monkeypatch, transport):
    _set_mode(monkeypatch, True)
    server = ScriptedServer([(200, {}, completion())])
    try:
        fast = OpenAIClient(base_url="http://127.0.0.1:9/v1", max_retries=5).sync_client
        fast.base_url, fast.api_key, fast.timeout, fast.max_retries = server.url, "sk-new", 7, 0
        fast.chat.completions.create(model="m", messages=[{"role": "user", "content": "x"}])
        fast.chat.completions.create(model="m", messages=[{"role": "user", "content": "x"}], extra_headers={"X": "1"})
    finally:
        server.close()
    (_, url, headers, _, timeout), = transport.calls  # the second call went to the SDK
    assert url == server.url + "/chat/completions" and headers["Authorization"] == "Bearer sk-new"
    assert timeout == (7, 7)
    assert [h["authorization"] for _, h, _ in server.requests] == ["Bearer sk-new"] * 2
    assert (fast.api_key, fast.timeout, fast.max_retries) == ("sk-new", 7, 0)
    fast.api_key = "sk-newer"  # the SDK client exists now: both see it
    assert fast._sdk_client.api_key == "sk-newer"


@pytest.mark.parametrize("is_async", [False, True])
def test_organization_and_project_stay_with_the_client(monkeypatch, transport, is_async):
    _set_mode(monkeypatch, True)
    monkeypatch.setenv("OPENAI_ORG_ID", "org-original")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "project-original")
    server = ScriptedServer([(200, {}, completion())])

    async def run():
        owner = OpenAIClient(base_url=server.url, max_retries=0)
        client = owner.async_client if is_async else owner.sync_client
        monkeypatch.setenv("OPENAI_ORG_ID", "org-later")
        monkeypatch.setenv("OPENAI_PROJECT_ID", "project-later")

        async def send(**kwargs):
            result = client.chat.completions.create(
                model="m", messages=[{"role": "user", "content": "x"}], **kwargs
            )
            if is_async:
                await result

        await send()
        await send(extra_headers={"X": "fallback"})
        client.organization, client.project = "org-assigned", "project-assigned"
        await send()
        await send(extra_headers={"X": "fallback"})
        if is_async:
            await client.close()
        else:
            client.close()

    try:
        asyncio.run(run())
    finally:
        server.close()

    assert len(transport.calls) == 2
    assert [(headers.get("openai-organization"), headers.get("openai-project"))
            for _, headers, _ in server.requests] == [
        ("org-original", "project-original"),
        ("org-original", "project-original"),
        ("org-assigned", "project-assigned"),
        ("org-assigned", "project-assigned"),
    ]


def _logprobs_completion():
    body = completion("see [1]")
    body["choices"][0]["logprobs"] = {"content": [{"token": "see", "logprob": -0.25, "bytes": [115],
                                                   "top_logprobs": [{"token": "see", "logprob": -0.25}]}],
                                      "refusal": None}
    body["choices"][0]["message"]["annotations"] = [
        {"type": "url_citation", "url_citation": {"url": "https://e.x", "title": "E", "start_index": 4,
                                                  "end_index": 7}}]
    return body


@pytest.mark.parametrize("body,view", [
    (_logprobs_completion(), False),
    (dict(completion(), metadata={"a": "b"}), True),
    (completion(None, [dict(TOOL_CALL, type="custom", custom={"name": "n", "input": "i"})]), False),
    (dict(completion(), choices=[dict(completion()["choices"][0], logprobs=None)]), True),
])
def test_nested_fields_read_as_on_the_sdk_object(monkeypatch, transport, body, view):
    (sdk, _), (fast, _) = _both(monkeypatch, transport, [(200, {}, body)], _plain_create)
    assert (type(fast).__name__ == "FastView") is view and str(fast) == str(sdk) and fast == sdk
    for name in ("metadata", "moderation"):  # declared by openai 2+ only
        assert repr(getattr(fast, name, "absent")) == repr(getattr(sdk, name, "absent"))
    assert repr(getattr(fast.usage.prompt_tokens_details, "image_tokens", "absent")) \
        == repr(getattr(sdk.usage.prompt_tokens_details, "image_tokens", "absent"))
    choice, sdk_choice = fast.choices[0], sdk.choices[0]
    if sdk_choice.logprobs is not None:
        assert choice.logprobs.content[0].logprob == sdk_choice.logprobs.content[0].logprob == -0.25
        assert choice.logprobs.content[0].top_logprobs[0].token == "see"
        assert choice.message.annotations[0].url_citation.url == "https://e.x"
    if sdk_choice.message.tool_calls:
        assert repr(choice.message.tool_calls[0]) == repr(sdk_choice.message.tool_calls[0])


def test_views_copy_deepcopy_pickle_and_compare_like_sdk_objects(monkeypatch, transport):
    import copy
    import pickle
    script = [(200, {}, completion(None, [TOOL_CALL]))]
    (sdk, _), (fast, _) = _both(monkeypatch, transport, script, _plain_create)
    message = fast.choices[0].message
    history = [{"role": "assistant", "content": None, "tool_calls": message.tool_calls}]
    copied = copy.deepcopy(history)
    call = copied[0]["tool_calls"][0]
    assert call == message.tool_calls[0] == sdk.choices[0].message.tool_calls[0]
    call.function.name = "renamed"
    assert message.tool_calls[0].function.name == "get_weather" and "renamed" in str(call)
    assert call != message.tool_calls[0]
    shallow, sdk_shallow = copy.copy(message), copy.copy(sdk.choices[0].message)
    shallow.content = "changed"
    assert message.content is None and shallow.content == "changed"
    assert (shallow.tool_calls[0] is message.tool_calls[0]) \
        == (sdk_shallow.tool_calls[0] is sdk.choices[0].message.tool_calls[0])  # nested objects shared
    assert shallow.model_dump()["content"] == "changed" and message.model_dump()["content"] is None
    loaded = pickle.loads(pickle.dumps(fast))
    assert str(loaded) == str(fast) and loaded == fast == sdk
    with pytest.raises(TypeError):
        hash(fast)  # like the SDK's models
    with pytest.raises(TypeError):
        hash(sdk)


def test_in_place_list_edits_reach_model_dump_like_the_sdk(monkeypatch, transport):
    import copy
    script = [(200, {}, completion(None, [TOOL_CALL]))]
    (sdk, _), (fast, _) = _both(monkeypatch, transport, script, _plain_create)
    for response in (fast, sdk):
        response.choices[0].message.tool_calls.clear()
    assert fast.model_dump() == sdk.model_dump() and str(fast) == str(sdk)
    assert fast.choices[0].message.model_dump()["tool_calls"] == []
    assert copy.deepcopy(fast).model_dump() == sdk.model_dump()


@pytest.mark.parametrize("option,value", [("timeout", "httpx-timeout"), ("max_retries", -1), ("max_retries", 1.5)])
def test_unsupported_client_options_go_to_the_sdk(monkeypatch, transport, quick_retries, option, value):
    if value == "httpx-timeout":
        from openai import _base_client
        value = (getattr(_base_client, "httpx2", None) or _base_client.httpx).Timeout(3.0)
    _set_mode(monkeypatch, True)
    results = []
    for build in (lambda url: OpenAIClient(base_url=url).sync_client, _sdk_plain):
        server = ScriptedServer([(500, {}, {"error": {"message": "x"}}), (200, {}, completion())])
        try:
            try:
                client = build(server.url)
                setattr(client, option, value)
                results.append(str(client.chat.completions.create(model="m", messages=[{"role": "user", "content": "x"}])))
            except Exception as e:  # noqa: BLE001 - compared with the SDK's own outcome
                results.append(repr(e))
            results.append(len(server.requests))
        finally:
            server.close()
    assert transport.calls == [] and results[:2] == results[2:]


def test_negative_max_retries_from_the_environment_goes_to_the_sdk(monkeypatch, transport):
    monkeypatch.setenv("OPENAI_MAX_RETRIES", "-1")
    _set_mode(monkeypatch, True)
    server = ScriptedServer([(200, {}, completion())])
    try:
        try:
            result = _plain_create(server.url)
        except Exception as e:  # noqa: BLE001 - openai 2+ rejects it; 1.x sends once
            result = e
    finally:
        server.close()
    assert result is not None and transport.calls == []


def test_wrapped_sdk_methods_keep_the_sdk_route(monkeypatch, transport):
    from openai.resources.chat.completions import Completions
    seen = []
    original = Completions.create

    @functools.wraps(original)
    def traced(self, *args, **kwargs):
        seen.append(kwargs["model"])
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Completions, "create", traced)
    _set_mode(monkeypatch, True)
    server = ScriptedServer([(200, {}, completion())])
    try:
        _plain_create(server.url)
    finally:
        server.close()
    assert seen == ["gpt-4o-mini"] and transport.calls == []


class _Proxy:
    """A wrapper like wrapt's: it reports the wrapped function's class and equality."""

    def __init__(self, wrapped, seen):
        self.__wrapped__, self._seen = wrapped, seen

    __class__ = property(lambda self: type(self.__wrapped__))
    __hash__ = None

    def __eq__(self, other):
        return self.__wrapped__ == other

    def __get__(self, instance, owner):
        return self if instance is None else functools.partial(self, instance)

    def __call__(self, *args, **kwargs):
        self._seen.append(1)
        return self.__wrapped__(*args, **kwargs)


def _http_module(name):
    """``httpx``/``httpcore``, or the ``2`` package that openai 3 uses instead."""
    from openai import _base_client
    return importlib.import_module(name + ("2" if hasattr(_base_client, "httpx2") else ""))


# (sync target, async target): where tracing and mocking libraries hook an SDK request.
_HOOKS = {
    "openinference": lambda oai: ((oai.OpenAI, "request"), (oai.AsyncOpenAI, "request")),
    "otel-httpx, vcrpy": lambda oai: ((_http_module("httpx").HTTPTransport, "handle_request"),
                                      (_http_module("httpx").AsyncHTTPTransport, "handle_async_request")),
    "respx (httpx)": lambda oai: ((_http_module("httpx").Client, "_transport_for_url"),
                                  (_http_module("httpx").AsyncClient, "_transport_for_url")),
    "respx (httpcore)": lambda oai: ((_http_module("httpcore").ConnectionPool, "handle_request"),
                                     (_http_module("httpcore").AsyncConnectionPool, "handle_async_request")),
    "openai create": lambda oai: tuple((getattr(oai.resources.chat.completions, n), "create")
                                       for n in ("Completions", "AsyncCompletions")),
}


@pytest.mark.parametrize("first_call", [True, False], ids=["patched-later", "patched-first"])
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("hook", list(_HOOKS))
def test_instrumented_sdk_keeps_the_sdk_route_until_removed(monkeypatch, transport, hook, is_async, first_call):
    import openai
    import openai.resources.chat.completions
    owner, method = _HOOKS[hook](openai)[is_async]
    monkeypatch.setattr(_fast_client, "_unpatched", ((), {}))
    _set_mode(monkeypatch, True)
    server = ScriptedServer([(200, {}, completion())])
    kwargs = {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]}

    async def acall():
        client = OpenAIClient(base_url=server.url).async_client
        try:
            return await client.chat.completions.create(**kwargs)
        finally:
            await client.close()

    def fast_calls():
        before = len(transport.calls)
        asyncio.run(acall()) if is_async else _plain_create(server.url)
        return len(transport.calls) - before

    seen = []
    try:
        if first_call:
            assert fast_calls() == 1
        with monkeypatch.context() as patched:
            patched.setattr(owner, method, _Proxy(getattr(owner, method), seen))
            assert fast_calls() == 0 and seen == [1], "the wrapper must see the request"
        assert fast_calls() == 1 and seen == [1], "once removed, the fast path is back"
    finally:
        server.close()


def test_a_context_manager_around_an_sdk_method_keeps_the_sdk_route(monkeypatch):
    import contextlib
    from openai.resources.chat.completions import Completions

    @contextlib.contextmanager
    def span():
        yield

    assert not _fast_client._sdk_patched()
    with monkeypatch.context() as patched:
        patched.setattr(Completions, "create", span()(Completions.create))
        assert _fast_client._sdk_patched()
    assert not _fast_client._sdk_patched()


def test_a_base_class_added_later_is_noticed_and_forgotten():
    from openai.resources.chat.completions import Completions

    class Traced:
        def _post(self, *args, **kwargs):
            raise AssertionError

    assert not _fast_client._sdk_patched()
    bases = Completions.__bases__
    try:
        Completions.__bases__ = (Traced, *bases)
        assert _fast_client._sdk_patched()
    finally:
        Completions.__bases__ = bases
    assert not _fast_client._sdk_patched()


@pytest.mark.parametrize("target,name,value", [
    ("openai", "OpenAI", MagicMock()), ("openai", "OpenAI", lambda **kw: None),
    ("openai.resources.chat.completions.Completions", "with_raw_response", types.SimpleNamespace()),
    ("openai.resources.chat.completions.Completions", "with_raw_response", MagicMock()),
    ("openai.OpenAI", "post", staticmethod(lambda *a, **kw: None)),
    ("openai.resources.chat.completions.Completions", "create", type("Fake", (), {})),
    ("openai.resources.chat.completions.Completions", "create", MagicMock())])
def test_replaced_sdk_parts_are_noticed_and_forgotten(monkeypatch, target, name, value):
    import openai.resources.chat.completions  # noqa: F401
    assert not _fast_client._sdk_patched()
    with monkeypatch.context() as patched:
        patched.setattr(f"{target}.{name}", value)
        assert _fast_client._sdk_patched()
    assert not _fast_client._sdk_patched()


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("target", ["httpx.Client.send", "openai.resources.chat.completions.Completions.create"])
def test_code_replaced_inside_a_function_is_noticed_and_forgotten(monkeypatch, target, wrapped):
    """``function.__code__ = ...`` changes what runs while the class keeps the same attributes."""
    import inspect
    import openai  # noqa: F401 - the check looks at loaded modules
    if target.startswith("httpx."):
        module, cls = _http_module("httpx"), "Client"
    else:
        module, cls = importlib.import_module("openai.resources.chat.completions"), "Completions"
    function = vars(getattr(module, cls))[target.rpartition(".")[2]]
    if wrapped:  # create is a decorated function: change the one inside
        function = inspect.unwrap(function)
    assert not _fast_client._sdk_patched()
    code = function.__code__
    free = ", ".join(code.co_freevars) or "()"
    scope = {}
    exec("def outer():\n " + "".join(f"{v} = " for v in code.co_freevars) + "None\n"
         f" def traced(*args, **kwargs):\n  {free}\n return traced\n", scope)
    monkeypatch.setattr(function, "__code__", scope["outer"]().__code__)
    assert _fast_client._sdk_patched()
    assert _fast_client._sdk_patched()  # and stays noticed
    monkeypatch.setattr(function, "__code__", code)
    assert not _fast_client._sdk_patched()


@pytest.mark.parametrize("hooked", ["openai", "json"])
def test_pending_import_hook_on_the_sdk_keeps_the_sdk_route(tmp_path, hooked):
    """ddtrace and wrapt patch openai when it is first imported: the SDK route must import it."""
    here = os.path.dirname(__file__)
    script = textwrap.dedent(f"""
        import importlib.util, sys
        sys.path[:0] = [{os.path.dirname(os.path.dirname(here))!r}, {_fast_client.__file__.rsplit(os.sep, 3)[0]!r}]
        from unit.llm._fake_llm_transport import ScriptedServer, completion
        from praisonaiagents.llm import _fast_client
        from praisonaiagents.llm.openai_client import OpenAIClient

        seen = []

        class Loader:
            __module__ = "some_tracer"
            def __init__(self, inner):
                self.inner = inner
            def create_module(self, spec):
                return self.inner.create_module(spec)
            def exec_module(self, module):
                self.inner.exec_module(module)
                original = module.OpenAI.request
                def request(self, *args, **kwargs):
                    seen.append(1)
                    return original(self, *args, **kwargs)
                module.OpenAI.request = request

        class Finder:
            busy = False
            def find_spec(self, name, path=None, target=None):
                if name != {hooked!r} or self.busy:
                    return None
                self.busy = True
                try:
                    spec = importlib.util.find_spec(name)
                finally:
                    self.busy = False
                spec.loader = Loader(spec.loader)
                return spec

        server = ScriptedServer([(200, {{}}, completion("pong"))])
        create = OpenAIClient(base_url=server.url).sync_client.chat.completions.create
        ask = lambda: create(model="gpt-4o-mini", messages=[{{"role": "user", "content": "hi"}}])
        ask()
        assert "openai" not in sys.modules and not seen
        sys.meta_path.insert(0, Finder())  # set up after the first call
        ask(), ask()
        print(len(seen), "openai" in sys.modules)
    """)
    env = {k: v for k, v in os.environ.items()
           if not k.upper().startswith("OPENAI_") and k.upper() not in _fast_client._SDK_ONLY_ENV}
    env.update(PRAISONAI_NATIVE="1", OPENAI_API_KEY="sk-local-fake", PRAISONAI_HOME=str(tmp_path),
               PRAISONAI_TELEMETRY_DISABLED="true")
    done = subprocess.run([sys.executable, "-c", script], env=env, cwd=tmp_path, capture_output=True,
                          text=True, timeout=120)
    expected = "2 True" if hooked == "openai" else "0 False"
    assert done.stdout.strip() == expected, done.stderr[-2000:]


_SDK_MODULES = ("openai", "httpx", "httpx2", "httpcore", "httpcore2")


@pytest.fixture
def unloaded_sdk(monkeypatch):
    """As before the first SDK import: none of its modules is loaded and nothing was probed."""
    for name in list(sys.modules):
        if name.partition(".")[0] in _SDK_MODULES:
            monkeypatch.delitem(sys.modules, name)
    # without the finders of pytest plugins such as ddtrace's
    monkeypatch.setattr(sys, "meta_path", [importlib.machinery.BuiltinImporter, importlib.machinery.PathFinder])
    monkeypatch.setattr(_fast_client, "_probed", ((), False))
    monkeypatch.setattr(_fast_client, "_unpatched", ((), {}))


def test_unlocatable_sdk_modules_do_not_break_the_call(monkeypatch, unloaded_sdk):
    class Blocker:
        def find_spec(self, name, path=None, target=None):
            if name == "openai":
                raise ImportError("blocked")

    sys.meta_path.insert(0, Blocker())
    monkeypatch.setitem(sys.modules, "httpx", types.ModuleType("httpx"))  # a stub: its __spec__ is None
    assert not _fast_client._sdk_patched()


@pytest.mark.parametrize("package,hooked", [
    ("some_tracer.hooks", True), ("beartype.claw._importlib", False), ("pyimod02_importers", False)])
def test_only_loaders_that_may_patch_the_sdk_count(unloaded_sdk, package, hooked):
    loader = type("Loader", (), {"__module__": package})()

    class Finder:
        def find_spec(self, name, path=None, target=None):
            return importlib.machinery.ModuleSpec(name, loader) if name == "openai" else None

    sys.meta_path.insert(0, Finder())
    assert _fast_client._sdk_patched() is hooked


@pytest.mark.parametrize("registry,attr", [
    ("wrapt.importer", "_post_import_hooks"), ("newrelic.api.import_hook", "_import_hooks")])
@pytest.mark.parametrize("target", ["openai.resources.chat.completions", "httpcore._sync.connection_pool"])
@pytest.mark.parametrize("openai_loaded", [False, True])
def test_hook_waiting_for_an_sdk_submodule_is_noticed(
        monkeypatch, unloaded_sdk, registry, attr, openai_loaded, target):
    hooks = {"redis": [print]}
    monkeypatch.setitem(sys.modules, registry, types.SimpleNamespace(**{attr: hooks}))
    if openai_loaded:  # it loads its resources only when they are used
        monkeypatch.setitem(sys.modules, "openai", types.ModuleType("openai"))
    assert not _fast_client._sdk_patched()
    hooks[target] = [print]  # after the first call, by the same finder
    assert _fast_client._sdk_patched()


def test_sdk_still_being_imported_by_another_thread_keeps_the_sdk_route(monkeypatch):
    import openai.resources.chat.completions  # noqa: F401
    assert not _fast_client._sdk_patched()
    monkeypatch.setattr(openai.__spec__, "_initializing", True)  # import hooks run at its end
    assert _fast_client._sdk_patched()


def test_frozen_sdk_with_relative_file_names_is_not_patched(monkeypatch):
    import openai
    monkeypatch.setattr(_fast_client, "_unpatched", ((), {}))
    init = openai.OpenAI.__init__
    monkeypatch.setattr(init, "__code__", init.__code__.replace(co_filename=os.path.join("openai", "_client.py")))
    assert not _fast_client._sdk_patched()
    copy = types.FunctionType(init.__code__, dict(init.__globals__), closure=init.__closure__)
    monkeypatch.setattr(openai.OpenAI, "__init__", copy)
    assert _fast_client._sdk_patched()


def test_replaced_sdk_class_defined_elsewhere_is_noticed(monkeypatch):
    import openai

    class Traced(openai.OpenAI):
        pass

    monkeypatch.setattr(openai, "OpenAI", Traced)
    assert _fast_client._sdk_patched()


def test_closed_client_fails_like_a_closed_sdk_client(monkeypatch, transport):
    import asyncio
    _set_mode(monkeypatch, True)
    args = {"model": "m", "messages": [{"role": "user", "content": "x"}]}

    def outcome(call):
        try:
            return repr(call())
        except Exception as e:  # noqa: BLE001 - compared with the SDK's own error
            return type(e), str(e)

    with OpenAIClient(base_url="http://127.0.0.1:9/v1", max_retries=0).sync_client as fast:
        pass
    sdk = _sdk_plain("http://127.0.0.1:9/v1", max_retries=0)
    sdk.close()
    assert outcome(lambda: fast.chat.completions.create(**args)) == outcome(lambda: sdk.chat.completions.create(**args))

    async def run_async():
        import openai
        async with _fast_client.AsyncFastOpenAIClient(
                "k", "http://127.0.0.1:9/v1", 0, None,
                lambda: openai.AsyncOpenAI(api_key="k", base_url="http://127.0.0.1:9/v1", max_retries=0)) as afast:
            pass
        asdk = openai.AsyncOpenAI(api_key="k", base_url="http://127.0.0.1:9/v1", max_retries=0)
        await asdk.close()
        out = []
        for client in (afast, asdk):
            try:
                await client.chat.completions.create(**args)
            except Exception as e:  # noqa: BLE001 - compared with the SDK's own error
                out.append((type(e), str(e)))
        return out

    a, b = asyncio.run(run_async())
    assert a == b and transport.calls == []
    assert not hasattr(fast, "__aenter__") and not hasattr(_fast_client.AsyncFastOpenAIClient, "__enter__")


def test_unexpected_transport_errors_become_connection_errors(monkeypatch, transport):
    import openai
    boom = ValueError("transport bug")

    def broken(*args):
        transport.calls.append(args)
        raise boom

    monkeypatch.setattr(transport, "send", broken)
    with pytest.raises(openai.APIConnectionError) as caught:
        _set_mode(monkeypatch, True)
        _error_create(2)("http://127.0.0.1:9/v1")
    assert caught.value.__cause__ is boom and len(transport.calls) == 1  # never re-sent


@pytest.mark.parametrize("headers,body", [
    ({}, [1, 2]), ({}, b"not json"), ({}, b""), ({"content-type": "text/plain"}, b"plain text"),
    ({"content-type": "text/plain"}, json.dumps(completion()).encode()), ({}, b"\"a string\""),
])
def test_unusual_success_bodies_match_the_sdk(monkeypatch, transport, headers, body):
    (sdk, _), (fast, _) = _both(monkeypatch, transport, [(200, headers, body)], _plain_create)
    if isinstance(sdk, Exception):
        assert type(sdk) is type(fast) and str(sdk) == str(fast)
    else:
        assert type(sdk) is type(fast) or type(fast).__name__ == "FastView"
        assert repr(sdk) == repr(fast)


def test_turning_the_flag_off_reroutes_existing_clients(monkeypatch, transport):
    _set_mode(monkeypatch, True)
    server = ScriptedServer([(200, {}, completion())])
    try:
        fast = OpenAIClient(base_url=server.url).sync_client
        args = {"model": "m", "messages": [{"role": "user", "content": "x"}]}
        fast.chat.completions.create(**args)
        _set_mode(monkeypatch, False)
        fast.chat.completions.create(**args)
        _set_mode(monkeypatch, True)
        replacement = FakeLLMTransport()
        _fast_client.register_llm_transport(replacement)
        fast.chat.completions.create(**args)
    finally:
        server.close()
    assert len(transport.calls) == 1 and len(replacement.calls) == 1 and len(server.requests) == 3


def test_closed_async_client_does_not_open_a_new_sdk_client(monkeypatch, transport):
    _set_mode(monkeypatch, True)
    client = OpenAIClient(base_url="http://127.0.0.1:9/v1").async_client
    asyncio.run(client.close())
    assert client.is_closed()
    with pytest.raises(RuntimeError, match="closed"):
        client.embeddings
    assert client._sdk_client is None


def test_text_body_keeps_its_declared_charset():
    assert _fast_client._parse({"content-type": "text/plain; charset=iso-8859-1"}, b"caf\xe9") == "café"
    assert _fast_client._parse({"content-type": "text/plain; charset=nope"}, b"ok") == "ok"


def test_public_fallback_reads_an_http_date_retry_after():
    import email.utils
    tools = _fast_client._SdkErrors()
    tools._private = None
    when = email.utils.formatdate(time.time() + 30, usegmt=True)
    assert 25 < tools.delay(2, 2, {"retry-after": when}) <= 30
    assert tools.delay(2, 2, {"retry-after-ms": "5", "retry-after": when}) == 0.005  # numeric first


def test_missing_construct_type_still_accepts_what_it_accepted(monkeypatch):
    import builtins
    from praisonaiagents.llm import _fast_views
    real_import = builtins.__import__

    def no_construct_type(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "openai._models" and fromlist and "construct_type" in fromlist:
            raise ImportError("moved")
        return real_import(name, globals, locals, fromlist, level)
    monkeypatch.setattr(builtins, "__import__", no_construct_type)
    data = completion()
    del data["created"]  # construct_type accepts this; model_validate does not
    assert _fast_views.build_sdk_object(data).id == data["id"]


def test_close_during_backoff_stops_the_next_attempt(monkeypatch, transport):
    _set_mode(monkeypatch, True)
    server = ScriptedServer([(500, {"retry-after-ms": "5"}, {"error": {"message": "x"}})])
    try:
        client = OpenAIClient(base_url=server.url, max_retries=2).sync_client
        monkeypatch.setattr(_fast_client, "_sleep", lambda delay: client.close())
        with pytest.raises(RuntimeError, match="closed"):
            client.chat.completions.create(model="m", messages=[{"role": "user", "content": "x"}])
        assert len(server.requests) == 1
    finally:
        server.close()


def test_list_edits_reassignments_and_shared_copies_match_the_sdk(monkeypatch, transport):
    import copy
    second = {**TOOL_CALL, "id": "call_2"}
    script = [(200, {}, completion(None, [TOOL_CALL, second]))]
    (sdk, _), (fast, _) = _both(monkeypatch, transport, script, _plain_create)
    results = []
    for response in (fast, sdk):
        message = response.choices[0].message
        message.tool_calls  # handed out, then replaced
        message.tool_calls = message.tool_calls[1:]
        kept = message.tool_calls[0]
        shallow = copy.copy(message)
        shallow.model_dump()  # cached, then a shared child changes
        kept.function.name = "renamed"
        results.append((response.model_dump(), kept.model_dump(), shallow.model_dump(), str(kept)))
        message.tool_calls.reverse()
        message.tool_calls.clear()
        results.append(response.model_dump())
    assert results[:2] == results[2:]


def test_view_list_edits_after_copy_or_assignment_reach_model_dump(monkeypatch, transport):
    import copy
    call = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
    script = [(200, {}, completion(tool_calls=[call]))]
    _set_mode(monkeypatch, True)
    server = ScriptedServer(script * 2)
    try:
        response = _plain_create(server.url)
        shallow = copy.copy(response)  # copied before choices is read
        response.choices[0].message.tool_calls.clear()
        shallow.choices[0].message.tool_calls  # noqa: B018 - read through the copy too
        assert response.model_dump()["choices"][0]["message"]["tool_calls"] == []

        message = _plain_create(server.url).choices[0].message
        assigned = [message.tool_calls[0]]
        message.tool_calls = assigned
        assert len(message.model_dump()["tool_calls"]) == 1
        assigned.clear()  # in place, after a dump
        assert message.model_dump()["tool_calls"] == []
    finally:
        server.close()


def test_replayed_view_sends_its_in_place_list_edits(monkeypatch, transport):
    call = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
    _set_mode(monkeypatch, True)
    server = ScriptedServer([(200, {}, completion(tool_calls=[call])), (200, {}, completion())])
    try:
        client = OpenAIClient(base_url=server.url).sync_client
        msg = client.chat.completions.create(
            model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}]).choices[0].message
        msg.tool_calls.clear()  # no model_dump() before the replay
        client.chat.completions.create(model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}, msg])
        assert _bodies(server)[1]["messages"][1]["tool_calls"] == []
    finally:
        server.close()


@pytest.mark.parametrize("path", ["/team name/v1", "/équipe/v1", "/a%20b/v1"])
def test_base_url_path_is_escaped_as_the_sdk_does(monkeypatch, transport, path):
    def run(url):
        return _plain_create(url.replace("/v1", path))

    (sdk, s1), (fast, s2) = _both(monkeypatch, transport, [(200, {}, completion())], run)
    assert s2.requests[0][0] == s1.requests[0][0]
    assert fast.model_dump() == sdk.model_dump()


def test_async_base_url_path_is_escaped_as_the_sdk_does(monkeypatch, transport):
    async def call(url):
        client = OpenAIClient(base_url=url.replace("/v1", "/team name/v1"))
        return await client.async_client.chat.completions.create(
            model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}])

    (sdk, s1), (fast, s2) = _both(monkeypatch, transport, [(200, {}, completion())],
                                  lambda url: asyncio.run(call(url)))
    assert s2.requests[0][0] == s1.requests[0][0]


_threaded_route = pytest.mark.skipif(sys.platform == "win32", reason="Windows keeps the aiohttp route")


@_threaded_route
def test_sync_bridge_cancellation_disconnects_in_progress_request(monkeypatch, tmp_path):
    """Cancelling the bridge closes its connection before returning to the caller."""
    import http.client
    from praisonaiagents.llm import _fast_transport

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("no_proxy", "*")
    _set_mode(monkeypatch, True)
    native = FastTransport()
    monkeypatch.setattr(_fast_client, "_transport", native)
    monkeypatch.setattr(_fast_transport, "_sync_caller_alone", lambda: True)

    async def request():
        client_socket, peer = socket.socketpair()
        with client_socket, peer:
            conn = http.client.HTTPConnection("127.0.0.1", 80)
            conn.sock = client_socket
            monkeypatch.setattr(native, "_checkout", lambda key: conn)
            peer.setblocking(False)
            loop = asyncio.get_running_loop()
            client = OpenAIClient(base_url="http://127.0.0.1/v1", api_key="sk-local-fake")
            task = asyncio.create_task(client.async_client.chat.completions.create(
                model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}]))
            received = bytearray()
            while b'"content":"hi"' not in received:
                read = asyncio.ensure_future(loop.sock_recv(peer, 4096))
                done, _ = await asyncio.wait({read, task}, timeout=10, return_when=asyncio.FIRST_COMPLETED)
                if read not in done:  # show why no request came, not only that none did
                    read.cancel()
                    assert task in done, f"no request within 10 s, got {bytes(received)!r}"
                    task.result()
                    pytest.fail(f"the call returned before writing the request, got {bytes(received)!r}")
                chunk = read.result()
                assert chunk, "connection closed before writing the request"
                received.extend(chunk)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert await asyncio.wait_for(loop.sock_recv(peer, 1), timeout=0.3) == b""

    asyncio.run(request())


@_threaded_route
def test_sync_bridge_cancellation_closes_connecting_socket(monkeypatch, tmp_path):
    from praisonaiagents.llm import _fast_transport

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("no_proxy", "*")
    monkeypatch.setattr(_fast_transport, "_sync_caller_alone", lambda: True)

    async def request():
        native = FastTransport()
        loop = asyncio.get_running_loop()
        connecting = loop.create_future()

        async def connect(sock, address):
            assert address == ("127.0.0.1", 80)
            connecting.set_result(sock)
            await loop.create_future()

        monkeypatch.setattr(loop, "sock_connect", connect)
        task = asyncio.create_task(native.asend("POST", "http://127.0.0.1/v1", {}, b"{}", (5, 10)))
        sock = await asyncio.wait_for(connecting, timeout=2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert sock.fileno() == -1

    asyncio.run(request())


def test_http_client_still_dials_through_create_connection():
    """The threaded bridge relies on two http.client behaviours; fail loudly here if a
    Python release changes them: ``connect()`` dials through ``_create_connection``
    (how the pre-connected socket is handed in), and ``auto_open = False`` stops a
    closed connection from redialling (so a cancelled call is never resent)."""
    import http.client

    listener = socket.create_server(("127.0.0.1", 0))
    ours = socket.create_connection(listener.getsockname())
    peer, _ = listener.accept()
    with listener, ours, peer:
        conn = http.client.HTTPConnection("127.0.0.1", 9)
        conn._create_connection = lambda *args, **kwargs: ours
        conn.connect()
        assert conn.sock is ours
        conn.auto_open = False
        conn.close()
        dialled = []
        conn._create_connection = lambda *args, **kwargs: dialled.append(args)
        with pytest.raises(http.client.NotConnected):
            conn.request("GET", "/")
        assert dialled == []


@_threaded_route
def test_sync_bridge_follows_redirects_to_other_hosts_without_aiohttp(monkeypatch, tmp_path):
    """Every hop of a lone sync caller stays on the threaded sync client, https included."""
    from praisonaiagents.llm import _fast_transport

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("no_proxy", "*")
    monkeypatch.setattr(_fast_transport, "_sync_caller_alone", lambda: True)
    native = FastTransport()
    remote = "https://example.test/reply"
    hops = []

    async def hop(method, url, headers, body, timeout):
        hops.append((method, url, body))
        return (303, [("Location", remote)], b"") if len(hops) == 1 else (200, [], b"response")

    async def no_aiohttp(*args, **kwargs):
        raise AssertionError("aiohttp path used")

    monkeypatch.setattr(native, "_asend_threaded_once", hop)
    monkeypatch.setattr(native, "_asend_aiohttp", no_aiohttp)
    assert asyncio.run(native.asend("POST", "http://127.0.0.1/v1", {}, b"{}", (5, 10))) == (200, [], b"response")
    assert hops == [("POST", "http://127.0.0.1/v1", b"{}"), ("GET", remote, None)]


# -- sync bridge: threaded http.client path against real local sockets ---------

_socket_log = []  # what happened to the sockets during one ``threaded`` test, in order


def _log_socket(what, sock=None):
    """Note one event with its time, thread, socket and callers; ``_RawServer.close`` prints them."""
    import threading
    where = ""
    if sock is not None:
        ends = []
        for name in ("getsockname", "getpeername"):
            try:
                ends.append(str(getattr(sock, name)()[1]))
            except (OSError, IndexError):  # closed, not connected, or no TCP socket
                ends.append("?")
        frame, callers = sys._getframe(1), []
        while frame is not None and len(callers) < 4:
            name = os.path.basename(frame.f_code.co_filename)
            if name not in ("socket.py", "ssl.py") and frame.f_code.co_name != "logged":
                callers.append(f"{name}:{frame.f_lineno}")
            frame = frame.f_back
        where = f" fd={sock.fileno()} port {'->'.join(ends)} from {' < '.join(callers)}"
    _socket_log.append(f"{time.monotonic():.4f} [{threading.current_thread().name}] {what}{where}")


def _log_socket_ends(monkeypatch):
    """Note every ``shutdown`` and ``close`` of a Python socket, whoever calls it."""
    def noting(name):
        real = getattr(socket.socket, name)

        def logged(sock, *args):
            if sock.fileno() != -1:
                _log_socket(f"{name}{args}", sock)
            return real(sock, *args)
        return logged

    _socket_log.clear()
    for name in ("shutdown", "close"):
        monkeypatch.setattr(socket.socket, name, noting(name))


class _RawServer:
    """A loopback HTTP(S) server for the threaded path that counts what it sees.

    ``plan(n)`` says what to do with the n-th request (from 1): ``"reply"`` with a
    completion (keep-alive), ``"late"``: the same after a moment, or ``"hang"``:
    read it, never answer, and wait for the client to close. ``handshake=False``
    (TLS only) accepts TCP but never answers the ClientHello. Every socket has a timeout so a broken client can't hang it.
    """

    def __init__(self, tls=None, plan=lambda n: "reply", handshake=True):
        import ssl
        import threading
        self.ctx = None
        if tls:  # (cert, key)
            self.ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            self.ctx.load_cert_chain(*tls)
        self.plan, self.handshake = plan, handshake
        self.cond = threading.Condition()
        self.connections, self.hellos, self.closed = 0, 0, 0
        self.requests = []  # request bodies, in arrival order
        self.ends = []  # why each connection ended
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(16)
        self.port = self.sock.getsockname()[1]
        self.url = f"{'https' if tls else 'http'}://127.0.0.1:{self.port}/v1"
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        import threading
        while True:
            try:
                client, _ = self.sock.accept()
            except OSError:
                return
            _log_socket("server: accepted", client)
            with self.cond:
                self.connections += 1
                self.cond.notify_all()
            threading.Thread(target=self._serve, args=(client,), daemon=True).start()

    def _drain(self, conn):
        while conn.recv(65536):
            pass

    def _serve(self, client):
        client.settimeout(15)
        conn, why = client, "the client closed it"
        try:
            if self.ctx is not None:
                if not self.handshake:
                    if client.recv(65536):
                        with self.cond:
                            self.hellos += 1
                            self.cond.notify_all()
                        self._drain(client)
                    return
                conn = self.ctx.wrap_socket(client, server_side=True)
                _log_socket("server: TLS handshake done", conn)
            buf = b""
            while True:
                while b"\r\n\r\n" not in buf:
                    chunk = conn.recv(65536)
                    if not chunk:
                        return
                    buf += chunk
                head, _, buf = buf.partition(b"\r\n\r\n")
                length = 0
                for line in head.split(b"\r\n")[1:]:
                    name, _, value = line.partition(b":")
                    if name.strip().lower() == b"content-length":
                        length = int(value)
                while len(buf) < length:
                    chunk = conn.recv(65536)
                    if not chunk:
                        return
                    buf += chunk
                body, buf = buf[:length], buf[length:]
                _log_socket(f"server: read {body!r}", conn)
                with self.cond:
                    self.requests.append(body)
                    n = len(self.requests)
                    self.cond.notify_all()
                plan = self.plan(n)
                if plan == "hang":
                    self._drain(conn)
                    return
                if plan == "late":
                    time.sleep(0.05)
                payload = json.dumps(completion(f"reply {n}")).encode()
                conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                             b"Content-Length: %d\r\n\r\n" % len(payload) + payload)
                _log_socket(f"server: sent reply {n}", conn)
        except OSError as e:  # ssl.SSLError included
            why = repr(e)
        finally:
            _log_socket(f"server: connection ended, {why}", conn)
            with self.cond:
                self.closed += 1
                self.ends.append(why)
                self.cond.notify_all()
            conn.close()
            client.close()

    def count(self, name):
        with self.cond:
            value = getattr(self, name)
            return len(value) if isinstance(value, list) else value

    def close(self):
        self.sock.close()
        import platform
        import ssl
        # pytest shows this when a test fails
        print("_RawServer connections ended:", self.ends)
        print("Socket events:", *_socket_log, sep="\n  ")
        print("On", platform.release(), ssl.OPENSSL_VERSION)


async def _until(predicate, timeout=5.0, what="condition"):
    """Poll ``predicate`` on the event loop; fail (never hang) after ``timeout``."""
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError(f"timed out after {timeout}s waiting for {what}")
        await asyncio.sleep(0.005)


@pytest.fixture
def threaded(monkeypatch, tmp_path):
    """A FastTransport whose asend always takes the threaded path (aiohttp forbidden),
    with no proxy from the environment, a trusted local CA, and the http.client
    connections it creates recorded in ``native.opened``."""
    if sys.platform == "win32":
        pytest.skip("Windows keeps the aiohttp route; the threaded route is off there")
    from praisonaiagents.llm import _fast_transport
    from ._fake_llm_transport import tls_files

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    for name in list(os.environ):
        if name.lower().endswith("_proxy"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("no_proxy", "*")
    ca, cert, key = tls_files(tmp_path)
    monkeypatch.setenv("SSL_CERT_FILE", ca)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    monkeypatch.setattr(_fast_transport, "_sync_caller_alone", lambda: True)
    native = FastTransport()
    native.tls = (cert, key)
    native.opened = []
    _log_socket_ends(monkeypatch)
    real_connection = FastTransport._connection

    def connection(parts, key, connect_timeout, sock=None):
        conn = real_connection(parts, key, connect_timeout, sock)
        native.opened.append(conn)
        _log_socket("client: connected", conn.sock)
        return conn

    async def no_aiohttp(*args, **kwargs):
        raise AssertionError("the threaded path must not use aiohttp")

    monkeypatch.setattr(native, "_connection", connection)
    monkeypatch.setattr(native, "_asend_aiohttp", no_aiohttp)
    yield native
    native.close()


def _no_proxy_env(monkeypatch):
    for name in list(os.environ):
        if name.lower().endswith("_proxy"):
            monkeypatch.delenv(name)


async def _cancel_hung_request(native, server, url, timeout=(5, 4), body=b'{"n": 1}'):
    """Start a threaded request the server reads but never answers, cancel it, and
    return how long the cancel took to come back."""
    before = server.count("requests")
    task = asyncio.create_task(native.asend("POST", url, {"Content-Type": "application/json"}, body, timeout))
    await _until(lambda: server.count("requests") > before or task.done(), what="the request to reach the server")
    assert not task.done(), task.result()
    started = time.monotonic()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 5)
    assert task.cancelled()  # the result is never delivered
    return time.monotonic() - started


def test_sync_bridge_https_cancel_closes_tls_connection_promptly(threaded):
    native = threaded
    server = _RawServer(tls=native.tls, plan=lambda n: "hang")

    async def run():
        elapsed = await _cancel_hung_request(native, server, server.url)
        assert elapsed < 2
        await _until(lambda: server.count("closed") >= 1, 2, "the server to see the TLS connection closed")
        await _until(lambda: native.opened and native.opened[0].sock is None, 2, "the client to close its socket")
        return time.monotonic()

    try:
        asyncio.run(run())
        assert server.count("requests") == 1 and server.count("connections") == 1
        assert native._idle == {}  # a cancelled connection is never pooled
    finally:
        server.close()


def test_sync_bridge_cancel_during_tls_handshake_returns_and_closes(threaded, monkeypatch):
    native = threaded
    server = _RawServer(tls=native.tls, handshake=False)
    connected = []
    real_connect = native._connect_on_loop

    async def connect_on_loop(*args):
        sock = await real_connect(*args)
        connected.append(sock)
        return sock

    monkeypatch.setattr(native, "_connect_on_loop", connect_on_loop)
    connect_timeout = 10.0  # long, so only the cancel can end the handshake in time

    async def run():
        task = asyncio.create_task(native.asend("POST", server.url, {}, b"{}", (connect_timeout, 4)))
        await _until(lambda: server.count("hellos") >= 1 or task.done(), what="the ClientHello")
        assert not task.done(), task.result()
        started = time.monotonic()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)
        assert time.monotonic() - started < 1
        # The cancel shuts the connection down, so the blocking handshake in the worker ends at once.
        await _until(lambda: server.count("closed") >= 1, 2, "the server to see the socket closed")

    try:
        asyncio.run(run())
        assert len(connected) == 1 and connected[0].fileno() == -1
        assert native.opened == [] and native._idle == {}
        assert server.count("connections") == 1
    finally:
        server.close()


def test_sync_bridge_hostname_base_url_uses_the_threaded_path(threaded):
    native = threaded
    server = _RawServer(tls=native.tls)
    url = f"https://localhost:{server.port}/v1/chat/completions"
    try:
        status, headers, body = asyncio.run(native.asend("POST", url, {}, b'{"n": 1}', (5, 5)))
        assert status == 200 and json.loads(body)["choices"][0]["message"]["content"] == "reply 1"
        assert len(native.opened) == 1 and native.opened[0].host == "localhost"
        assert server.count("requests") == 1
    finally:
        server.close()


def test_sync_bridge_https_through_connect_proxy(threaded, monkeypatch):
    from ._fake_llm_transport import LocalProxy
    native = threaded
    server = _RawServer(tls=native.tls, plan=lambda n: "hang" if n == 2 else "reply")
    proxy = LocalProxy()
    _no_proxy_env(monkeypatch)
    monkeypatch.setenv("HTTPS_PROXY", proxy.url)
    addresses = []

    async def run():
        loop = asyncio.get_running_loop()
        real_sock_connect = loop.sock_connect

        async def sock_connect(sock, address):
            addresses.append(address[:2])
            return await real_sock_connect(sock, address)

        monkeypatch.setattr(loop, "sock_connect", sock_connect)
        status, _, body = await native.asend("POST", server.url, {}, b'{"n": 1}', (5, 5))
        assert status == 200 and b"reply 1" in body
        native.close()  # the next call opens a new tunnel
        elapsed = await _cancel_hung_request(native, server, server.url, body=b'{"n": 2}')
        assert elapsed < 2
        await _until(lambda: server.count("closed") >= 2, 2, "the target to see the tunnel closed")
        await _until(lambda: native.opened[-1].sock is None, 2, "the client to close the tunnel")

    try:
        assert native.env_reason(server.url) is None
        asyncio.run(run())
        proxy_port = int(proxy.url.rsplit(":", 1)[1])
        assert addresses == [("127.0.0.1", proxy_port)] * 2  # connected to the proxy, not the target
        assert [(m, t) for m, t, _ in proxy.seen] == [("CONNECT", f"127.0.0.1:{server.port}")] * 2
        assert server.requests == [b'{"n": 1}', b'{"n": 2}']
    finally:
        proxy.close()
        server.close()


@pytest.mark.parametrize("source", ["connected", "pooled"])
def test_sync_bridge_cancel_before_worker_starts_closes_the_socket(threaded, monkeypatch, source):
    from praisonaiagents.llm import _fast_transport
    native = threaded
    server = _RawServer()
    url = server.url + "/chat/completions"
    if source == "pooled":
        assert native.send("POST", url, {}, b'{"n": 0}', (5, 5))[0] == 200
        assert sum(map(len, native._idle.values())) == 1
    handed = []

    async def never_runs(func, *args):
        handed.append(args)
        await asyncio.get_running_loop().create_future()

    monkeypatch.setattr(_fast_transport.asyncio, "to_thread", never_runs)

    async def run():
        task = asyncio.create_task(native.asend("POST", url, {}, b'{"n": 1}', (5, 5)))
        await _until(lambda: handed, what="the work to be handed to the thread")
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)

    try:
        asyncio.run(run())
        *_, inflight, conn, sock, _deadline = handed[0]
        if source == "pooled":
            assert sock is None and conn is not None and conn.sock is None
        else:
            assert conn is None and sock is not None and sock.fileno() == -1
        assert sum(map(len, native._idle.values())) == 0
        assert server.count("requests") == (1 if source == "pooled" else 0)
        assert asyncio.run(_wait_closed(server, 1)) is None
    finally:
        server.close()


async def _wait_closed(server, n):
    await _until(lambda: server.count("closed") >= n, 2, "the server to see the connection closed")


def test_a_shut_down_socket_is_named_in_the_socket_events(threaded, capsys):
    """The events have to name who shut a socket down: that is what a failure in CI is read for."""
    server = _RawServer(tls=threaded.tls)

    def shuts_it(sock):
        sock.shutdown(socket.SHUT_RDWR)

    try:
        with socket.create_connection(("127.0.0.1", server.port)) as sock:
            port = sock.getsockname()[1]
            shuts_it(sock)
    finally:
        server.close()
    line = next(x for x in capsys.readouterr().out.splitlines() if "shutdown(" in x)
    assert f"port {port}->{server.port}" in line and "[MainThread]" in line
    assert f"test_fast_llm_path.py:{shuts_it.__code__.co_firstlineno + 1}" in line


def test_sync_bridge_call_after_cancel_works_and_nothing_is_resent(threaded):
    native = threaded
    server = _RawServer(tls=native.tls, plan=lambda n: "hang" if n == 1 else "reply")
    url = server.url + "/chat/completions"

    async def run():
        await _cancel_hung_request(native, server, url, body=b'{"n": 1}')
        await _wait_closed(server, 1)
        results = []
        for n in (2, 3):
            status, _, body = await native.asend("POST", url, {}, b'{"n": %d}' % n, (5, 5))
            results.append((status, json.loads(body)["choices"][0]["message"]["content"]))
        await asyncio.sleep(0.2)  # a stray redial/resend of request 1 would show up here
        return results

    try:
        assert asyncio.run(run()) == [(200, "reply 2"), (200, "reply 3")]
        assert server.requests == [b'{"n": 1}', b'{"n": 2}', b'{"n": 3}']
        assert server.count("connections") == 2  # the cancelled one, then one reused for 2 and 3
    finally:
        server.close()


def test_sync_bridge_a_cancelled_call_leaves_no_error_for_the_next_one_on_its_thread(threaded):
    """The worker thread of a cancelled call serves later calls, also on pooled connections."""
    from concurrent.futures import ThreadPoolExecutor
    native = threaded
    server = _RawServer(tls=native.tls, plan=lambda n: "hang" if n % 2 == 0 else "late")
    url = server.url + "/chat/completions"
    pooled = f"https://localhost:{server.port}/v1/chat/completions"  # a connection of its own
    last = 21  # whether a cancelled read ends in an error or in an end of file is a race: try ten

    async def run():
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(1))
        for n in range(1, last + 1):
            if n % 2 == 0:
                await _cancel_hung_request(native, server, url, body=b'{"n": %d}' % n)
            else:
                assert (await native.asend("POST", pooled, {}, b'{"n": %d}' % n, (5, 5)))[0] == 200

    try:
        asyncio.run(run())
        assert server.requests == [b'{"n": %d}' % n for n in range(1, last + 1)]
        assert server.count("connections") == 1 + last // 2  # every good call used the same one
    finally:
        server.close()


def test_sync_bridge_cancel_after_the_response_arrived_never_pools_the_connection(threaded, monkeypatch):
    """A cancel racing the end of the exchange: the reply was read, but the caller is gone,
    so the (shut down) connection is closed instead of going back to the pool."""
    import threading
    native = threaded
    server = _RawServer(tls=native.tls)
    url = server.url + "/chat/completions"
    read, release = threading.Event(), threading.Event()
    real_exchange = FastTransport._exchange

    def exchange(*args):
        out = real_exchange(*args)
        if not read.is_set():
            read.set()
            release.wait(5)
        return out

    monkeypatch.setattr(native, "_exchange", exchange)

    async def run():
        task = asyncio.create_task(native.asend("POST", url, {}, b'{"n": 1}', (5, 5)))
        try:
            await _until(lambda: read.is_set() or task.done(), what="the reply to be read")
            assert not task.done(), task.result()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 5)
        finally:
            release.set()
        await _until(lambda: native.opened[0].sock is None, 2, "the client to close the connection")
        await _wait_closed(server, 1)
        assert sum(map(len, native._idle.values())) == 0
        status, _, body = await native.asend("POST", url, {}, b'{"n": 2}', (5, 5))
        assert status == 200 and b"reply 2" in body

    try:
        asyncio.run(run())
        assert server.requests == [b'{"n": 1}', b'{"n": 2}']
        assert server.count("connections") == 2
    finally:
        server.close()


def test_sync_bridge_pool_is_shared_with_sync_send(threaded):
    from urllib.parse import urlsplit
    native = threaded
    server = _RawServer(tls=native.tls)
    url = server.url + "/chat/completions"

    async def run():
        for n in (1, 2):
            assert (await native.asend("POST", url, {}, b'{"n": %d}' % n, (5, 5)))[0] == 200
        return list(native._idle)

    try:
        keys = asyncio.run(run())
        assert keys == [native._route_key(urlsplit(url))]
        assert native.send("POST", url, {}, b'{"n": 3}', (5, 5))[0] == 200
        assert server.count("requests") == 3
        assert server.count("connections") == 1 and len(native.opened) == 1
    finally:
        server.close()


def test_sync_bridge_works_out_the_route_once_per_request(threaded, monkeypatch):
    """The worker uses the route its socket was connected for instead of working it out again."""
    native = threaded
    server = _RawServer()
    routes, real = [], native._route_key

    def route_key(parts):
        routes.append(real(parts))
        return routes[-1]

    monkeypatch.setattr(native, "_route_key", route_key)

    async def run():
        for n in (1, 2):  # a new connection, then a pooled one
            assert (await native.asend("POST", server.url, {}, b'{"n": %d}' % n, (5, 5)))[0] == 200
            assert len(routes) == n

    try:
        asyncio.run(run())
        assert server.count("connections") == 1
    finally:
        server.close()


def test_sync_bridge_connect_errors_map_to_transport_kinds(threaded, monkeypatch):
    from praisonaiagents.llm.protocols import LLMTransportError
    native = threaded
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()

    with pytest.raises(LLMTransportError) as refused:
        asyncio.run(native.asend("POST", f"http://127.0.0.1:{port}/v1", {}, b"{}", (5, 5)))
    assert refused.value.kind == "connect"

    sockets = []

    async def timed_out():
        loop = asyncio.get_running_loop()

        async def never_connects(sock, address):
            sockets.append(sock)
            await loop.create_future()

        monkeypatch.setattr(loop, "sock_connect", never_connects)
        started = time.monotonic()
        try:
            await native.asend("POST", "https://127.0.0.1:9/v1", {}, b"{}", (0.2, 5))
        finally:
            assert time.monotonic() - started < 2

    with pytest.raises(LLMTransportError) as slow:
        asyncio.run(timed_out())
    assert slow.value.kind == "connect_timeout"
    assert len(sockets) == 1 and sockets[0].fileno() == -1

    async def unresolvable():
        async def getaddrinfo(*args, **kwargs):
            raise socket.gaierror(socket.EAI_NONAME, "Name or service not known")
        monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", getaddrinfo)
        await native.asend("POST", "https://no-such-host.invalid/v1", {}, b"{}", (5, 5))

    with pytest.raises(LLMTransportError) as unknown:
        asyncio.run(unresolvable())
    assert unknown.value.kind == "connect"
    assert native.opened == []

    async def slow_dns():
        async def getaddrinfo(*args, **kwargs):
            await asyncio.get_running_loop().create_future()  # never resolves
        monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", getaddrinfo)
        started = time.monotonic()
        try:
            await native.asend("POST", "https://slow-dns.invalid/v1", {}, b"{}", (0.2, 5))
        finally:
            assert time.monotonic() - started < 2

    with pytest.raises(LLMTransportError) as stalled:
        asyncio.run(slow_dns())
    assert stalled.value.kind == "connect_timeout"
    assert native.opened == []


@pytest.mark.parametrize("failures,refused,unreachable", [
    (["ECONNREFUSED"], True, False),
    (["ECONNREFUSED", "ECONNREFUSED"], True, False),  # localhost: IPv6 and IPv4
    (["ENETUNREACH", "ECONNREFUSED"], False, False),  # another address may come back: keep retrying
    (["ECONNREFUSED", "ENETUNREACH"], False, False),
    (["ENETUNREACH", "ENETUNREACH"], False, True),
], ids=lambda v: "+".join(v) if isinstance(v, list) else None)
def test_sync_bridge_connect_error_keeps_what_each_address_answered(threaded, failures, refused, unreachable):
    """The retry rules read the original errors, so none may be reduced to its text."""
    import errno
    from praisonaiagents.llm.error_classifier import _is_connection_refused, _is_unreachable
    from praisonaiagents.llm.protocols import LLMTransportError
    pending = [OSError(getattr(errno, name), f"Connect call failed ({i})") for i, name in enumerate(failures)]

    async def run():
        loop = asyncio.get_running_loop()

        async def getaddrinfo(*args, **kwargs):
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (f"127.0.0.{i + 1}", 9)) for i in range(len(failures))]

        async def sock_connect(sock, address):
            raise pending.pop(0)

        loop.getaddrinfo, loop.sock_connect = getaddrinfo, sock_connect
        await threaded.asend("POST", "http://several.invalid/v1", {}, b"{}", (5, 5))

    with pytest.raises(LLMTransportError) as caught:
        asyncio.run(run())
    assert caught.value.kind == "connect" and not pending
    assert _is_connection_refused(caught.value) is refused
    assert _is_unreachable(caught.value) is unreachable


def test_connection_error_group_on_python310_does_not_need_a_backport(monkeypatch):
    import errno

    from praisonaiagents.llm import _fast_transport
    from praisonaiagents.llm.error_classifier import _is_connection_refused, _is_unreachable
    from praisonaiagents.llm.protocols import LLMTransportError

    monkeypatch.setattr(_fast_transport, "sys", types.SimpleNamespace(version_info=(3, 10)))
    refused = OSError(errno.ECONNREFUSED, "refused")
    unreachable = OSError(errno.ENETUNREACH, "unreachable")

    all_refused = _fast_transport._exception_group([refused, refused])
    mixed = _fast_transport._exception_group([refused, unreachable])
    all_unreachable = _fast_transport._exception_group([unreachable, unreachable])

    assert isinstance(mixed, LLMTransportError)
    assert mixed.exceptions == (refused, unreachable)
    assert _is_connection_refused(all_refused)
    assert not _is_connection_refused(mixed)
    assert not _is_unreachable(mixed)
    assert _is_unreachable(all_unreachable)


@pytest.mark.parametrize("connect_timeout", [1.0, 0.2])
def test_sync_bridge_a_stalled_first_address_leaves_time_for_the_next(threaded, monkeypatch, connect_timeout):
    """Like happy eyeballs: an address that never answers can't use up the whole connect timeout,
    even when that timeout is shorter than the usual stagger between addresses."""
    native = threaded
    server = _RawServer()
    port = server.port
    stalled = []

    async def run():
        loop = asyncio.get_running_loop()
        real_connect = loop.sock_connect

        async def getaddrinfo(host, port_, **kwargs):
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.0.2.1", port_)),
                    (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port_))]

        async def sock_connect(sock, address):
            if address[0] == "192.0.2.1":  # a black hole
                stalled.append(sock)
                await loop.create_future()
            return await real_connect(sock, address)

        monkeypatch.setattr(loop, "getaddrinfo", getaddrinfo)
        monkeypatch.setattr(loop, "sock_connect", sock_connect)
        return await native.asend("POST", f"http://dual-stack.test:{port}/v1", {}, b"{}", (connect_timeout, 5))

    try:
        status, _, _ = asyncio.run(run())
        assert status == 200
        assert len(stalled) == 1 and stalled[0].fileno() == -1
    finally:
        server.close()


def test_sync_bridge_a_slow_first_address_keeps_the_whole_deadline(threaded, monkeypatch):
    """Starting the next address doesn't stop a slow first one: it may use the full timeout."""
    native = threaded
    server = _RawServer()
    port = server.port
    attempts = []

    async def run():
        loop = asyncio.get_running_loop()
        real_connect = loop.sock_connect

        async def getaddrinfo(host, port_, **kwargs):
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port_)),
                    (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.0.2.1", port_))]

        async def sock_connect(sock, address):
            attempts.append(address[0])
            if address[0] == "192.0.2.1":  # a black hole
                await loop.create_future()
            await asyncio.sleep(0.6)  # well past the stagger delay, well inside the timeout
            return await real_connect(sock, address)

        monkeypatch.setattr(loop, "getaddrinfo", getaddrinfo)
        monkeypatch.setattr(loop, "sock_connect", sock_connect)
        return await native.asend("POST", f"http://dual-stack.test:{port}/v1", {}, b"{}", (3.0, 5))

    try:
        status, _, _ = asyncio.run(run())
        assert status == 200
        assert attempts == ["127.0.0.1", "192.0.2.1"]  # the second was tried, the first still won
    finally:
        server.close()



def test_sync_bridge_interleaves_address_families(threaded, monkeypatch):
    """Dead IPv6 addresses listed first don't hold up a working IPv4 one (RFC 8305)."""
    native = threaded
    server = _RawServer()
    port = server.port
    attempts = []

    async def run():
        loop = asyncio.get_running_loop()
        real_connect = loop.sock_connect

        async def getaddrinfo(host, port_, **kwargs):
            v6 = [(socket.AF_INET6, socket.SOCK_STREAM, 6, "", (f"2001:db8::{n}", port_, 0, 0)) for n in (1, 2, 3)]
            return v6 + [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port_))]

        async def sock_connect(sock, address):
            attempts.append(address[0])
            if address[0] != "127.0.0.1":
                await loop.create_future()  # a black hole
            return await real_connect(sock, address)

        real_socket = socket.socket

        def any_family_socket(family=socket.AF_INET, kind=socket.SOCK_STREAM, proto=0, *args, **kwargs):
            # runners without IPv6 can't make AF_INET6 sockets; the black hole never uses them
            return real_socket(socket.AF_INET if family == socket.AF_INET6 else family, kind, proto, *args, **kwargs)

        monkeypatch.setattr(loop, "getaddrinfo", getaddrinfo)
        monkeypatch.setattr(loop, "sock_connect", sock_connect)
        monkeypatch.setattr(socket, "socket", any_family_socket)
        return await native.asend("POST", f"http://dual-stack.test:{port}/v1", {}, b"{}", (5.0, 5))

    try:
        status, _, _ = asyncio.run(run())
        assert status == 200
        assert attempts == ["2001:db8::1", "127.0.0.1"]
    finally:
        server.close()

def test_sync_bridge_tls_handshake_shares_the_connect_deadline(threaded):
    """A server that accepts TCP but never answers TLS can't stretch the connect timeout."""
    from praisonaiagents.llm.protocols import LLMTransportError
    native = threaded
    server = _RawServer(tls=native.tls, handshake=False)
    try:
        started = time.monotonic()
        with pytest.raises(LLMTransportError) as info:
            asyncio.run(native.asend("POST", server.url, {}, b"{}", (0.5, 30)))
        assert time.monotonic() - started < 2
        assert info.value.kind in ("connect_timeout", "connect")
    finally:
        server.close()


@pytest.mark.skipif(sys.version_info < (3, 11), reason="run_coroutine_on_thread_loop needs asyncio.Runner")
def test_sync_caller_alone_only_for_one_coroutine_on_the_thread_loop():
    import threading
    from praisonaiagents.utils import async_bridge

    async def alone():
        return async_bridge._sync_caller_alone()

    async def with_company():
        other = asyncio.create_task(asyncio.sleep(10))
        try:
            return async_bridge._sync_caller_alone()
        finally:
            other.cancel()

    out = {}

    def on_fresh_thread():  # the runner is thread-local: keep it off pytest's main thread
        try:
            out["asyncio.run"] = asyncio.run(alone())
            out["alone"] = async_bridge.run_coroutine_on_thread_loop(alone(), timeout=None)
            out["company"] = async_bridge.run_coroutine_on_thread_loop(with_company(), timeout=None)
            out["alone again"] = async_bridge.run_coroutine_on_thread_loop(alone(), timeout=None)
            out["outside a loop"] = async_bridge._sync_caller_alone()
        except BaseException as e:  # noqa: BLE001 - reported below
            out["error"] = e
        finally:
            runner = getattr(async_bridge._thread_loop, "runner", None)
            if runner is not None:
                runner.close()

    worker = threading.Thread(target=on_fresh_thread, daemon=True)
    worker.start()
    worker.join(10)
    assert not worker.is_alive()
    assert "error" not in out, out.get("error")
    assert out == {"asyncio.run": False, "alone": True, "company": False, "alone again": True,
                   "outside a loop": False}
    assert asyncio.run(alone()) is False  # pytest's own thread has no such runner


def test_sync_bridge_maps_a_malformed_proxy_reply_like_aiohttp(threaded, monkeypatch):
    """A proxy that answers CONNECT with garbage is a "protocol" error, and the socket is closed."""
    import threading
    from contextlib import suppress
    from praisonaiagents.llm.protocols import LLMTransportError
    native = threaded
    proxy = socket.socket()
    proxy.bind(("127.0.0.1", 0))
    proxy.listen(4)
    port = proxy.getsockname()[1]

    def serve():
        with suppress(OSError):
            while True:
                conn, _ = proxy.accept()
                conn.recv(65536)
                conn.sendall(b"garbage\r\n\r\n")
                conn.close()

    threading.Thread(target=serve, daemon=True).start()
    _no_proxy_env(monkeypatch)
    monkeypatch.setenv("HTTPS_PROXY", f"http://127.0.0.1:{port}")
    import gc
    import warnings
    gc.collect()  # leave earlier tests' garbage out of the count
    try:
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always", ResourceWarning)
            with pytest.raises(LLMTransportError) as caught:
                asyncio.run(native.asend("POST", "https://llm.test/v1", {}, b"{}", (5, 5)))
            with pytest.raises(LLMTransportError) as caught_sync:  # plain sync send() too
                native.send("POST", "https://llm.test/v1", {}, b"{}", (5, 5))
            gc.collect()
        assert caught.value.kind == caught_sync.value.kind == "protocol"
        assert not [str(w.message) for w in seen if f":{port})" in str(w.message)]  # no socket to the proxy left open
    finally:
        proxy.close()


def test_connect_on_loop_closes_a_socket_that_connects_as_it_is_cancelled():
    """A connect that finishes in the same turn a cancel arrives must not leak its socket."""
    import gc
    import warnings

    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(64)
    port = server.getsockname()[1]
    native = FastTransport()
    key = ("http", "127.0.0.1", port, None, None)

    async def one():
        loop = asyncio.get_running_loop()
        real = loop.sock_connect
        outer = asyncio.current_task()

        async def sock_connect(sock, address):
            await real(sock, address)
            outer.cancel()

        loop.sock_connect = sock_connect
        with pytest.raises(asyncio.CancelledError):
            await native._connect_on_loop(key, time.monotonic() + 5)

    gc.collect()  # sockets left by earlier tests must not be counted
    try:
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always", ResourceWarning)
            for _ in range(10):
                asyncio.run(one())
            gc.collect()
        assert not [str(w.message) for w in seen if f"{port})" in str(w.message)]  # not what another test left open
    finally:
        native.close()
        server.close()


def test_sync_bridge_stays_on_aiohttp_on_windows(monkeypatch):
    """Until a Windows test shows a shutdown waking the worker, Windows keeps the aiohttp route."""
    from praisonaiagents.llm import _fast_transport

    monkeypatch.setattr(_fast_transport, "_sync_caller_alone", lambda: True)
    monkeypatch.setattr(_fast_transport.sys, "platform", "win32")
    native = FastTransport()
    calls = []

    async def aiohttp_route(*args, **kwargs):
        calls.append(args)
        return 200, {}, b"{}"

    async def threaded_route(*args, **kwargs):
        raise AssertionError("Windows must not take the threaded route")

    monkeypatch.setattr(native, "_asend_aiohttp", aiohttp_route)
    monkeypatch.setattr(native, "_asend_threaded_once", threaded_route)
    assert asyncio.run(native.asend("POST", "http://127.0.0.1:9/v1", {}, b"{}", (5, 5)))[0] == 200
    assert len(calls) == 1


def test_an_answer_is_freed_without_the_garbage_collector():
    """Views must not point back to their parent: a cycle per answer made many agents collect far more often."""
    import gc

    from praisonaiagents.llm._fast_views import parse_completion

    data = {"id": "x", "object": "chat.completion", "created": 1, "model": "m",
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": None,
                "tool_calls": [{"id": "c", "type": "function", "function": {"name": "f", "arguments": "{}"}}]}}]}
    gc.collect()
    was_enabled, flags, kept = gc.isenabled(), gc.get_debug(), len(gc.garbage)
    gc.disable()
    try:
        answer = parse_completion(data)
        call = answer.choices[0].message.tool_calls[0]
        assert call.function.name == "f" and answer.usage.total_tokens == 2
        call.model_dump()
        del answer, call
        gc.set_debug(gc.DEBUG_SAVEALL)  # keep what the collector had to free, to look at it
        gc.collect()
        # only the views: other threads of the test process may leave their own cycles
        assert [o for o in gc.garbage[kept:] if type(o).__module__ == parse_completion.__module__] == []
    finally:
        gc.set_debug(flags)
        del gc.garbage[kept:]
        if was_enabled:
            gc.enable()


@pytest.mark.parametrize("restore", [
    __import__("copy").deepcopy, lambda views: __import__("pickle").loads(__import__("pickle").dumps(views)),
], ids=["deepcopy", "pickle"])
def test_views_restored_together_still_see_each_others_list_edits(restore):
    from praisonaiagents.llm._fast_views import parse_completion

    answer = parse_completion({"id": "x", "object": "chat.completion", "created": 1, "model": "m", "choices": [
        {"index": 0, "finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": None,
            "tool_calls": [{"id": "c", "type": "function", "function": {"name": "f", "arguments": "{}"}}]}}]})
    answer, message = restore([answer, answer.choices[0].message])
    message.tool_calls.clear()
    assert answer.model_dump()["choices"][0]["message"]["tool_calls"] == []
