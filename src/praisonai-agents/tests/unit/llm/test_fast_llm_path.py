"""PRAISONAI_NATIVE=1 fast path: same requests, results, errors and retries as the openai SDK.

Every scenario runs twice against a local stub server: once through the SDK
(flag off) and once through FastOpenAIClient, with both the minimal test
transport and the built-in one.
"""

import asyncio
import json
import os
import signal
import time
import socket
import subprocess
import sys
import textwrap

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
        monkeypatch.setenv("PRAISONAI_NATIVE", "1")
    else:
        monkeypatch.delenv("PRAISONAI_NATIVE", raising=False)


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


# -- fallback to the SDK ------------------------------------------------------

@pytest.mark.parametrize("extra", [
    {"stream": True}, {"extra_headers": {"X-A": "1"}}, {"extra_body": {"a": 1}}, {"extra_query": {"a": "1"}},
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
def test_sdk_only_environment_goes_to_the_sdk(monkeypatch, transport, env):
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


@pytest.mark.skipif(sys.version_info < (3, 11), reason="no asyncio.Runner: the sync bridge runs a worker thread")
def test_sync_callers_skip_the_async_stack_unless_calls_overlap(monkeypatch, transport):
    """A sync agent.start() runs the async path on the thread's own loop: one call alone
    there runs send() in a thread (no aiohttp import) and leaves the loop free."""
    import contextvars
    import threading
    from praisonaiagents.utils.async_bridge import run_coroutine_on_thread_loop

    trace = contextvars.ContextVar("trace", default=None)
    release = threading.Event()
    release.set()

    class Which(FakeLLMTransport):
        send_in_thread = True

        def __init__(self):
            super().__init__()
            self.used = []
            self.threads = []

        def send(self, *args):
            self.used.append(("send", threading.current_thread().name, trace.get()))
            self.threads.append(threading.current_thread())
            release.wait(10)
            return FakeLLMTransport.send(self, *args)

        async def asend(self, *args):
            self.used.append(("asend", None, trace.get()))
            return await asyncio.to_thread(FakeLLMTransport.send, self, *args)

    _set_mode(monkeypatch, True)
    monkeypatch.setattr(_fast_client, "_abandoned_sends", set())
    which = Which()
    monkeypatch.setattr(_fast_client, "_transport", which)
    server = ScriptedServer([(200, {}, completion())] * 10)
    try:
        client = OpenAIClient(base_url=server.url)

        def create():
            return client.async_client.chat.completions.create(
                model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}])

        async def traced():
            trace.set("run-42")  # the caller's context reaches send() on its thread
            return await create()

        async def overlapping():
            return await asyncio.gather(create(), create())
        # timeout=None as the sync adapter passes it (3.11's wait_for would add a second task)
        assert run_coroutine_on_thread_loop(traced(), timeout=None).choices[0].message.content == "hello"
        assert which.used == [("send", "praisonai-llm-send", "run-42")]
        run_coroutine_on_thread_loop(overlapping(), timeout=None)  # calls at once: the async stack
        assert [u[0] for u in which.used[1:]] == ["asend"] * 2
        asyncio.run(create())  # an async caller's own loop: always the async stack
        assert which.used[3][0] == "asend"
        run_coroutine_on_thread_loop(client.async_client.chat.completions.create(
            model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}], timeout=None),
            timeout=None)
        assert which.used[-1][0] == "asend"  # no timeout: a cancelled thread could live forever
        run_coroutine_on_thread_loop(client.async_client.chat.completions.create(
            model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}], timeout=30.0),
            timeout=None)
        assert which.used[-1][0] == "send"  # a finite per-call timeout keeps the thread
        release.clear()  # the call now blocks; the loop stays free, so a deadline still fires

        async def deadline():
            async with asyncio.timeout(0.2):  # same task, so the threaded path is taken
                return await create()
        started = time.monotonic()
        with pytest.raises((asyncio.TimeoutError, TimeoutError)):
            run_coroutine_on_thread_loop(deadline(), timeout=None)
        # send() is still blocked on the event, so only a free loop could have raised this
        assert not release.is_set() and time.monotonic() - started < 9
        assert which.used[-1][0] == "send"
        # while that abandoned send still runs, new calls take the async path
        assert _fast_client._abandoned_sends
        run_coroutine_on_thread_loop(create(), timeout=None)  # the throttle is the only reason
        assert which.used[-1][0] == "asend"
        release.set()
        for thread in which.threads:
            thread.join(5)
        assert not _fast_client._abandoned_sends
        run_coroutine_on_thread_loop(create(), timeout=None)
        assert which.used[-1][0] == "send"
        del Which.send_in_thread  # a transport that doesn't say so is never sent from a thread
        run_coroutine_on_thread_loop(create(), timeout=None)
        assert which.used[-1][0] == "asend"
    finally:
        release.set()
        for thread in which.threads:
            thread.join(5)
        server.close()


@pytest.mark.skipif(sys.version_info < (3, 11), reason="no asyncio.Runner: the sync bridge runs a worker thread")
def test_sync_caller_alone_only_for_the_bridge_loop_with_one_task():
    from praisonaiagents.utils.async_bridge import _sync_caller_alone, run_coroutine_on_thread_loop

    async def alone():
        return _sync_caller_alone()

    async def with_background_task():
        task = asyncio.ensure_future(asyncio.sleep(1))
        try:
            return _sync_caller_alone()
        finally:
            task.cancel()

    assert run_coroutine_on_thread_loop(alone(), timeout=None) is True
    assert run_coroutine_on_thread_loop(with_background_task(), timeout=None) is False
    assert asyncio.run(alone()) is False  # an async caller's own loop
    assert _sync_caller_alone() is False  # no running loop


def test_cancel_after_the_send_finished_leaves_nothing_abandoned(monkeypatch):
    """A cancel that lands after the thread finished but before its result is delivered
    must not mark the call abandoned, or the fast path would stay off for good."""
    import threading
    monkeypatch.setattr(_fast_client, "_abandoned_sends", set())
    ran = []

    def fn():
        ran.append(threading.current_thread())
        return "ok"

    async def main():
        task = asyncio.ensure_future(_fast_client._in_thread(fn))
        await asyncio.sleep(0)  # the task now awaits its future; the thread starts
        deadline = time.monotonic() + 5
        while not ran and time.monotonic() < deadline:
            time.sleep(0.001)  # block the loop: the result can't be delivered yet
        ran[0].join(5)  # the thread is done and its settle callback is queued
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(main())
    assert not _fast_client._abandoned_sends


@pytest.mark.skipif(sys.version_info < (3, 11), reason="no asyncio.Runner: the sync bridge runs a worker thread")
def test_threaded_send_raising_stopiteration_still_settles(monkeypatch, transport):
    """A future refuses StopIteration; the caller must get an error, not hang."""
    from praisonaiagents.utils.async_bridge import run_coroutine_on_thread_loop

    class Stops(FakeLLMTransport):
        send_in_thread = True

        def send(self, *args):
            raise StopIteration("boom")

    _set_mode(monkeypatch, True)
    monkeypatch.setattr(_fast_client, "_abandoned_sends", set())
    monkeypatch.setattr(_fast_client, "_transport", Stops())
    server = ScriptedServer([])
    try:
        client = OpenAIClient(base_url=server.url)
        coro = client.async_client.chat.completions.create(
            model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}])
        started = time.monotonic()
        with pytest.raises(Exception) as info:
            run_coroutine_on_thread_loop(coro, timeout=None)
        assert time.monotonic() - started < 8
        chain = [info.value, info.value.__cause__, info.value.__context__]
        assert any("StopIteration" in repr(err) for err in chain)
    finally:
        server.close()


def test_threaded_send_falls_back_to_asend_when_no_thread_can_start(monkeypatch, transport):
    """Thread exhaustion is not a request error: nothing was sent, so asend() serves the call."""
    import types
    from praisonaiagents.utils.async_bridge import run_coroutine_on_thread_loop

    class Threaded(FakeLLMTransport):
        send_in_thread = True

        def __init__(self):
            super().__init__()
            self.async_calls = 0

        async def asend(self, *args):
            self.async_calls += 1
            return await super().asend(*args)

    class NoThread:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            raise RuntimeError("can't start new thread")

    fake = Threaded()
    _set_mode(monkeypatch, True)
    monkeypatch.setattr(_fast_client, "_abandoned_sends", set())
    monkeypatch.setattr(_fast_client, "_transport", fake)
    monkeypatch.setattr(_fast_client, "threading",
                        types.SimpleNamespace(**{**vars(_fast_client.threading), "Thread": NoThread}))
    server = ScriptedServer([(200, {}, completion())])
    try:
        client = OpenAIClient(base_url=server.url)
        coro = client.async_client.chat.completions.create(
            model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}])
        result = run_coroutine_on_thread_loop(coro, timeout=None)
        assert result.choices[0].message.content
        assert fake.async_calls == 1 and len(fake.calls) == 1  # one request, by asend()
        assert not _fast_client._abandoned_sends
    finally:
        server.close()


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
    # aiohttp is the built-in transport's async client; a sync call on 3.11+ never needs it
    aiohttp = "built-in" in register and ("asyncio" in run or sys.version_info < (3, 11))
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
    from openai.types.chat import ChatCompletion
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
    assert checked == set(_FIELDS)
    from praisonaiagents.llm._fast_views import _NATIVE_DUMP
    for kind in _NATIVE_DUMP:  # dumps built without the SDK need every version's fields, in its order
        assert kind not in _LATER and all(_CHILD[k] in _NATIVE_DUMP for k in _CHILD if k[0] == kind), kind
    from openai._constants import DEFAULT_MAX_RETRIES, DEFAULT_TIMEOUT
    assert DEFAULT_MAX_RETRIES == _fast_client._SDK_DEFAULT_MAX_RETRIES
    assert (DEFAULT_TIMEOUT.connect, DEFAULT_TIMEOUT.read) == _fast_client._SDK_DEFAULT_TIMEOUT


def test_private_sdk_symbols_used_still_exist():
    import importlib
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
    for module, cls, attr in _fast_client._PATCH_POINTS:  # the patch check looks at real functions
        if module.startswith("openai"):
            assert inspect.isfunction(getattr(getattr(importlib.import_module(module), cls), attr)), (cls, attr)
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
def test_unsupported_client_options_go_to_the_sdk(monkeypatch, transport, option, value):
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
    import functools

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


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_forked_child_starts_with_no_abandoned_sends(monkeypatch):
    """A child forked while a send is abandoned must not inherit the throttle."""
    monkeypatch.setattr(_fast_client, "_abandoned_sends", {object()})
    monkeypatch.setattr(_fast_client, "_abandoned_lock", _fast_client._abandoned_lock)
    from praisonaiagents.llm._fast_transport import FastTransport
    held = FastTransport()
    held._lock.acquire()  # as if a parent thread held the pool lock at fork time
    import warnings
    with warnings.catch_warnings():  # 3.12+ warns when forking with threads alive
        warnings.simplefilter("ignore", DeprecationWarning)
        pid = os.fork()
    if pid == 0:  # child: must never return into pytest
        code = 1
        try:
            signal.alarm(10)  # a stuck child dies instead of hanging the parent's waitpid
            ok = not _fast_client._abandoned_sends and held._lock.acquire(timeout=1)
            code = 0 if ok else 1
        finally:
            os._exit(code)
    _, status = os.waitpid(pid, 0)
    assert os.waitstatus_to_exitcode(status) == 0
