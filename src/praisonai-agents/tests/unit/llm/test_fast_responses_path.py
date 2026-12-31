"""PRAISONAI_NATIVE=1 on the Responses API: same requests, results, history, usage and errors as the SDK.

With only ``OPENAI_API_KEY`` set, OpenAI models go to ``https://api.openai.com/v1/responses``.
The ``stock`` tests keep that routing untouched: a local CONNECT proxy leads api.openai.com to a
local TLS server, which both the SDK and the built-in transport reach through ``HTTPS_PROXY`` and
``SSL_CERT_FILE``. The other tests call ``responses.create`` on a plain local URL.
"""

import asyncio
import copy
import json
import os
import pickle
import re
import subprocess
import sys
import textwrap

import pytest

from praisonaiagents.llm import _fast_client, _fast_views, openai_client
from praisonaiagents.llm._fast_transport import FastTransport
from praisonaiagents.llm.openai_client import OpenAIClient

from ._fake_llm_transport import LocalProxy, ScriptedServer, completion, recording, tls_files
from .test_fast_llm_path import _both, _same_error, _set_mode, transport  # noqa: F401 - fixture

MODEL = "gpt-4o-mini"
WEATHER = {"type": "function", "name": "get_weather", "description": "Weather for a city.", "strict": False,
           "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}


def text_part(text="hello", **extra):
    return {"type": "output_text", "text": text, "annotations": [], "logprobs": [], **extra}


def message(*parts, id="msg_1", status="completed"):
    return {"id": id, "type": "message", "status": status, "role": "assistant", "content": list(parts)}


def call(call_id="call_1", args='{"city": "Paris"}'):
    return {"id": "fc_" + call_id, "type": "function_call", "status": "completed", "call_id": call_id,
            "name": "get_weather", "arguments": args}


REASONING = {"id": "rs_1", "type": "reasoning", "summary": [{"type": "summary_text", "text": "thinking"}]}
SEARCH = {"id": "ws_1", "type": "web_search_call", "status": "completed",
          "action": {"type": "search", "query": "weather", "queries": ["weather"]}}
CITATION = {"type": "url_citation", "start_index": 0, "end_index": 5, "url": "https://example.com", "title": "T"}


def response(*output, **extra):
    """A Responses API answer as api.openai.com sends it."""
    return {
        "id": "resp_1", "object": "response", "created_at": 1700000000, "status": "completed", "background": False,
        "error": None, "incomplete_details": None, "instructions": "Be brief.", "max_output_tokens": None,
        "max_tool_calls": None, "model": "gpt-4o-mini-2024-07-18", "output": list(output),
        "parallel_tool_calls": True, "previous_response_id": None, "prompt_cache_key": None,
        "reasoning": {"effort": None, "summary": None}, "safety_identifier": None, "service_tier": "default",
        "store": True, "temperature": 1, "text": {"format": {"type": "text"}, "verbosity": "medium"},
        "tool_choice": "auto", "tools": [WEATHER], "top_logprobs": 0, "top_p": 1.0, "truncation": "disabled",
        "usage": {"input_tokens": 11, "input_tokens_details": {"cached_tokens": 3, "cache_write_tokens": 0}, "output_tokens": 7,
                  "output_tokens_details": {"reasoning_tokens": 2}, "total_tokens": 18},
        "user": None, "metadata": {"team": "a"}, **extra}


ANSWERS = {
    "text": response(message(text_part("Sunny."))),
    "several items": response(REASONING, message(text_part("Sun"), text_part("ny"), id="m1"),
                              message(text_part(" today."), id="m2")),
    "refusal": response(message({"type": "refusal", "refusal": "I can't help with that."})),
    "text and refusal": response(message(text_part("Well. "), {"type": "refusal", "refusal": "No."})),
    "out of tokens": response(message(text_part("Sun"), status="incomplete"), status="incomplete",
                              incomplete_details={"reason": "max_output_tokens"}),
    "content filter": response(status="incomplete", incomplete_details={"reason": "content_filter"}),
    "reasoning only": response(REASONING),
    "encrypted reasoning": response({**REASONING, "encrypted_content": "gAAA", "status": None},
                                    message(text_part("ok"))),
    "citations": response(SEARCH, message(text_part("Sunny", annotations=[CITATION]))),
    "no usage": response(message(text_part("ok")), usage=None),
    "large usage": response(message(text_part("ok")), usage={
        "input_tokens": 120000, "output_tokens": 9000, "total_tokens": 129000,
        "input_tokens_details": {"cached_tokens": 100000, "cache_write_tokens": 5},
        "output_tokens_details": {"reasoning_tokens": 8000}}),
    "failed": response(status="failed", error={"code": "server_error", "message": "The model failed."}),
    "empty": response(),
    "new item type": response({"type": "from_the_future", "id": "x", "data": {"a": [1]}}, message(text_part("ok"))),
    "null text": response(message({"type": "output_text", "text": None, "annotations": []})),
}


# -- direct calls: the view is the SDK's Response -------------------------------------------

def _create(url, **extra):
    return OpenAIClient(base_url=url).sync_client.responses.create(model=MODEL, input="hi", **extra)


def _acreate(url, **extra):
    async def go():
        return await OpenAIClient(base_url=url).async_client.responses.create(model=MODEL, input="hi", **extra)
    return asyncio.run(go())


def _read(obj, name):
    """``(value, None)`` or ``(None, error type)``: output_text itself fails on some odd answers."""
    try:
        return getattr(obj, name), None
    except Exception as e:  # noqa: BLE001 - compared
        return None, type(e)


def _same_object(sdk, fast, path="response"):
    """Every declared and extra field, all the way down."""
    import pydantic
    if isinstance(sdk, pydantic.BaseModel):
        names = [*type(sdk).model_fields, *(sdk.model_extra or {})]
        for name in [*names, "no_such_field", *(["output_text"] if path == "response" else [])]:
            (a, a_error), (b, b_error) = _read(sdk, name), _read(fast, name)
            assert a_error is b_error, f"{path}.{name}"
            _same_object(a, b, f"{path}.{name}")
        assert str(sdk) == str(fast) and sdk.model_dump() == fast.model_dump() and fast == sdk, path
        assert sdk.model_dump_json() == fast.model_dump_json() and sdk.to_dict() == fast.to_dict(), path
    elif isinstance(sdk, list):
        assert len(sdk) == len(fast), path
        for i, (a, b) in enumerate(zip(sdk, fast)):
            _same_object(a, b, f"{path}[{i}]")
    else:
        assert type(sdk) is type(fast) and sdk == fast, path


@pytest.mark.parametrize("create", [_create, _acreate])
@pytest.mark.parametrize("answer", [*ANSWERS, "tool calls"])
def test_every_field_reads_as_on_the_sdk_object(monkeypatch, transport, create, answer):  # noqa: F811
    body = ANSWERS.get(answer) or response(call("call_1"), call("call_2", '{"city": "Rome"}'))
    (sdk, s1), (fast, s2) = _both(monkeypatch, transport, [(200, {}, body)], create)
    assert type(fast) is _fast_views.ResponseView
    assert s1.requests[0][0] == s2.requests[0][0] == "/v1/responses"
    assert s1.requests[0][2] == s2.requests[0][2]
    assert s1.requests[0][1]["authorization"] == s2.requests[0][1]["authorization"]
    before = pickle.loads(pickle.dumps(fast)), copy.copy(fast), copy.deepcopy(fast)
    _same_object(sdk, fast)
    _same_object(sdk, fast)  # reads change nothing
    for other in before:
        assert other == fast and str(other) == str(sdk)
        _same_object(sdk, other)


def test_payloads_are_valid_for_the_installed_sdk():
    """The payloads above are what the SDK's own types describe."""
    import openai
    from openai.types.responses import Response
    for name, body in ANSWERS.items():
        if name in ("new item type", "null text"):
            continue
        if openai.__version__.startswith("1.") and name == "citations":
            continue  # its action field is newer
        Response.model_validate(body)


@pytest.mark.parametrize("body", [
    response(output=None), response(output="x"), response("x"), response(message(), usage="x"), {}, [1], "x", 3, None,
    {k: v for k, v in response(message(text_part())).items() if k in ("id", "output")},
    response({"type": "message", "content": "plain"}), response({"id": "no type"}), response(message("x", None)),
    response({**REASONING, "content": [{"type": "reasoning_text", "text": "t"}]}),
    response({"type": "message"}), response({"type": ["odd"]}),
])
def test_unusual_answers_match_the_sdk(monkeypatch, transport, body):  # noqa: F811
    raw = json.dumps(body).encode()
    (sdk, _), (fast, _) = _both(monkeypatch, transport, [(200, {}, raw)], _create)
    if isinstance(sdk, Exception):
        assert type(sdk) is type(fast) and str(sdk) == str(fast)
    else:
        _same_object(sdk, fast)


@pytest.mark.parametrize("headers,body", [
    ({}, b"not json"), ({}, b'{"id": "resp_1", "outp'), ({}, b""), ({"content-type": "text/html"}, b"<html>busy</html>"),
    ({"content-type": "text/plain"}, json.dumps(ANSWERS["text"]).encode()),
])
def test_malformed_bodies_match_the_sdk(monkeypatch, transport, headers, body):  # noqa: F811
    (sdk, _), (fast, _) = _both(monkeypatch, transport, [(200, headers, body)], _create)
    assert repr(sdk) == repr(fast)
    assert type(sdk) is type(fast) or type(fast) is _fast_views.ResponseView


def test_edits_show_wherever_the_sdk_shows_them(monkeypatch, transport):  # noqa: F811
    body = response(REASONING, message(text_part("a"), text_part("b")))
    (sdk, _), (fast, _) = _both(monkeypatch, transport, [(200, {}, body)], _create)
    for obj in (sdk, fast):
        obj.output[1].content[0].text = "changed"
        obj.output[1].content.pop()
        obj.tools[0].name = "renamed"
        obj.tools.append(obj.tools[0])
        obj.output[0].summary[0].text = "edited"
        obj.metadata["x"] = "1"
        obj.model = "other"
    _same_object(sdk, fast)


@pytest.mark.parametrize("edit", [
    lambda r: setattr(r, "output", [r.output[1]]),
    lambda r: setattr(r.output[1], "content", [r.output[1].content[0]]),
    lambda r: (setattr(r, "output", list(r.output)), setattr(r.output[1], "content", r.output[1].content[:1])),
], ids=["output", "content", "both"])
def test_reassigned_items_read_as_on_the_sdk_object(monkeypatch, transport, edit):  # noqa: F811
    """A view put back into its own parent: building either must not need the other built."""
    body = response(REASONING, message(text_part("a"), text_part("b")))
    (sdk, _), (fast, _) = _both(monkeypatch, transport, [(200, {}, body)], _create)
    for obj in (sdk, fast):
        edit(obj)
    assert sdk.model_dump() == fast.model_dump() and fast.tools[0].name == "get_weather"
    _same_object(sdk, fast)


def test_shallow_copies_share_fields_not_read_before(monkeypatch, transport):  # noqa: F811
    body = response(REASONING, message(text_part("a", annotations=[CITATION])))
    (sdk, _), (fast, _) = _both(monkeypatch, transport, [(200, {}, body)], _create)
    for obj in (sdk, fast):
        other, item, part = copy.copy(obj), copy.copy(obj.output[0]), copy.copy(obj.output[1].content[0])
        other.tools[0].name = "renamed"
        other.metadata["x"] = "1"
        other.model = "only the copy"
        item.summary[0].text = "edited"
        part.annotations[0].title = "edited"
    assert fast.tools[0].name == sdk.tools[0].name == "renamed"
    assert fast.metadata == sdk.metadata == {"team": "a", "x": "1"}
    assert fast.output[0].summary[0].text == fast.output[1].content[0].annotations[0].title == "edited"
    _same_object(sdk, fast)


@pytest.mark.parametrize("headers", [{"x-request-id": "req_1"}, {}])
@pytest.mark.parametrize("api", ["responses", "chat", "chat as an SDK object"])
@pytest.mark.parametrize("use_async", [False, True])
def test_request_id_reads_as_on_the_sdk_object(monkeypatch, transport, use_async, api, headers):  # noqa: F811
    body = ANSWERS["text"] if api == "responses" else completion()
    if api == "chat as an SDK object":  # logprobs have no view
        body["choices"][0]["logprobs"] = {"content": [], "refusal": None}

    def run(url):
        client = OpenAIClient(base_url=url)
        client = client.async_client if use_async else client.sync_client
        if api == "responses":
            result = client.responses.create(model=MODEL, input="hi")
        else:
            result = client.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": "hi"}])

        async def wait():
            return await result
        return asyncio.run(wait()) if use_async else result
    (sdk, _), (fast, _) = _both(monkeypatch, transport, [(200, headers, body)], run)
    assert isinstance(fast, _fast_views.FastView) is (api != "chat as an SDK object")
    for obj in (sdk, fast):
        for same in (obj, copy.copy(obj), copy.deepcopy(obj), pickle.loads(pickle.dumps(obj)), obj.model_copy()):
            assert same._request_id == headers.get("x-request-id")
        assert not hasattr(obj.usage, "_request_id")  # only the answer itself has one
        assert "_request_id" not in obj.model_dump() and "request_id" not in str(obj)
    assert sdk == fast and str(sdk) == str(fast)


@pytest.mark.parametrize("read_first", [None, "base_url"])
@pytest.mark.parametrize("call", [
    lambda c: c.responses.retrieve("resp_1"), lambda c: c.responses.parse(model=MODEL, input="x"),
    lambda c: c.chat.completions.parse(model=MODEL, messages=[]), lambda c: c.chat.completions.list(),
], ids=["responses.retrieve", "responses.parse", "chat.completions.parse", "chat.completions.list"])
def test_closed_async_client_sends_nothing(monkeypatch, transport, call, read_first):  # noqa: F811
    """Closed before any SDK client existed: one built for this call would be open."""
    _set_mode(monkeypatch, True)
    server = ScriptedServer([(200, {}, ANSWERS["text"])])
    server.server.RequestHandlerClass.do_GET = server.server.RequestHandlerClass.do_POST

    async def go():
        client = OpenAIClient(base_url=server.url).async_client
        await client.close()
        if read_first:
            getattr(client, read_first)  # builds the SDK client
        with pytest.raises(RuntimeError, match="closed"):
            await call(client)
    try:
        asyncio.run(go())
    finally:
        server.close()
    assert server.requests == []


@pytest.mark.parametrize("registry,attr", [
    ("wrapt.importer", "_post_import_hooks"), ("newrelic.api.import_hook", "_import_hooks")])
def test_hook_waiting_for_the_sdk_responses_resource_is_noticed(monkeypatch, transport, registry, attr):  # noqa: F811
    """openai loads it on first use, maybe long after openai itself and Chat Completions."""
    import types
    import openai.resources.chat.completions  # noqa: F401 - loaded, as after a chat call on the SDK route
    name = "openai.resources.responses.responses"
    _set_mode(monkeypatch, True)
    server = ScriptedServer([(200, {}, ANSWERS["text"])])
    try:
        for hooks, native in (({}, 1), ({name: [print]}, 0)):
            transport.calls.clear()
            with monkeypatch.context() as patched:
                patched.delitem(sys.modules, name, raising=False)
                patched.setitem(sys.modules, registry, types.SimpleNamespace(**{attr: hooks}))
                assert not _fast_client._sdk_patched()  # Chat Completions calls are not held up by it
                assert _create(server.url).id == "resp_1"
            assert len(transport.calls) == native
    finally:
        server.close()


def test_output_items_replay_as_input(monkeypatch, transport):  # noqa: F811
    def run(url):
        client = OpenAIClient(base_url=url).sync_client
        first = client.responses.create(model=MODEL, input="hi")
        result = {"type": "function_call_output", "call_id": "call_1", "output": "sunny"}
        return client.responses.create(model=MODEL, input=[*first.output, result])
    script = [(200, {}, response(REASONING, call())), (200, {}, ANSWERS["text"])]
    (_, s1), (_, s2) = _both(monkeypatch, transport, script, run)
    assert s1.requests[1][2] == s2.requests[1][2] and len(transport.calls) == 2


@pytest.mark.parametrize("use_async", [False, True])
def test_output_items_replay_through_parse(monkeypatch, transport, use_async):  # noqa: F811
    """Methods only the SDK has take the views ``create`` returned, as they take its own objects."""
    result = {"type": "function_call_output", "call_id": "call_1", "output": "sunny"}

    def run(url):
        client = OpenAIClient(base_url=url)
        if not use_async:
            first = client.sync_client.responses.create(model=MODEL, input="hi")
            return client.sync_client.responses.parse(model=MODEL, input=[*first.output, result]).id

        async def go():
            responses = client.async_client.responses
            first = await responses.create(model=MODEL, input="hi")
            return (await responses.parse(model=MODEL, input=[*first.output, result])).id
        return asyncio.run(go())
    script = [(200, {}, response(REASONING, call())), (200, {}, ANSWERS["text"])]
    (sdk, s1), (fast, s2) = _both(monkeypatch, transport, script, run)
    assert sdk == fast == "resp_1"
    assert s1.requests[1][2] == s2.requests[1][2]


@pytest.mark.parametrize("status,headers", [
    (400, {}), (401, {}), (403, {}), (404, {}), (429, {"retry-after-ms": "5"}), (429, {"retry-after": "0.01"}),
    (500, {"retry-after-ms": "5"}), (503, {"x-should-retry": "false"}),
])
@pytest.mark.parametrize("create", [_create, _acreate])
def test_status_errors_and_retries_match_the_sdk(monkeypatch, transport, create, status, headers):  # noqa: F811
    monkeypatch.setenv("OPENAI_MAX_RETRIES", "2")
    body = {"error": {"message": f"stub {status}", "type": "server_error", "code": "c", "param": None}}
    (sdk, s1), (fast, s2) = _both(monkeypatch, transport, [(status, headers, body)], create)
    _same_error(sdk, fast)
    assert fast.request.url.path == sdk.request.url.path == "/v1/responses"
    assert len(s1.requests) == len(s2.requests) == (3 if any("after" in h for h in headers) else 1)


@pytest.mark.parametrize("extra", [
    {"extra_headers": {"X-A": "1"}}, {"extra_body": {"a": 1}}, {"extra_query": {"a": "1"}},
    {"background": True}, {"metadata": {"d": object()}}, {"temperature": float("nan")}, {"nonsense": 1},
])
def test_ineligible_calls_go_to_the_sdk(monkeypatch, transport, extra):  # noqa: F811
    _set_mode(monkeypatch, True)
    server = ScriptedServer([(200, {}, ANSWERS["text"])])
    try:
        client = OpenAIClient(base_url=server.url)
        try:
            client.sync_client.responses.create(model=MODEL, input="x", **extra)
        except Exception:  # noqa: BLE001 - only the route matters here
            pass
    finally:
        server.close()
    assert transport.calls == [] and client.sync_client._sdk_client is not None


@pytest.mark.parametrize("cls,create", [("Responses", _create), ("AsyncResponses", _acreate)])
def test_patched_responses_create_keeps_the_sdk_route(monkeypatch, transport, cls, create):  # noqa: F811
    import functools
    from openai.resources.responses import responses
    seen, original = [], getattr(responses, cls).create

    @functools.wraps(original)
    def traced(self, *args, **kwargs):
        seen.append(kwargs["model"])
        return original(self, *args, **kwargs)

    monkeypatch.setattr(getattr(responses, cls), "create", traced)
    _set_mode(monkeypatch, True)
    server = ScriptedServer([(200, {}, ANSWERS["text"])])
    try:
        assert create(server.url).output_text == "Sunny."
    finally:
        server.close()
    assert seen == [MODEL] and transport.calls == []


def test_tables_match_the_installed_sdk():
    import inspect
    from openai.resources.responses.responses import Responses
    from openai.types import responses as t
    from openai.types.responses import response as r
    fields = _fast_views._RESPONSE_FIELDS
    assert _fast_client._RESPONSES_FIELDS <= set(inspect.signature(Responses.create).parameters)
    for kind, cls in {"Response": t.Response, "ResponseError": t.ResponseError, "ResponseUsage": t.ResponseUsage,
                      "IncompleteDetails": r.IncompleteDetails}.items():
        assert set(fields[kind]) <= set(cls.model_fields), kind  # a missing one reads as None
    # each part type has only its own one of text/refusal, so the other one is an AttributeError
    assert "refusal" not in t.ResponseOutputText.model_fields and "text" not in t.ResponseOutputRefusal.model_fields
    # JSON values these fields hold are not converted by the SDK (a float field turns 1 into 1.0)
    for cls in (t.Response, t.ResponseUsage, t.ResponseOutputMessage, t.ResponseFunctionToolCall,
                t.ResponseOutputText, t.ResponseOutputRefusal, t.ResponseReasoningItem):
        for name in {n for names in fields.values() for n in names} & set(cls.model_fields):
            assert "float" not in str(cls.model_fields[name].annotation), (cls, name)
    # ResponseStreamEvent table: every child type really declares that field, and no float conversion
    event_models = _fast_views._models(t.ResponseStreamEvent)
    by_tag = {}
    for cls in event_models:
        tag = cls.model_fields["type"].annotation.__args__[0]
        by_tag[tag] = cls
        for name in set(fields["ResponseStreamEvent"]) & set(cls.model_fields):
            assert "float" not in str(cls.model_fields[name].annotation), (cls, name)
    for field_name, tags in _fast_views._EVENT_CHILD_TYPES.items():
        for tag in tags:
            if tag in by_tag:
                assert field_name in by_tag[tag].model_fields, (tag, field_name)


def test_missing_construct_type_still_reads_items(monkeypatch):
    import builtins
    real_import = builtins.__import__

    def no_construct_type(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "openai._models" and fromlist and "construct_type" in fromlist:
            raise ImportError("moved")
        return real_import(name, globals, locals, fromlist, level)
    monkeypatch.setattr(builtins, "__import__", no_construct_type)
    view = _fast_views.parse_response(copy.deepcopy(ANSWERS["several items"]))
    assert view.output[0].summary[0].text == "thinking" and view.output_text == "Sunny today."
    assert view.output[1].content[0].annotations == []


# -- the stock route: only OPENAI_API_KEY set -------------------------------------------------

class _ToServer(LocalProxy):
    """A CONNECT proxy that leads api.openai.com to ``port`` and nothing else anywhere."""

    port = None

    def _handle(self, client):
        import socket
        import threading
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = client.recv(65536)
            if not chunk:
                return client.close()
            buf += chunk
        target = buf.split(b" ", 2)[1].decode()
        self.seen.append(target)
        if target != "api.openai.com:443" or self.port is None:
            client.sendall(b"HTTP/1.1 403 Forbidden\r\ncontent-length: 0\r\n\r\n")
            return client.close()
        upstream = socket.create_connection(("127.0.0.1", self.port))
        client.sendall(b"HTTP/1.1 200 Connection established\r\n\r\n")

        def pipe(src, dst):
            try:
                while data := src.recv(65536):
                    dst.sendall(data)
            except OSError:
                pass
            for s in (src, dst):
                try:
                    s.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
        threading.Thread(target=pipe, args=(upstream, client), daemon=True).start()
        pipe(client, upstream)
        client.close()


@pytest.fixture(scope="module")
def certs(tmp_path_factory):
    return tls_files(tmp_path_factory.mktemp("tls"), "api.openai.com")


@pytest.fixture
def stock(monkeypatch, tmp_path, certs):
    """``stock(script, run)`` -> ``[(result, requests), ...]`` for flag off and on."""
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    for name in list(os.environ):
        if name.upper().startswith("OPENAI_") or name.upper() in _fast_client._SDK_ONLY_ENV:
            monkeypatch.delenv(name)
    fast_transport = recording(FastTransport)()
    monkeypatch.setattr(_fast_client, "_transport", fast_transport)
    proxy = _ToServer()
    for name, value in {"OPENAI_API_KEY": "sk-local-fake", "HTTPS_PROXY": proxy.url, "SSL_CERT_FILE": certs[0]}.items():
        monkeypatch.setenv(name, value)

    def both(script, run, native_calls=None):
        out = []
        for fast in (False, True):
            _set_mode(monkeypatch, fast)
            monkeypatch.setattr(openai_client, "_global_client", None)
            monkeypatch.setattr(openai_client, "_global_client_params", None)
            server = ScriptedServer(script, tls=certs[1:])
            proxy.port = server.server.server_address[1]
            fast_transport.calls.clear()
            try:
                result = run()
            except Exception as e:  # noqa: BLE001 - the error itself is compared
                result = e
            finally:
                server.close()
            sent = [(path, body) for path, _, body in server.requests]
            assert len(fast_transport.calls) == (len(sent) if fast else 0)
            out.append((result, sent))
        return out
    yield both
    proxy.close()


def _agent_run(use_async, tools=None, prompt="weather?", turns=1, **options):
    """One agent's outcome: answers or errors, history, usage, stop reason and what the hook saw."""
    def run():
        import warnings
        from praisonaiagents import Agent
        from praisonaiagents.config.feature_configs import HooksConfig
        from praisonaiagents.hooks import HookEvent, HookRegistry
        seen, answers, registry = [], [], HookRegistry()
        registry.register_function(HookEvent.AFTER_LLM, lambda event: seen.append(str(event.response)))
        agent = Agent(name="A", instructions="Be brief.", tools=tools or [], output="silent",
                      hooks=HooksConfig(registry=registry), **{"llm": MODEL, **options})
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for _ in range(turns):
                try:
                    answers.append(asyncio.run(agent.astart(prompt)) if use_async else agent.start(prompt))
                except Exception as e:  # noqa: BLE001 - compared below
                    answers.append((type(e), str(e)))
        metrics = agent._openai_client.last_token_metrics
        error = getattr(agent, "_last_error", None)
        return {"answers": answers, "history": agent.chat_history, "stop": getattr(agent, "last_stop_reason", None),
                "error": (type(error), str(error)), "metrics": metrics and dict(vars(metrics)),
                "hook": [re.sub(r"created=\d+", "", s) for s in seen],
                "warnings": sorted({str(w.message) for w in caught  # unclosed sockets: garbage-collection timing
                                    if not issubclass(w.category, (DeprecationWarning, ResourceWarning))})}
    return run


def _same_run(a, b):
    (sdk, sent_sdk), (fast, sent_fast) = a, b
    assert not isinstance(sdk, Exception), sdk
    for key in sdk:
        x, y = sdk[key], fast[key]
        if key == "metrics" and x:
            x, y = ({k: v for k, v in m.items() if "time" not in k} for m in (x, y))
        x, y = (re.sub(r"run: [0-9a-f-]{36}", "run", repr(v)) for v in (x, y))
        assert x == y, key
    assert sent_sdk == sent_fast
    return fast, sent_fast


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("answer", ANSWERS)
def test_agent_answers_match_the_sdk(stock, use_async, answer):
    fast, sent = _same_run(*stock([(200, {}, ANSWERS[answer])], _agent_run(use_async)))
    assert {path for path, _ in sent} == {"/v1/responses"}
    if answer in ("text", "several items"):
        assert fast["answers"] == ["Sunny." if answer == "text" else "Sunny today."]
        assert fast["metrics"]["input_tokens"] == 11 and fast["metrics"]["output_tokens"] == 7


@pytest.mark.parametrize("use_async", [False, True])
def test_agent_tool_turns_match_the_sdk(stock, use_async):
    """Parallel calls, a second round, then a second user turn that replays the history."""
    seen = []

    def get_weather(city: str) -> str:
        """Weather for a city."""
        seen.append(city)
        return f"sunny in {city}"

    script = [(200, {}, response(REASONING, call("call_1"), call("call_2", '{"city": "Rome"}'))),
              (200, {}, response(message(text_part("One more.")), call("call_3", '{"city": "Oslo"}'))),
              (200, {}, response(message(text_part("All sunny.")))), (200, {}, response(message(text_part("Yes."))))]
    fast, sent = _same_run(*stock(script, _agent_run(use_async, [get_weather], turns=2)))
    assert fast["answers"] == ["All sunny.", "Yes."] and sorted(seen) == sorted(["Paris", "Rome", "Oslo"] * 2)
    assert [path for path, _ in sent] == ["/v1/responses"] * 4
    replay = [(i["type"], i["call_id"]) for i in sent[2][1]["input"] if "call_id" in i]
    assert sorted(replay) == sorted((t, c) for t in ("function_call", "function_call_output")
                                    for c in ("call_1", "call_2", "call_3"))


def test_agent_reasoning_settings_match_the_sdk(stock):
    def run():
        client = OpenAIClient()
        done = client.create_completion([{"role": "user", "content": "hi"}], model="gpt-5-mini",
                                        reasoning_effort="low", max_completion_tokens=50)
        return done.choices[0].message.content, done.usage
    (sdk, s1), (fast, s2) = stock([(200, {}, ANSWERS["several items"])], run)
    assert sdk == fast and s1 == s2
    assert s2[0][1]["reasoning"] == {"effort": "low"} and s2[0][1]["max_output_tokens"] == 50


def test_images_match_the_sdk(stock, tmp_path):
    picture = tmp_path / "a.png"
    picture.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 64)
    content = [{"type": "text", "text": "What is this?"},
               {"type": "image_url", "image_url": {"url": str(picture), "detail": "low"}},
               {"type": "image_url", "image_url": {"url": "https://example.com/é.png"}}]

    def run():
        return OpenAIClient().create_completion([{"role": "user", "content": content}], model=MODEL).choices[0]
    (sdk, s1), (fast, s2) = stock([(200, {}, ANSWERS["text"])], run)
    assert sdk == fast and s1 == s2
    assert [p["type"] for p in s2[0][1]["input"][0]["content"]] == ["input_text", "input_image", "input_image"]


@pytest.mark.parametrize("use_async", [False, True])
def test_structured_output_matches_the_sdk(stock, use_async):
    from pydantic import BaseModel

    class Weather(BaseModel):
        city: str
        sunny: bool

    from praisonaiagents import Agent

    def run():
        agent = Agent(instructions="x", llm=MODEL, output="silent")
        call = agent.achat if use_async else agent.chat
        result = call("weather?", output_pydantic=Weather)
        return repr(asyncio.run(result) if use_async else result)
    body = response(message(text_part('{"city": "Paris", "sunny": true}')))
    (sdk, s1), (fast, s2) = stock([(200, {}, body)], run)
    assert sdk == fast and s1 == s2 and "Paris" in fast


ERROR = {"error": {"message": "stub error", "type": "invalid_request_error", "code": None, "param": None}}


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("status,headers,body,paths", [
    (400, {}, ERROR, ["responses", "chat/completions"]),
    (400, {}, {"error": {**ERROR["error"], "code": "invalid_api_key"}}, ["responses"]),
    (401, {}, {"error": {**ERROR["error"], "code": "invalid_api_key"}}, ["responses"]),
    (404, {}, ERROR, ["responses", "chat/completions"]),
    (429, {"retry-after-ms": "5"}, ERROR, ["responses"] * 3 + ["chat/completions"]),
    (500, {"retry-after-ms": "5"}, ERROR, ["responses"] * 3 + ["chat/completions"]),
    (500, {"retry-after": "0.01"}, ERROR, ["responses"] * 3 + ["chat/completions"]),
])
def test_chat_completions_fallback_is_unchanged(stock, use_async, status, headers, body, paths):
    """Same trigger, same requests, same answer: the fallback itself goes through the fast path too."""
    script = [(status, headers, body)] * paths.count("responses") + [(200, {}, completion("from chat"))]

    def run():
        client, messages = OpenAIClient(), [{"role": "user", "content": "hi"}]
        if use_async:
            return asyncio.run(client.acreate_completion(messages, model=MODEL)).choices[0].message.content
        return client.create_completion(messages, model=MODEL).choices[0].message.content
    (sdk, s1), (fast, s2) = stock(script, run)
    assert s1 == s2 and [path for path, _ in s2] == ["/v1/" + p for p in paths]
    if paths[-1] == "responses":
        _same_error(sdk, fast)
    else:
        assert sdk == fast == "from chat"


@pytest.mark.parametrize("status", [400, 401, 404, 429, 500])
def test_agent_errors_match_the_sdk(stock, status):
    headers = {"retry-after-ms": "5"} if status in (429, 500) else {}
    fast, _ = _same_run(*stock([(status, headers, ERROR)], _agent_run(False, retry=False)))
    assert fast["error"][0] is not type(None) or isinstance(fast["answers"][0], tuple)


@pytest.mark.parametrize("body", [b"not json", b'{"id": "resp_1", "outp'])
@pytest.mark.parametrize("use_async", [False, True])
def test_malformed_json_matches_the_sdk(stock, use_async, body):
    """Not JSON is a ValueError: reported, never re-sent to Chat Completions."""
    _, sent = _same_run(*stock([(200, {}, body)], _agent_run(use_async, retry=False)))
    assert {path for path, _ in sent} == {"/v1/responses"}


def test_timeout_matches_the_sdk(monkeypatch, transport):  # noqa: F811
    import time
    monkeypatch.setenv("OPENAI_TIMEOUT", "0.3")
    monkeypatch.setenv("OPENAI_MAX_RETRIES", "0")

    class Slow(list):
        def __getitem__(self, i):
            time.sleep(1)
            return super().__getitem__(i)
    for create in (_create, _acreate):
        results = []
        for fast in (False, True):
            _set_mode(monkeypatch, fast)
            server = ScriptedServer([(200, {}, ANSWERS["text"])])
            server.script = Slow(server.script)
            try:
                with pytest.raises(Exception) as caught:
                    create(server.url)
            finally:
                server.close()
            results.append(caught.value)
        _same_error(*results)
        assert type(results[1]).__name__ == "APITimeoutError"


@pytest.mark.parametrize("run", ["agent.start('ping')", "asyncio.run(agent.astart('ping'))",
                                 # not agent.chat(output_pydantic=...): its capability check loads litellm, if installed
                                 "client.create_completion(messages, response_format=schema)"])
@pytest.mark.parametrize("answers", [
    [ANSWERS["text"]], [ANSWERS["several items"]], [ANSWERS["refusal"]], [ANSWERS["citations"]],
    [response(REASONING, call()), ANSWERS["text"]],
])
def test_stock_route_never_imports_openai(stock, certs, tmp_path, run, answers):
    server = ScriptedServer([(200, {}, a) for a in answers], tls=certs[1:])
    proxy = _ToServer()
    proxy.port = server.server.server_address[1]
    script = textwrap.dedent(f"""
        import asyncio, sys
        sys.path.insert(0, {_fast_client.__file__.rsplit(os.sep, 3)[0]!r})
        from praisonaiagents import Agent
        from praisonaiagents.llm.openai_client import OpenAIClient
        client, messages = OpenAIClient(), [{{"role": "user", "content": "ping"}}]
        schema = {{"type": "json_schema", "json_schema": {{"name": "out", "schema": {{"type": "object"}}}}}}
        def get_weather(city: str) -> str:
            '''Get the weather for a city.'''
            return "sunny"
        agent = Agent(instructions="x", output="silent", tools=[get_weather] if {len(answers) > 1!r} else None)
        {run}
        print("openai" in sys.modules, "httpx" in sys.modules or "httpx2" in sys.modules, "pydantic" in sys.modules)
    """)
    env = {**os.environ, "PRAISONAI_NATIVE": "1", "HTTPS_PROXY": proxy.url, "PRAISONAI_TELEMETRY_DISABLED": "true"}
    try:
        done = subprocess.run([sys.executable, "-c", script], env=env, cwd=tmp_path, capture_output=True,
                              text=True, timeout=120)
    finally:
        server.close()
        proxy.close()
    # Only an agent with tools loads pydantic.
    assert done.stdout.strip().splitlines()[-1] == f"False False {len(answers) > 1}", done.stderr[-2000:]
    assert [path for path, _, _ in server.requests] == ["/v1/responses"] * len(server.requests)
    assert len(server.requests) == (1 if "client" in run else len(answers))
