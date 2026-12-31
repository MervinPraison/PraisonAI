"""Failure contract: what any engine must do when the model or a tool misbehaves.

Each fault runs through ``chat()``, ``achat()`` and ``iter_stream()`` on three
transports, against the stub server of ``test_chat_path_contract`` (no network,
no real waits). The assertions are engine-neutral:

* the turn ends within ``MAX_REQUESTS`` requests,
* a tool that finished never runs again,
* a failure is never reported as success,
* the next turn works and sends a valid history.

Cells that fail today are listed in ``KNOWN`` with the checks they fail, and xfail
only if exactly those fail: whoever fixes one removes its entry. None does today.
"""

import asyncio
import io
import json
import socket
import struct
import threading
import warnings
from dataclasses import replace
from functools import partial
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from praisonaiagents import Agent
from praisonaiagents.config import LLMConfig
from praisonaiagents.llm.llm import LLM, LLMResponseError
from praisonaiagents.llm.openai_client import check_stream_end
from tests.unit.contract import test_chat_path_contract as base
from tests.unit.contract.test_chat_path_contract import REQUESTS, _tool_outputs, stub  # noqa: F401  (fixture)

MODES = ["chat", "achat", "achat_stream", "stream"]
# native_responses is the default OpenAI setup: bare model name, no base URL.
# Its chat()/achat() use /responses; iter_stream() starts on /chat/completions.
ROUTES = ["native_chat", "litellm_chat", "native_responses"]
MODELS = {"native_chat": ["gpt-4o-mini", "gpt-4o", "gpt-4.1"],
          "litellm_chat": ["openai/local-1", "openai/local-2", "openai/local-3"]}
MODELS["native_responses"] = MODELS["native_chat"]
MAX_REQUESTS = 60  # past this the stub answers 401, which ends an endless retry loop; the worst sound turn needs 49
TURN_SECONDS = 20  # backstop for a turn that hangs without sending requests

# --- faults -------------------------------------------------------------------
# A fault maps (n-th request of the turn, request body) to None for the stub's
# healthy reply (call the tool once, then answer "hello"), RESET, a (status, body)
# pair, or a function that edits the healthy reply.

RESET = "reset"
ARGS = '{"query": "x"}'  # what the stub passes to the tool
CONTEXT = {"error": {"message": "This model's maximum context length is 8192 tokens. However, your messages "
                                "resulted in 9000 tokens.", "type": "invalid_request_error",
                     "param": "messages", "code": "context_length_exceeded"}}


def _status(code, body=None):
    return code, body or {"error": {"message": f"mock {code}", "type": "server_error"}}


def _once(action, at=0):
    return lambda n, req: action if n == at else None


def _always(action):
    return lambda n, req: action


def _after_tool(action):
    """Fail each request that carries a tool result: a restarted turn runs the tool again."""
    return lambda n, req: action if _history(req)[1] else None


def _only_last_model_up(n, req):
    return None if req["model"].endswith(("4.1", "local-3")) else _status(503)


def _edit(old, new):
    return lambda body: body.replace(json.dumps(old), json.dumps(new))


def _cut(body):
    """End a stream cleanly halfway through the answer, before any finish marker."""
    events = body.split("\n\n")
    kept = events[:next(i for i, e in enumerate(events) if '"hello"' in e) + 1]
    return "\n\n".join(kept).replace('"hello"', '"hel"') + "\n\n"


def _unmarked(ending=None, newline="\n"):
    """End a complete chat stream without finish_reason or [DONE], as some compatible servers do.

    *ending* changes the list of chunks, which has no usage or finish chunk either.
    """
    def edit(body):
        if not body.startswith("data: "):
            return body  # not a stream
        chunks = [json.loads(e[len("data: "):]) for e in body.split("\n\n") if e.startswith("data: {")]
        chunks = [c for c in chunks if c["choices"] and not c["choices"][0]["finish_reason"]]
        if ending:
            ending(chunks)
        return "".join(f"data: {json.dumps(c)}\n\n" for c in chunks).replace("\n", newline)
    return edit


def _usage_on_last_content(chunks):
    chunks[-1]["usage"] = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}


def _empty_choices_last(chunks):
    chunks.append(dict(chunks[-1], choices=[]))


class _QuickServer(ThreadingHTTPServer):
    def serve_forever(self, poll_interval=0.01):  # shutdown() waits for one poll, 0.5s by default
        super().serve_forever(poll_interval)


class _FaultyHandler(base._Handler):
    fault = None
    lock = threading.Lock()

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("content-length", 0)))
        req = json.loads(raw)
        with self.lock:
            n = len(REQUESTS)
            action = self.fault(n, req) if n < MAX_REQUESTS else _status(401)
            self.edit = action if callable(action) else None
            if action == RESET or isinstance(action, tuple):
                REQUESTS.append((self.path.split("/v1", 1)[-1], req))
        if action == RESET:
            self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            self.close_connection = True
            self.connection.close()  # no FIN first, so the client sees a reset
            return
        if isinstance(action, tuple):
            if isinstance(action[1], str):
                return self._send(*action, "text/html")
            return self._send(action[0], json.dumps(action[1]))
        rfile, self.rfile = self.rfile, io.BytesIO(raw)  # the stub reads the body itself
        try:
            super().do_POST()
        finally:
            self.rfile = rfile

    def _send(self, status, body, *args):
        super()._send(status, self.edit(body) if self.edit else body, *args)


@pytest.fixture
def server(monkeypatch, request):
    """The stub with a scriptable fault, and every retry wait reduced to nothing."""
    decide = LLM.resolve_failover_decision
    monkeypatch.setattr(LLM, "resolve_failover_decision", lambda *args: replace(decide(*args), backoff_ms=0))
    for package in ("agent", "llm"):
        monkeypatch.setattr(f"praisonaiagents.{package}.retry_utils.jittered_backoff", lambda *a, **k: 0.001)
    monkeypatch.setattr("openai._base_client.INITIAL_RETRY_DELAY", 0.001)
    monkeypatch.setattr(base, "_Handler", _FaultyHandler)  # before ``stub`` starts its server
    monkeypatch.setattr(base, "ThreadingHTTPServer", _QuickServer)
    return request.getfixturevalue("stub")


# --- running a turn -----------------------------------------------------------

def _agent(route, url, monkeypatch, fallbacks, **kwargs):
    model, *others = MODELS[route]
    if route == "litellm_chat":
        kwargs.update(base_url=url, api_key="sk-local-fake")
    elif route == "native_responses":
        # The client uses /responses only when it knows of no base URL. Hide it there;
        # the openai SDK still reads OPENAI_BASE_URL, so the requests stay local. The fast path
        # (PRAISONAI_NATIVE=1) does not read it, so give it the stub as its default address.
        monkeypatch.setattr("praisonaiagents.llm._fast_client._DEFAULT_BASE_URL", url)
        monkeypatch.setattr("praisonaiagents.llm.openai_client._env_base_url", lambda: None)
        # The shared client is cached by that hidden URL: drop the one for an earlier stub.
        monkeypatch.setattr("praisonaiagents.llm.openai_client._global_client", None)
        monkeypatch.setattr("praisonaiagents.llm.openai_client._global_client_params", None)
    return Agent(name="c", instructions="hi", output="silent",
                 llm=LLMConfig(model=model, fallback_models=others if fallbacks else None), **kwargs)


def _turn(agent, mode, fault, prompt):
    """Run one turn to its end. ``error`` is the failure the caller can see, if any."""
    REQUESTS.clear()
    _FaultyHandler.fault = staticmethod(fault)
    out = SimpleNamespace(text=None, error=None)

    def run():
        try:
            if mode == "stream":
                out.text = "".join(str(chunk) for chunk in agent.iter_stream(prompt))
            else:
                kwargs = {"stream": True} if mode == "achat_stream" else {}
                out.text = agent.chat(prompt) if mode == "chat" else asyncio.run(agent.achat(prompt, **kwargs))
            if not out.text:  # a failed call returns nothing and leaves the error on the agent
                out.error = agent._last_error
        except Exception as exc:
            out.error = exc

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)  # "returning None": the chat-path contract checks it
        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        worker.join(TURN_SECONDS)
    assert not worker.is_alive(), f"turn still running after {TURN_SECONDS}s and {len(REQUESTS)} requests"
    return out


def _history(req):
    """(tool call ids, tool result ids, roles) of a request in either API shape."""
    calls, results, roles = [], [], []
    messages = req.get("messages") or req["input"]
    for m in [{"role": "user"}] if isinstance(messages, str) else messages:
        roles.append(m.get("role") or m["type"])
        calls += [call["id"] for call in m.get("tool_calls") or []]
        if m.get("type") == "function_call":
            calls.append(m["call_id"])
        elif m.get("role") == "tool" or m.get("type") == "function_call_output":
            results.append(m.get("tool_call_id") or m.get("call_id"))
    return calls, results, roles


# --- the contract -------------------------------------------------------------

RECOVERS, FAILS, EMPTY = "recovers", "fails", "empty"
CASES = {  # name: (fault, outcome, how often the tool runs; None = agent without tools)
    "429_once": (_once(_status(429)), RECOVERS, None),
    "500_once": (_once(_status(500)), RECOVERS, None),
    "reset_once": (_once(RESET), RECOVERS, None),
    "500_once_after_tool": (_once(_status(500), at=1), RECOVERS, 1),
    "500_forever_after_tool": (_after_tool(_status(500)), FAILS, 1),
    "context_error_forever": (_always(_status(400, CONTEXT)), FAILS, None),
    "two_models_down": (_only_last_model_up, RECOVERS, None),
    "stream_cut": (_always(_cut), FAILS, None),
    "error_in_200": (_always(_status(200, {"error": {"message": "upstream exploded", "code": 502}})), FAILS, None),
    "html_in_200": (_always((200, "<html>captive portal</html>")), FAILS, None),
    "malformed_args": (_once(_edit(ARGS, '{"query": ')), RECOVERS, 0),
    "non_object_args": (_once(_edit(ARGS, "[1, 2]")), RECOVERS, 0),
    "null_args": (_once(_edit(ARGS, "null")), RECOVERS, 0),
    "tool_raises": (_always(None), RECOVERS, 1),
    "empty_reply": (_always(_edit("hello", "")), EMPTY, None),
    "401": (_always(_status(401)), FAILS, None),
}

# Expected failures, as (case, modes, routes): (failing checks, reason).
KNOWN = {}


def _cells():
    for case in CASES:
        for mode in ["stream"] if case == "stream_cut" else MODES:
            for route in ROUTES:
                if (case, route) == ("stream_cut", "native_chat"):
                    continue  # a custom server may never mark the end: test_unmarked_stream
                known = [value for (name, modes, routes), value in KNOWN.items()
                         if name == case and mode in modes.split() and route in routes.split()]
                yield pytest.param(case, mode, route, *(known or [("", "")]), id=f"{case}-{mode}-{route}")


@pytest.mark.parametrize("case,mode,route,known", _cells())
def test_failure_contract(server, monkeypatch, case, mode, route, known):
    if route == "litellm_chat":
        pytest.importorskip("litellm")
    fault, outcome, tool_runs = CASES[case]
    ran, failed = [], {}

    def check(name, passed, detail):
        if not passed:
            failed[name] = detail

    def lookup(query: str) -> str:
        """Look something up."""
        ran.append(query)
        if case == "tool_raises":
            raise ValueError("kaboom")
        return "found it"

    agent = _agent(route, server, monkeypatch, fallbacks=case == "two_models_down",
                   tools=None if tool_runs is None else [lookup])
    turn = _turn(agent, mode, fault, "go")

    if mode != "stream":
        assert REQUESTS[0][0] == ("/responses" if route == "native_responses" else "/chat/completions")
    check("bounded", len(REQUESTS) <= MAX_REQUESTS, "the turn was still sending requests at the limit")
    check("tool_runs", len(ran) == (tool_runs or 0), f"the tool ran {len(ran)} times")
    if outcome == RECOVERS:
        check("outcome", (turn.text, turn.error) == ("hello", None), f"{turn.text!r}, {turn.error!r}")
    elif outcome == FAILS:
        check("outcome", turn.error is not None, f"failure reported as success: {turn.text!r}")
    else:
        check("outcome", not turn.text, f"{turn.text!r}")
    if tool_runs is not None and outcome == RECOVERS:
        check("tool_seen", _tool_outputs(), "the model never saw the tool result or error")

    after = _turn(agent, mode, _always(None), "again")
    check("next_turn", (after.text, after.error) == ("hello", None), f"{after.text!r}, {after.error!r}")
    calls, results, roles = _history(REQUESTS[0][1])
    check("tool_pairs", calls == results, "a tool call without its result, or the reverse")
    check("answered", ("user", "user") not in zip(roles, roles[1:]), "the failed turn left an unanswered user message")

    expected, reason = known
    assert set(failed) == set(expected.split()), failed or f"fixed, remove it from KNOWN: {reason}"
    if failed:
        pytest.xfail(reason)


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"], ids=["lf", "crlf", "cr"])
@pytest.mark.parametrize("ending,marked", [(_usage_on_last_content, True), (_empty_choices_last, True), (None, False)],
                         ids=["usage_on_last_content", "empty_choices_last", "no_marker"])
@pytest.mark.parametrize("with_tool", [False, True], ids=["text", "tool"])
@pytest.mark.parametrize("mode,route", [("achat", "native_chat"), ("stream", "native_chat"),
                                        ("stream", "native_responses")])  # the last one has no custom base URL
def test_unmarked_stream(server, monkeypatch, caplog, mode, route, with_tool, ending, marked, newline):
    """Without any end marker a custom server's reply is kept with a warning; OpenAI's own was cut."""
    ran = []

    def lookup(query: str) -> str:
        """Look something up."""
        ran.append(query)
        return "found it"

    agent = _agent(route, server, monkeypatch, fallbacks=False, tools=[lookup] if with_tool else None)
    if mode == "achat":
        monkeypatch.setattr(agent, "achat", partial(agent.achat, stream=True))
    turn = _turn(agent, mode, _always(_unmarked(ending, newline)), "go")
    if marked or route == "native_chat":
        assert (turn.text, turn.error, len(REQUESTS), len(ran)) == ("hello", None, 1 + with_tool, int(with_tool))
        assert ("without a finish_reason" in caplog.text) == (not marked)
    elif with_tool:  # nothing was shown yet, so the turn is sent again without streaming
        assert (turn.text, turn.error, len(ran)) == ("hello", None, 1), "the cut tool call must not run too"
        assert [bool(req.get("stream")) for _, req in REQUESTS] == [True, False, False]
    else:
        assert "cut before it finished" in str(turn.error)


@pytest.mark.parametrize("base_url", ["https://api.openai.com/v1", None])
def test_cut_stream_raises_for_openai_only(base_url):
    chunk = SimpleNamespace(choices=[SimpleNamespace(delta=None, finish_reason=None)], usage=None)
    with pytest.raises(LLMResponseError, match="cut before"):
        check_stream_end([chunk], SimpleNamespace(base_url=base_url))
    check_stream_end([chunk], SimpleNamespace(base_url="http://localhost:8000/v1"))


@pytest.mark.parametrize("fault,route", [(_cut, "litellm_chat"),
                                         (_status(200, {"error": {"message": "boom"}}), "native_chat"),
                                         (_status(200, {"error": {"message": "boom"}}), "litellm_chat")])
def test_achat_that_streams_reports_a_broken_stream(server, monkeypatch, fault, route):
    agent = _agent(route, server, monkeypatch, fallbacks=False)
    monkeypatch.setattr(agent, "achat", partial(agent.achat, stream=True))
    turn = _turn(agent, "achat", _always(fault), "go")
    assert not turn.text and turn.error is not None


@pytest.mark.parametrize("mode", ["chat", "achat"])
@pytest.mark.parametrize("status", ["cancelled", "in_progress", "queued"])
@pytest.mark.parametrize("native", ["0", "1"])
def test_unfinished_responses_result_is_a_failure(server, monkeypatch, mode, status, native):
    monkeypatch.setenv("PRAISONAI_NATIVE", native)

    def unfinished(body):
        return json.dumps(dict(json.loads(body), status=status, output=[]))

    turn = _turn(_agent("native_responses", server, monkeypatch, fallbacks=False), mode, _always(unfinished), "go")
    assert status in str(turn.error)
    assert [path for path, _ in REQUESTS] == ["/responses"], "a request the provider accepted is not sent again"


@pytest.mark.parametrize("mode", ["chat", "achat"])
@pytest.mark.parametrize("item_status", ["completed", None, "in_progress"])
def test_finished_output_marked_in_progress_is_accepted(server, monkeypatch, mode, item_status):
    """Some gateways never update the status of the response; an unfinished item is still a failure."""
    def unfinished(body):
        reply = json.loads(body)
        return json.dumps(dict(reply, status="in_progress",
                               output=[dict(item, status=item_status) for item in reply["output"]]))

    ran = []

    def lookup(query: str) -> str:
        """Look something up."""
        ran.append(query)
        return "found it"

    agent = _agent("native_responses", server, monkeypatch, fallbacks=False, tools=[lookup])
    turn = _turn(agent, mode, _always(unfinished), "go")
    if item_status == "in_progress":
        assert turn.error is not None and not ran
    else:
        assert (turn.text, turn.error, ran) == ("hello", None, ["x"])


@pytest.mark.parametrize("retry,sent", [({}, 2), ({"retry": False}, 1)], ids=["default", "off"])
@pytest.mark.parametrize("at", [0, 1], ids=["first", "after_tool"])
@pytest.mark.parametrize("client_call", ["chat", "achat"])
def test_a_streamed_responses_request_on_litellm_is_repeated(server, monkeypatch, client_call, at, retry, sent):
    pytest.importorskip("litellm")
    ran = []

    def lookup(query: str) -> str:
        """Look something up."""
        ran.append(query)
        return "found it"

    agent = _agent("native_chat", server, monkeypatch, fallbacks=False, base_url=server, api_key="sk-local-fake",
                   tools=[lookup] if at else [], **retry)
    monkeypatch.setattr(agent, client_call, partial(getattr(agent, client_call), stream=True))
    turn = _turn(agent, client_call, _once(_status(503), at=at), "go")
    assert (turn.text or None) == (None if retry else "hello")
    assert [(path, bool(req.get("stream"))) for path, req in REQUESTS] == [("/responses", True)] * (at + sent)
    assert len(ran) == at


@pytest.mark.parametrize("native", ["0", "1"], ids=["sdk", "fast transport"])
@pytest.mark.parametrize("listening", [False, True], ids=["nobody listens", "a listener"])
def test_achat_restarts_a_broken_stream_only_if_nobody_heard_it(server, monkeypatch, listening, native):
    """The first stream breaks after "hel". A listener that has it must not get the answer a second time."""
    monkeypatch.setenv("PRAISONAI_NATIVE", native)
    healthy = _FaultyHandler._send

    def half_answer_first(self, status, body, ctype="application/json"):
        if len(REQUESTS) > 1:
            return healthy(self, status, body, ctype)
        half = body[:body.index('"hello"')] + '"hel"}, "finish_reason": null}]}\n\n'
        self.send_response(200)
        self.send_header("content-type", ctype)
        self.send_header("content-length", "100000")  # more than is sent: the client sees a broken stream
        self.end_headers()
        self.wfile.write(half.encode())
        self.close_connection = True

    monkeypatch.setattr(_FaultyHandler, "_send", half_answer_first)
    heard, reported = [], []
    agent = _agent("native_chat", server, monkeypatch, fallbacks=False)
    agent.on_error = reported.append
    if listening:
        agent.stream_emitter.add_callback(lambda event: heard.append(event.content) if event.content else None)
    turn = _turn(agent, "achat_stream", _always(None), "go")
    if listening:
        assert (turn.text, heard, len(REQUESTS), len(reported)) == (None, ["hel"], 1, 1)
        assert turn.error is not None and agent.last_stop_reason == "error"
    else:
        assert (turn.text, turn.error, len(REQUESTS)) == ("hello", None, 2)


def test_a_failed_continuation_is_asked_again(server, monkeypatch):
    """The first half was heard, so the turn cannot start again: only the request for the rest is repeated."""
    heard = []
    agent = _agent("native_chat", server, monkeypatch, fallbacks=False)
    agent.stream_emitter.add_callback(lambda event: heard.append(event.content) if event.content else None)
    faults = {0: _edit("stop", "length"), **dict.fromkeys(range(1, 5), _status(503))}  # more than the SDK retries
    turn = _turn(agent, "achat_stream", lambda n, req: faults.get(n), "go")
    assert (turn.text, turn.error, "".join(heard), len(REQUESTS)) == ("hellohello", None, "hellohello", 6)
