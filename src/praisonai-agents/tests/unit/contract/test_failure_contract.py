"""Failure contract: what any engine must do when the model or a tool misbehaves.

Each fault runs through ``chat()``, ``achat()`` and ``iter_stream()`` on three
transports, against the stub server of ``test_chat_path_contract`` (no network,
no real waits). The assertions are engine-neutral:

* the turn ends within ``MAX_REQUESTS`` requests,
* a tool that finished never runs again,
* a failure is never reported as success,
* the next turn works and sends a valid history.

Cells that fail today are listed in ``KNOWN`` with the checks they fail, and xfail
only if exactly those fail: whoever fixes one removes its entry.
"""

import asyncio
import io
import json
import socket
import struct
import threading
import warnings
from dataclasses import replace
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from praisonaiagents import Agent
from praisonaiagents.config import LLMConfig
from praisonaiagents.llm.llm import LLM
from tests.unit.contract import test_chat_path_contract as base
from tests.unit.contract.test_chat_path_contract import REQUESTS, _tool_outputs, stub  # noqa: F401  (fixture)

MODES = ["chat", "achat", "stream"]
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
        # the openai SDK still reads OPENAI_BASE_URL, so the requests stay local.
        monkeypatch.setattr("praisonaiagents.llm.openai_client._env_base_url", lambda: None)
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
                out.text = agent.chat(prompt) if mode == "chat" else asyncio.run(agent.achat(prompt))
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
    "malformed_args": (_once(_edit(ARGS, '{"query": ')), RECOVERS, 0),
    "non_object_args": (_once(_edit(ARGS, "[1, 2]")), RECOVERS, 0),
    "tool_raises": (_always(None), RECOVERS, 1),
    "empty_reply": (_always(_edit("hello", "")), EMPTY, None),
    "401": (_always(_status(401)), FAILS, None),
}

# Expected failures, as (case, modes, routes): (failing checks, reason).
KNOWN = {
    ("500_forever_after_tool", "stream", "litellm_chat"): ("outcome", "the error text is streamed as the answer"),
    ("stream_cut", "stream", "native_chat native_responses"): ("outcome", "half an answer is reported as complete"),
    ("error_in_200", "stream", "native_chat litellm_chat native_responses"):
        ("outcome answered", "an error body is an empty answer"),
    ("error_in_200", "chat achat", "native_responses"): ("outcome", "an error body is an empty answer"),
    ("non_object_args", "chat", "native_chat litellm_chat native_responses"):
        ("outcome tool_seen answered", "the turn aborts in the loop guard"),
    ("non_object_args", "stream", "native_chat litellm_chat native_responses"):
        ("outcome tool_seen", "the turn aborts in the loop guard"),
    ("empty_reply", "stream", "native_chat litellm_chat native_responses"): ("answered", "the user message stays unanswered"),
}


def _cells():
    for case in CASES:
        for mode in ["stream"] if case == "stream_cut" else MODES:
            for route in ROUTES:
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
