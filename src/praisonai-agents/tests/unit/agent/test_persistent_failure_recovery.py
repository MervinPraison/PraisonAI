"""What one agent does when a model fault persists: no tool runs twice, every
retry chain ends, sync and async agree, and a failed run says it failed.

A local HTTP server answers per request; backoff waits are skipped. ``CAP``
turns a runaway retry loop into a fast wrong answer instead of a hang.
"""
import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from praisonaiagents import Agent
from praisonaiagents.agent import chat_mixin, retry_utils
from praisonaiagents.config import LLMConfig
from praisonaiagents.errors import LLMError
from praisonaiagents.hooks import HookEvent, HookRegistry

pytestmark = [
    pytest.mark.timeout(30),
    pytest.mark.filterwarnings("ignore:Agent .*the LLM call failed:FutureWarning"),
]

CAP = 40
FAST = {"base_delay": 0.001, "max_delay": 0.002, "max_retries": 3}
OVERFLOW = {"message": "This model's maximum context length is 8192 tokens.",
            "type": "invalid_request_error", "code": "context_length_exceeded"}
CALL_PAY = {"role": "assistant", "content": None, "tool_calls": [
    {"index": 0, "id": "c1", "type": "function", "function": {"name": "pay", "arguments": "{}"}}]}


def _after_tool(body):
    return body["messages"][-1]["role"] == "tool"


@pytest.fixture
def llm(monkeypatch, tmp_path):
    """``llm.answer(n, body)`` returns a status code, an error dict, a message dict or text."""
    from praisonaiagents.llm import openai_client

    state = SimpleNamespace(answer=None, bodies=[])

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state.bodies.append(body)
            n = len(state.bodies)
            reply = "RUNAWAY" if n > CAP else state.answer(n, body)
            code, kind = 200, "application/json"
            if isinstance(reply, int):
                code, payload = reply, {"error": {"message": f"mock {reply}", "type": "server_error"}}
            elif reply is OVERFLOW:
                code, payload = 400, {"error": OVERFLOW}
            else:
                message = reply if isinstance(reply, dict) else {"role": "assistant", "content": reply}
                finish = "tool_calls" if message.get("tool_calls") else "stop"
                payload = {"id": "r", "created": 1, "model": body["model"]}
                if body.get("stream"):
                    kind = "text/event-stream"
                    payload.update(object="chat.completion.chunk",
                                   choices=[{"index": 0, "delta": message, "finish_reason": finish}])
                else:
                    payload.update(object="chat.completion",
                                   choices=[{"index": 0, "message": message, "finish_reason": finish}],
                                   usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2})
            data = json.dumps(payload)
            data = (f"data: {data}\n\ndata: [DONE]\n\n" if kind == "text/event-stream" else data).encode()
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    async def no_wait(*args, **kwargs):
        return True

    monkeypatch.setattr(chat_mixin, "_abackoff", no_wait)
    monkeypatch.setattr(chat_mixin, "_sleep_unless_cancelled", lambda *a, **k: None)
    monkeypatch.setattr(retry_utils, "interruptible_sleep", no_wait)
    monkeypatch.setattr(openai_client, "_global_client", None)
    monkeypatch.setattr(openai_client, "_global_client_params", None)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.setenv("OPENAI_MAX_RETRIES", "0")  # count the agent's requests only
    monkeypatch.setenv("OPENAI_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
    yield state
    server.shutdown()
    server.server_close()


def _agent(**options):
    options.setdefault("model", "gpt-4o-mini")
    options.setdefault("output", "silent")
    return Agent(name="A", instructions="x", retry=options.pop("retry", FAST), **options)


def _models(*names):
    return LLMConfig(model="gpt-4o-mini", fallback_models=list(names))


def _paying_agent(**options):
    paid = []

    def pay() -> str:
        """Pay the bill."""
        paid.append(1)
        return "paid"

    return _agent(tools=[pay], **options), paid


def _ask(agent, mode):
    stream = mode.endswith("-stream")
    if mode.startswith("sync"):
        return agent.chat("hi", stream=stream)
    return asyncio.run(agent.achat("hi", stream=stream))


# achat(stream=True) is left out where recovery needs the provider's error: the
# streaming client logs that error and returns None, so nothing can act on it.
MODES = pytest.mark.parametrize("mode", ["sync", "async"])
ALL_MODES = pytest.mark.parametrize("mode", ["sync", "sync-stream", "async", "async-stream"])


# --- a finished tool is never run again -----------------------------------------

@ALL_MODES
@pytest.mark.parametrize("output", ["silent", "verbose"])
def test_persistent_failure_after_a_tool_does_not_repeat_it(llm, mode, output):
    llm.answer = lambda n, body: 500 if _after_tool(body) else CALL_PAY
    agent, paid = _paying_agent(output=output)
    seen = []
    agent.on_error = seen.append
    assert _ask(agent, mode) is None
    assert paid == [1]
    assert isinstance(agent._last_error, LLMError)
    if not mode.endswith("-stream"):
        assert [e.context["error_category"] for e in seen] == ["overloaded"]
        assert agent._last_error is seen[0] and not seen[0].is_retryable
    assert len(llm.bodies) == 5  # the tool round, then the next request 1 + 3 times


@pytest.mark.parametrize("ask", [lambda a: a.chat("hi"), lambda a: a.run("hi", stream=True)], ids=["chat", "run"])
@pytest.mark.parametrize("fault", [500, 400])
def test_stream_output_does_not_repeat_a_finished_tool(llm, ask, fault):
    llm.answer = lambda n, body: fault if _after_tool(body) else CALL_PAY
    agent, paid = _paying_agent(output="stream")
    seen = []
    agent.on_error = seen.append
    ask(agent)
    assert paid == [1]
    assert seen == [agent._last_error]


def test_stream_failure_after_a_tool_does_not_repeat_it(llm):
    llm.answer = lambda n, body: 500 if _after_tool(body) else CALL_PAY
    agent, paid = _paying_agent()
    with pytest.raises(Exception, match="500"):
        list(agent.iter_stream("hi"))
    assert paid == [1]


@ALL_MODES
@pytest.mark.parametrize("fault", [429, 503])
@pytest.mark.parametrize("output", ["silent", "verbose"])
def test_passing_failure_after_a_tool_still_recovers(llm, mode, fault, output):
    llm.answer = lambda n, body: (fault if n in (2, 3) else "done") if _after_tool(body) else CALL_PAY
    hooks, retries = HookRegistry(), []
    hooks.register_function(HookEvent.ON_RETRY, lambda data: retries.append(data.retry_count))
    agent, paid = _paying_agent(hooks=hooks, output=output)
    assert _ask(agent, mode) == "done"
    assert paid == [1]
    assert retries == [1, 2]


@MODES
def test_verbose_keeps_its_live_display(llm, monkeypatch, mode):
    llm.answer = lambda n, body: "done" if _after_tool(body) else CALL_PAY
    agent, _ = _paying_agent(output="verbose")
    shown, draw = [], agent._display_generating
    monkeypatch.setattr(agent, "_display_generating", lambda text, start: shown.append(text) or draw(text, start))
    assert _ask(agent, mode) == "done"
    assert "done" in shown
    assert all(body["stream"] for body in llm.bodies)


@MODES
def test_verbose_still_works_when_the_server_rejects_streaming(llm, mode):
    llm.answer = lambda n, body: 400 if body.get("stream") else "done" if _after_tool(body) else CALL_PAY
    agent, paid = _paying_agent(output="verbose")
    assert _ask(agent, mode) == "done"
    assert paid == [1]


def test_retry_false_sends_the_next_request_once(llm):
    llm.answer = lambda n, body: 500 if _after_tool(body) else CALL_PAY
    agent, paid = _paying_agent(retry=False)
    assert agent.chat("hi") is None
    assert (paid, len(llm.bodies)) == ([1], 2)


@MODES
def test_model_fallback_does_not_repeat_a_finished_tool(llm, mode):
    llm.answer = lambda n, body: 503 if _after_tool(body) else CALL_PAY
    agent, paid = _paying_agent(model=_models("gpt-4o"))
    assert _ask(agent, mode) is None
    assert paid == [1]


@MODES
def test_model_fallback_before_the_tool_still_works(llm, mode):
    llm.answer = lambda n, body: (503 if body["model"] == "gpt-4o-mini"
                                  else "done" if _after_tool(body) else CALL_PAY)
    agent, paid = _paying_agent(model=_models("gpt-4o"))
    assert _ask(agent, mode) == "done"
    assert paid == [1]


# --- every retry chain ends, and reaches every fallback ---------------------------

@MODES
def test_context_error_that_cannot_be_shrunk_ends(llm, mode):
    llm.answer = lambda n, body: OVERFLOW
    agent = _agent()
    assert _ask(agent, mode) is None
    assert agent._last_error.context["error_category"] == "context_overflow"
    assert len(llm.bodies) == 4


@MODES
def test_context_error_fixed_by_shrinking_recovers(llm, mode):
    llm.answer = lambda n, body: OVERFLOW if n == 1 else "done"
    assert _ask(_agent(), mode) == "done"
    assert len(llm.bodies) == 2


@MODES
def test_second_fallback_is_reached(llm, mode):
    llm.answer = lambda n, body: "done" if body["model"] == "gpt-4.1" else 503
    hooks, switches = HookRegistry(), []
    hooks.register_function(HookEvent.MODEL_FALLBACK,
                            lambda data: switches.append((data.from_model, data.to_model)))
    assert _ask(_agent(model=_models("gpt-4o", "gpt-4.1"), hooks=hooks), mode) == "done"
    assert [b["model"] for b in llm.bodies] == ["gpt-4o-mini", "gpt-4o", "gpt-4.1"]
    assert switches == [("gpt-4o-mini", "gpt-4o"), ("gpt-4o", "gpt-4.1")]


@MODES
@pytest.mark.parametrize("retries, last_model_calls", [(1, 1), (3, 2), (4, 3)])
def test_retries_and_fallbacks_share_one_budget(llm, mode, retries, last_model_calls):
    llm.answer = lambda n, body: 503
    agent = _agent(model=_models("gpt-4o", "gpt-4.1"), retry={**FAST, "max_retries": retries})
    assert _ask(agent, mode) is None
    assert [b["model"] for b in llm.bodies] == ["gpt-4o-mini", "gpt-4o"] + ["gpt-4.1"] * last_model_calls


@MODES
def test_retry_after_a_fallback_stays_on_it(llm, mode):
    llm.answer = lambda n, body: 503 if n < 3 else "done"
    assert _ask(_agent(model=_models("gpt-4o")), mode) == "done"
    assert [b["model"] for b in llm.bodies] == ["gpt-4o-mini", "gpt-4o", "gpt-4o"]


@MODES
def test_shrinking_stays_on_the_fallback_model(llm, mode):
    def answer(n, body):
        if body["model"] == "gpt-4o-mini":
            return 503
        return OVERFLOW if n == 2 else "done"

    llm.answer = answer
    assert _ask(_agent(model=_models("gpt-4o")), mode) == "done"
    assert [b["model"] for b in llm.bodies] == ["gpt-4o-mini", "gpt-4o", "gpt-4o"]


@pytest.mark.parametrize("message, calls", [("503 service unavailable", 3), (OVERFLOW["message"], 4)])
def test_litellm_route_retries_end_too(message, calls):
    """A custom LLM has no per-call dispatcher: the shared one is retried, a bounded number of times."""
    agent = _agent(model=LLMConfig(model="openai/m", base_url="http://127.0.0.1:9/v1", api_key="k",
                                   fallback_models=["openai/a", "openai/b"]))
    assert agent._using_custom_llm
    sent = []

    async def achat_completion(**kwargs):
        sent.append(1)
        if len(sent) > CAP:
            return "RUNAWAY"
        raise RuntimeError(message)

    async def no_wait(*args, **kwargs):
        return True

    agent._unified_dispatcher = SimpleNamespace(achat_completion=achat_completion)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(chat_mixin, "_abackoff", no_wait)
        with pytest.raises(LLMError):
            asyncio.run(agent._execute_unified_achat_completion([{"role": "user", "content": "hi"}]))
    assert len(sent) == calls


# --- a failed run says so -------------------------------------------------------

OPTIONS = {"async": {}, "timeout": {"timeout": 20}, "async-stream": {"stream": True}}


def _outcome(agent, mode):
    if mode == "sync":
        return agent.run("hi", return_outcome=True)
    return asyncio.run(agent.astart("hi", return_outcome=True, **OPTIONS[mode]))


OUTCOMES = pytest.mark.parametrize("mode", ["sync", *OPTIONS])


@OUTCOMES
def test_failed_run_reports_failed_then_a_good_one_completed(llm, mode):
    llm.answer = lambda n, body: 500 if n == 1 else "done"
    agent = _agent(retry=False)
    failed = _outcome(agent, mode)
    assert (failed.reason, failed.succeeded, failed.output) == ("failed", False, None)
    assert failed.error
    good = _outcome(agent, mode)
    assert (good.reason, good.output, good.error) == ("completed", "done", None)


@OUTCOMES
def test_old_error_does_not_fail_a_run_that_returned_none(monkeypatch, mode):
    agent = _agent()
    agent._last_error = RuntimeError("from an earlier turn")

    async def nothing(*args, **kwargs):
        return None

    monkeypatch.setattr(agent, "chat", lambda *a, **k: None)
    monkeypatch.setattr(agent, "achat", nothing)
    assert _outcome(agent, mode).reason == "completed"
