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
NO_CREDIT = {"message": "You exceeded your current quota.", "type": "insufficient_quota", "code": "insufficient_quota"}
NOT_CHAT = {"message": "This is not a chat model and thus not supported in the v1/chat/completions endpoint.",
            "type": "invalid_request_error", "param": "model", "code": None}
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
            elif reply is NO_CREDIT:
                code, payload = 429, {"error": NO_CREDIT}
            elif reply is NOT_CHAT:
                code, payload = 404, {"error": NOT_CHAT}
            elif "input" in body:
                payload = {"id": "r", "object": "response", "created_at": 1, "model": body["model"], "status": "completed",
                           "output": [{"type": "message", "id": "m", "role": "assistant", "status": "completed",
                                       "content": [{"type": "output_text", "text": reply, "annotations": []}]}],
                           "parallel_tool_calls": True, "tool_choice": "auto", "tools": []}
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
    monkeypatch.chdir(tmp_path)  # no AGENTS.md from the checkout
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
@pytest.mark.parametrize("status", [400, 404, 405, 501])
def test_verbose_still_works_when_the_server_rejects_streaming(llm, mode, status):
    llm.answer = lambda n, body: status if body.get("stream") else "done" if _after_tool(body) else CALL_PAY
    agent, paid = _paying_agent(output="verbose")
    assert _ask(agent, mode) == "done"
    assert paid == [1]


@pytest.fixture
def default_sdk_retries(llm, monkeypatch):
    """The OpenAI SDK keeps its default retries, without waiting between them."""
    from openai._base_client import AsyncAPIClient
    from openai._constants import DEFAULT_MAX_RETRIES

    async def no_sdk_wait(*args, **kwargs):
        return None

    monkeypatch.delenv("OPENAI_MAX_RETRIES")
    monkeypatch.setattr(AsyncAPIClient, "_sleep_for_retry", no_sdk_wait)
    return DEFAULT_MAX_RETRIES


@ALL_MODES
def test_agent_backoff_follows_the_default_sdk_retries_after_a_tool(llm, default_sdk_retries, mode):
    """The SDK's quick retries run once, then each agent wait sends one request: added, not multiplied."""
    llm.answer = lambda n, body: 500 if _after_tool(body) else CALL_PAY
    agent, paid = _paying_agent()

    assert agent._native_endpoint_retries() is None
    assert _ask(agent, mode) is None
    assert paid == [1]
    assert len(llm.bodies) - 1 == 1 + default_sdk_retries + FAST["max_retries"]


@ALL_MODES
def test_a_failure_longer_than_the_sdk_retries_recovers_after_a_tool(llm, default_sdk_retries, mode):
    llm.answer = lambda n, body: (429 if n < 6 else "done") if _after_tool(body) else CALL_PAY
    agent, paid = _paying_agent()
    assert _ask(agent, mode) == "done"
    assert (paid, len(llm.bodies)) == ([1], 6)


@MODES
def test_agent_backoff_follows_the_fast_path_too(llm, monkeypatch, mode):
    """PRAISONAI_NATIVE=1 keeps its own response views in the messages; the later tries use the same transport."""
    from praisonaiagents.llm._fast_client import AsyncFastOpenAIClient
    from praisonaiagents.llm._fast_views import FastView

    monkeypatch.setenv("PRAISONAI_NATIVE", "1")
    monkeypatch.setenv("OPENAI_MAX_RETRIES", "1")
    fast, create = [], AsyncFastOpenAIClient._create

    async def spy(self, kwargs, endpoint):
        fast.append(any(isinstance(call, FastView) for m in kwargs["messages"] for call in m.get("tool_calls") or ()))
        return await create(self, kwargs, endpoint)

    monkeypatch.setattr(AsyncFastOpenAIClient, "_create", spy)
    llm.answer = lambda n, body: (429 if n < 5 else "done") if _after_tool(body) else CALL_PAY
    agent, paid = _paying_agent()
    assert _ask(agent, mode) == "done"
    assert (paid, len(llm.bodies), fast) == ([1], 5, [False, True, True, True])


@pytest.mark.parametrize("wrapped, requests", [(False, 6), (True, 12)], ids=["plain", "traced"])
def test_agent_backoff_with_a_client_the_user_passed_in(llm, default_sdk_retries, wrapped, requests):
    """Its quick retries run once too, unless its method was replaced: a tracer must see every try."""
    from openai import AsyncOpenAI

    llm.answer = lambda n, body: 500 if _after_tool(body) else CALL_PAY
    agent, paid = _paying_agent()
    client, traced = AsyncOpenAI(), []
    if wrapped:
        create = client.chat.completions.create

        async def trace(**params):
            traced.append(1)
            return await create(**params)

        client.chat.completions.create = trace
    agent._openai_client._async_client = client
    assert _ask(agent, "async") is None
    assert (paid, len(llm.bodies) - 1) == ([1], requests)
    assert len(traced) == (1 + 1 + FAST["max_retries"] if wrapped else 0)


@pytest.mark.parametrize("refusal", [401, NO_CREDIT], ids=["key", "credit"])
@MODES
def test_agent_backoff_does_not_repeat_a_refused_request_after_a_tool(llm, mode, refusal):
    llm.answer = lambda n, body: refusal if _after_tool(body) else CALL_PAY
    agent, paid = _paying_agent()
    assert _ask(agent, mode) is None
    assert (paid, len(llm.bodies)) == ([1], 2)


@ALL_MODES
def test_failed_responses_request_tries_chat_completions_before_waiting(llm, monkeypatch, mode):
    """Only the Chat Completions fallback waits, so one failure does not wait out two budgets."""
    from praisonaiagents.llm.openai_client import OpenAIClient

    monkeypatch.setattr(OpenAIClient, "_use_responses_api", lambda self, model: bool(llm.bodies))
    llm.answer = lambda n, body: 500 if "input" in body or _after_tool(body) else CALL_PAY
    agent, paid = _paying_agent()
    assert _ask(agent, mode) is None
    assert paid == [1]
    assert ["input" in body for body in llm.bodies[1:]] == [True] + [False] * (1 + FAST["max_retries"])


def _responses_only(llm, monkeypatch, after_tool):
    """A model that Chat Completions refuses, from the request after the tool on."""
    from praisonaiagents.llm.openai_client import OpenAIClient

    monkeypatch.setattr(OpenAIClient, "_use_responses_api", lambda self, model: bool(llm.bodies))
    llm.answer = lambda n, body: CALL_PAY if n == 1 else after_tool(n) if "input" in body else NOT_CHAT


@ALL_MODES
def test_responses_only_model_waits_on_the_responses_api_after_a_tool(llm, monkeypatch, mode):
    _responses_only(llm, monkeypatch, lambda n: 429 if n < 5 else "done")
    agent, paid = _paying_agent()
    assert _ask(agent, mode) == "done"
    assert paid == [1]
    assert ["input" in body for body in llm.bodies] == [False, True, False, True, True]


@ALL_MODES
def test_responses_only_model_reports_the_rate_limit_when_it_gives_up(
        llm, monkeypatch, caplog, default_sdk_retries, mode):
    _responses_only(llm, monkeypatch, lambda n: 429)
    agent, paid = _paying_agent()
    assert _ask(agent, mode) is None
    assert "mock 429" in caplog.text and "not a chat model" not in caplog.text
    assert paid == [1]
    assert ["input" in body for body in llm.bodies[1:]] == (
        [True] * (1 + default_sdk_retries) + [False] + [True] * FAST["max_retries"])


@pytest.mark.parametrize("refusal, retry", [(404, FAST), (429, False)], ids=["permanent", "retry-off"])
@MODES
def test_responses_only_model_does_not_wait_for_nothing(llm, monkeypatch, mode, refusal, retry):
    _responses_only(llm, monkeypatch, lambda n: refusal)
    agent, paid = _paying_agent(retry=retry)
    with pytest.raises(LLMError, match="not a chat model"):
        _ask(agent, mode)
    assert (paid, len(llm.bodies)) == ([1], 3)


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


@MODES
def test_retry_after_shrinking_keeps_the_shrunk_messages_and_the_fallback(llm, mode):
    replies = {1: 503, 2: OVERFLOW, 3: 429}
    llm.answer = lambda n, body: replies.get(n, "done")
    agent = _agent(model=_models("gpt-4o"))
    agent.chat_history = [{"role": role, "content": "word " * 200} for role in ("user", "assistant") * 10]
    seen = []
    agent.on_error = seen.append
    assert _ask(agent, mode) == "done"
    assert [b["model"] for b in llm.bodies] == ["gpt-4o-mini"] + ["gpt-4o"] * 3
    sizes = [len(json.dumps(b["messages"])) for b in llm.bodies]
    assert sizes[3] == sizes[2] < sizes[1]
    assert not any("_resume" in vars(error) for error in seen)


def test_async_retry_loop_is_bounded_whatever_the_error_says(monkeypatch):
    agent, calls = _agent(), []

    async def fail(*args, _resume=None, **kwargs):
        calls.append(1)
        error = LLMError("busy", is_retryable=len(calls) < CAP)
        # A handler that never advances the depth.
        error._resume = {"_retry_depth": 1}
        if _resume is not None:
            _resume.update(_retry_depth=1)
        raise error

    async def no_wait(*args, **kwargs):
        return True

    monkeypatch.setattr(agent, "_execute_unified_achat_completion", fail)
    monkeypatch.setattr(retry_utils, "interruptible_sleep", no_wait)
    with pytest.raises(LLMError, match="busy"):
        asyncio.run(agent._achat_completion_with_retry_core([{"role": "user", "content": "hi"}]))
    assert len(calls) == FAST["max_retries"] + 1


@MODES
def test_cancelling_while_the_context_shrinks_ends_the_turn(llm, monkeypatch, mode):
    llm.answer = lambda n, body: OVERFLOW
    agent = _agent()

    def cancelled(*args):
        raise InterruptedError("cancelled")

    monkeypatch.setattr(agent, "_shrink_after_context_overflow", cancelled)
    with pytest.raises(InterruptedError):
        _ask(agent, mode)
    assert len(llm.bodies) == 1


@pytest.mark.parametrize("message, calls", [("503 service unavailable", 3), (OVERFLOW["message"], 4)])
def test_litellm_route_retries_end_too(message, calls):
    """A custom LLM has no per-call dispatcher: the shared one is retried, a bounded number of times."""
    pytest.importorskip("litellm")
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


@pytest.mark.parametrize("options", [{}, {"timeout": 20}], ids=["async", "timeout"])
def test_a_run_started_during_a_failure_does_not_hide_it(llm, options):
    llm.answer = lambda n, body: 500 if n == 1 else "done"

    async def main():
        failing, hooks = asyncio.Event(), HookRegistry()

        async def on_error(data):
            failing.set()
            await asyncio.sleep(0.05)  # the second run starts now and waits for its turn

        hooks.register_function(HookEvent.ON_ERROR, on_error)
        agent = _agent(retry=False, hooks=hooks)

        async def second():
            await failing.wait()
            return await agent.astart("two", return_outcome=True, **options)

        return await asyncio.gather(agent.astart("one", return_outcome=True, **options), second())

    failed, good = asyncio.run(main())
    assert (failed.reason, good.reason, good.error) == ("failed", "completed", None)
    assert "500" in str(failed.error)


def test_another_turns_failure_does_not_fail_this_run(llm, monkeypatch):
    llm.answer = lambda n, body: 500
    agent = _agent(retry=False)
    monkeypatch.setattr(agent, "_prepare_before_agent_prompt", lambda prompt, tools: (prompt != "blocked", prompt))

    def overlapping_turn():
        other = threading.Thread(target=agent.chat, args=("hi",))
        other.start()
        other.join()

    monkeypatch.setattr(agent, "_auto_save_session", overlapping_turn)  # runs between the turn and the outcome
    assert agent.run("blocked", return_outcome=True).reason == "completed"
    assert agent._last_error is not None


def test_nested_run_failure_belongs_to_the_nested_run(llm):
    llm.answer = lambda n, body: "done" if _after_tool(body) else 500 if n == 2 else CALL_PAY
    inner, seen = _agent(retry=False), []

    def pay() -> str:
        """Pay the bill."""
        seen.append(inner.run("hi", return_outcome=True))
        return "paid"

    outer = _agent(tools=[pay])
    assert outer.run("hi", return_outcome=True).reason == "completed"
    assert [outcome.reason for outcome in seen] == ["failed"]


def test_a_streaming_team_task_is_retried_after_a_transient_first_failure(llm):
    from praisonaiagents import AgentTeam, Task
    from praisonaiagents.config.feature_configs import MultiAgentOutputConfig
    failures = iter([503])
    llm.answer = lambda n, body: next(failures, None) or ("done" if _after_tool(body) else CALL_PAY)
    agent, paid = _paying_agent(retry=False)
    task = Task(name="bill", description="Pay the bill", agent=agent, async_execution=True, retry_delay=0)
    result = asyncio.run(AgentTeam(agents=[agent], tasks=[task], output=MultiAgentOutputConfig(stream=True)).astart(return_dict=True))
    assert (paid, result["task_errors"], str(task.result)) == ([1], {}, "done")
