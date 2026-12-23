"""How model hooks and the turn around them behave: threads, stops, failures and contexts.

Same matrix and stub as test_chat_path_contract.
"""

import asyncio
import contextvars
import itertools
import os
import signal
import sqlite3
import threading
import time

import pytest

from praisonaiagents.config.feature_configs import ExecutionConfig, HooksConfig
from praisonaiagents.errors import BudgetExceededError
from praisonaiagents.guardrails import LLMGuardrail
from praisonaiagents.hooks import after_model, before_model, wrap_model_call
from praisonaiagents.tools import tool
from tests.unit.contract import test_chat_path_contract as contract
from tests.unit.contract.test_chat_path_contract import (  # noqa: F401  (fixture)
    REQUESTS, ROUTES, STATE, _agent, _cells, _turn, stub,
)
from tests.unit.contract.test_model_middleware_paths_contract import NOT_STREAM, redact

pytestmark = pytest.mark.usefixtures("stub")
_marker = contextvars.ContextVar("marker", default="unset")


def _hook(kind, body):
    """``body(request_or_response)`` as a hook of ``kind``."""
    if kind == "wrap":
        return wrap_model_call(lambda request, call_next: (body(request), call_next(request))[1])

    def hook(value):
        body(value)
        return value
    return {"before": before_model, "after": after_model}[kind](hook)


def _lookup(query: str) -> str:
    """Look something up."""
    return "token s3cret"


_lookup.__name__ = "lookup"


# --- a synchronous turn runs its hooks on the caller's thread ----------------------------

@pytest.mark.parametrize("kind", ["before", "after", "wrap"])
@pytest.mark.parametrize("route", ROUTES)
def test_sync_hook_keeps_the_callers_thread_without_a_running_loop(stub, route, kind):
    db, seen = sqlite3.connect(":memory:"), []

    def body(_value):
        db.execute("select 1")  # raises on any other thread
        seen.append(asyncio.run(asyncio.sleep(0, "ran")))

    assert _turn(_agent(route, stub, hooks=[_hook(kind, body)]), "chat") == "hello"
    assert seen == ["ran"] * len(REQUESTS)


@pytest.mark.parametrize("delay", [0, 0.05])
@pytest.mark.parametrize("mode,route", _cells())
def test_async_on_step_finishes_within_the_turn(stub, mode, route, delay):
    done = []

    async def step(response):
        await asyncio.sleep(delay)
        done.append(response.content)

    assert _turn(_agent(route, stub, hooks=HooksConfig(on_step=step)), mode) == "hello"
    assert done == ["hello"]


@pytest.mark.parametrize("kind", ["before", "wrap"])
@pytest.mark.parametrize("mode,route", NOT_STREAM)
def test_context_variable_set_by_a_hook_reaches_the_tool(stub, mode, route, kind):
    seen = []

    def lookup(query: str) -> str:
        """Look something up."""
        seen.append(_marker.get())
        return "found"

    def turn():
        agent = _agent(route, stub, hooks=[_hook(kind, lambda _: _marker.set("set"))], tools=[lookup])
        return _turn(agent, mode), _marker.get()

    answer, after = contextvars.copy_context().run(turn)
    assert (answer, seen) == ("hello", ["set"])
    assert after == ("set" if mode == "chat" else "unset")  # asyncio.run() isolates achat()


def test_hook_may_run_another_agent_with_hooks(stub):
    """Each nested turn needs a loop of its own while the outer one waits."""
    inner = _agent("openai_client", stub, hooks=[redact])
    answers = []
    outer = _agent("openai_client", stub, hooks=[_hook("wrap", lambda _: answers.append(inner.chat("s3cret")))])
    assert outer.chat("go") == "hello"
    assert answers == ["hello"]
    assert "s3cret" not in str(REQUESTS)


def test_sync_turns_with_hooks_reuse_one_loop_thread(stub):
    agent = _agent("openai_client", stub, hooks=[redact])
    agent.chat("one")
    before = {t for t in threading.enumerate() if t.name == "praisonai-turn-loop"}
    agent.chat("two")
    assert {t for t in threading.enumerate() if t.name == "praisonai-turn-loop"} == before


def test_sync_turn_with_hooks_works_inside_a_running_loop(stub):
    async def handler():
        return _agent("openai_client", stub, hooks=[redact]).chat("go")

    assert asyncio.run(handler()) == "hello"


@pytest.mark.parametrize("raised_in", ["hook", "wait"])
def test_interrupt_ends_a_sync_turn_with_hooks(stub, raised_in):
    """Ctrl-C while a hook runs, or while the caller waits for the provider."""
    def interrupt(_request):
        if raised_in == "hook":
            raise KeyboardInterrupt
        threading.Timer(0.3, os.kill, (os.getpid(), signal.SIGINT)).start()

    STATE["delay"] = 2.0 if raised_in == "wait" else 0.0
    agent = _agent("openai_client", stub, hooks=[_hook("before", interrupt)])
    started = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        agent.chat("go")
    assert time.monotonic() - started < 1.5


# --- a wrapper cannot retry past the end of the turn ---------------------------------------

def _retry(errors, swallow=False):
    @wrap_model_call
    def retry(request, call_next):
        for _ in range(3):
            try:
                return call_next(request)
            except Exception as error:
                errors.append(error)
        if swallow:
            return "made up"
        raise RuntimeError("All retries failed") from errors[-1]
    return retry


@pytest.mark.parametrize("swallow", [False, True], ids=["raises", "answers"])
@pytest.mark.parametrize("mode,route", [c for c in NOT_STREAM if "litellm" in c.values[1]])
def test_wrapper_cannot_hide_a_spent_budget(stub, mode, route, swallow):
    agent = _agent(route, stub, llm="openai/gpt-4o-mini-2024-07-18", hooks=[_retry([], swallow)],
                   execution=ExecutionConfig(max_budget=1e-9))
    with pytest.raises(BudgetExceededError):
        _turn(agent, mode)
    assert len(REQUESTS) == 1


@pytest.mark.parametrize("error", [
    BudgetExceededError("spent", budget_type="cost", limit=1, used=2),
    InterruptedError("stopped"), asyncio.CancelledError()], ids=lambda e: type(e).__name__)
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
def test_wrapper_gets_no_second_send_after_the_turn_ended(stub, error, asynchronous, stream):
    sends = []

    def send(**_params):
        sends.append(1)
        raise error

    async def asend(**_params):
        send()

    middleware = _agent("openai_client", stub, hooks=[_retry([], swallow=True)])._model_middleware()
    params = {"messages": [{"role": "user", "content": "go"}], "stream": stream}
    with pytest.raises(type(error)):
        if asynchronous:
            asyncio.run(middleware.acompletion(asend, **params))
        else:
            middleware.completion(send, **params)
    assert sends == [1]


# --- a failed hook never costs another request ----------------------------------------------

@pytest.mark.parametrize("error", [
    ValueError("could not decode json"), RuntimeError("audit db: connection timed out"),
    ConnectionRefusedError("connection refused")], ids=["json", "timeout", "refused"])
@pytest.mark.parametrize("kind,requests", [("before", 0), ("wrap", 0), ("after", 1)])
@pytest.mark.parametrize("mode,route", _cells())
def test_failed_hook_sends_nothing_again(stub, mode, route, kind, requests, error):
    if mode == "stream" and kind == "wrap":
        pytest.skip("wrap_model_call is not applied to a live stream")
    calls = []

    def fail_once(_value):
        calls.append(1)
        if len(calls) == 1:
            raise error

    agent = _agent(route, stub, hooks=[_hook(kind, fail_once)])
    agent.fallback_models = ["gpt-4o"]
    STATE["tool_rounds"] = 0
    try:
        answer = _turn(agent, mode)
    except type(error):
        assert mode == "stream" and kind == "after"  # the text was already delivered
    else:
        assert not answer
    assert len(REQUESTS) == requests


def test_provider_error_reported_by_a_wrapper_is_still_the_providers(stub):
    """A wrapper that gave up on a dead provider leaves the fallback model to the agent."""
    from praisonaiagents.llm.error_classifier import classify_llm_error

    attempts = []

    def send(**_params):
        attempts.append(1)
        raise ConnectionRefusedError("connection refused")

    middleware = _agent("openai_client", stub, hooks=[_retry([])])._model_middleware()
    with pytest.raises(RuntimeError) as caught:
        middleware.completion(send, messages=[{"role": "user", "content": "go"}])
    assert len(attempts) == 3
    assert classify_llm_error(caught.value, provider="openai", model="m").should_fallback_model


# --- a paused stream holds no context ---------------------------------------------------------

@pytest.fixture
def speaking_tool_rounds(monkeypatch):
    """The model says something before it calls the tool, so the stream pauses mid-turn."""
    reply, output = contract._chat_reply, contract._responses_output

    def chat_reply(request):
        message, finish = reply(request)
        if message.get("tool_calls"):
            message["content"] = "thinking "
        return message, finish

    def responses_output(request):
        items = output(request)
        if items[0]["type"] == "function_call":
            items = [{"type": "message", "id": "m0", "status": "completed", "role": "assistant", "content": [
                {"type": "output_text", "text": "thinking ", "annotations": []}]}, *items]
        return items

    monkeypatch.setattr(contract, "_chat_reply", chat_reply)
    monkeypatch.setattr(contract, "_responses_output", responses_output)


def _each_step_in_its_own_context(stream):
    """Drive a stream as an ASGI server drives a sync generator."""
    end = object()
    while (chunk := contextvars.copy_context().run(next, stream, end)) is not end:
        yield chunk


@pytest.mark.usefixtures("speaking_tool_rounds")
@pytest.mark.parametrize("route", ROUTES)
def test_stream_keeps_hooks_and_usage_when_each_step_has_its_own_context(stub, route):
    agent = _agent(route, stub, hooks=[redact], tools=[_lookup])
    chunks = _each_step_in_its_own_context(agent.iter_stream("my s3cret"))
    assert "".join(chunks) == "thinking hello"
    assert len(REQUESTS) == 2 and "s3cret" not in str(REQUESTS)
    assert agent._llm_call_count == 2
    assert agent._total_tokens_in > 0


@pytest.mark.usefixtures("speaking_tool_rounds")
@pytest.mark.parametrize("route", ROUTES)
def test_interleaved_streams_keep_their_own_hooks_and_usage(stub, route):
    guarded = _agent(route, stub, hooks=[redact], tools=[_lookup])
    plain = _agent(route, stub, tools=[_lookup])
    list(itertools.zip_longest(guarded.iter_stream("GUARDED s3cret"), plain.iter_stream("PLAIN s3cret")))
    assert len(REQUESTS) == 4
    assert all(("s3cret" in str(request)) == ("PLAIN" in str(request)) for _, request in REQUESTS)
    assert (guarded._llm_call_count, plain._llm_call_count) == (2, 2)


@pytest.mark.usefixtures("speaking_tool_rounds")
@pytest.mark.parametrize("route", ROUTES)
def test_durable_stream_ends_well_when_each_step_has_its_own_context(stub, route, tmp_path, monkeypatch):
    from praisonaiagents.agent.durable import get_durable_run

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    runs = []

    def lookup(query: str) -> str:
        """Look something up."""
        runs.append(get_durable_run())
        return "found"

    agent = _agent(route, stub, tools=[lookup], execution=ExecutionConfig(durable=True))
    assert "".join(_each_step_in_its_own_context(agent.iter_stream("go"))) == "thinking hello"
    assert [run.run_id for run in runs] == [agent._last_durable_run_id]
    assert get_durable_run() is None


@pytest.mark.usefixtures("speaking_tool_rounds")
@pytest.mark.parametrize("route", ROUTES)
def test_stream_keeps_its_cancel_token_when_each_step_has_its_own_context(stub, route):
    class Token:
        reason = "user"
        cancelled = False

        def is_set(self):
            return self.cancelled

    token, out = Token(), []

    def lookup(query: str) -> str:
        """Look something up."""
        token.cancelled = True
        return "found"

    agent = _agent(route, stub, tools=[lookup])
    try:
        out.extend(_each_step_in_its_own_context(agent.iter_stream("go", cancel_token=token)))
    except InterruptedError:
        pass
    assert "hello" not in "".join(out)
    assert len(REQUESTS) == 1


@pytest.mark.parametrize("route", ROUTES)
def test_paused_stream_leaves_the_callers_context_alone(stub, route):
    from praisonaiagents.llm._model_middleware import _bound
    from praisonaiagents.llm.llm import _agent_request_limiter, _usage_sink

    stream = _agent(route, stub, hooks=[redact]).iter_stream("go")
    next(stream)
    assert [var.get() for var in (_bound, _usage_sink, _agent_request_limiter)] == [None] * 3
    stream.close()


# --- guardrails on tools -------------------------------------------------------------------------

@pytest.mark.parametrize("scope", ["tool", "agent"])
@pytest.mark.parametrize("mode,route", _cells())
def test_tool_guardrail_requests_pass_through_the_hooks(stub, monkeypatch, mode, route, scope):
    reply = contract._chat_reply
    monkeypatch.setattr(contract, "_chat_reply", lambda request: (
        ({"role": "assistant", "content": "PASS"}, "stop") if not request.get("tools") else reply(request)))
    judge, judged = LLMGuardrail("no secrets", llm=_judge_llm(stub)), []

    @before_model
    def observe(request):
        judged.append(request.model)
        return request

    per_tool = {"input_guardrails": [judge], "output_guardrails": [judge]} if scope == "tool" else {}

    @tool(**per_tool)
    def lookup(query: str) -> str:
        """Look something up."""
        return "token s3cret"

    agent = _agent(route, stub, hooks=[redact, observe], tools=[lookup])
    if scope == "agent":
        agent._tool_call_guardrails = agent._tool_result_guardrails = [judge]
    assert _turn(agent, mode, "s3cret") == "hello"
    assert judged.count("openai/judge") == 2
    assert "s3cret" not in str(REQUESTS)


def _judge_llm(base):
    return {"model": "openai/judge", "base_url": base, "api_key": "sk-local-fake"}
