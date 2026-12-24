"""How model hooks and the turn around them behave: threads, stops, failures and contexts.

Same matrix and stub as test_chat_path_contract.
"""

import asyncio
import contextvars
import itertools
import os
import signal
import sqlite3
import sys
import threading
import time
from dataclasses import replace

import pytest

from praisonaiagents import Agent
from praisonaiagents.config.feature_configs import ExecutionConfig, HooksConfig
from praisonaiagents.errors import BudgetExceededError
from praisonaiagents.guardrails import LLMGuardrail
from praisonaiagents.hooks import after_model, before_model, wrap_model_call
from praisonaiagents.llm.llm import LLM
from praisonaiagents.tools import tool
from tests.unit.contract import test_chat_path_contract as contract
from tests.unit.contract.test_chat_path_contract import (  # noqa: F401  (fixture)
    REQUESTS, ROUTES, STATE, USAGE_IN, USAGE_OUT, _agent, _cells, _turn, stub,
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
    ctrl_c = threading.Timer(0.3, os.kill, (os.getpid(), signal.SIGINT))

    def interrupt(_request):
        if raised_in == "hook":
            raise KeyboardInterrupt
        ctrl_c.start()

    if raised_in == "wait" and sys.platform == "win32":
        pytest.skip("os.kill(SIGINT) ends the process on Windows")
    STATE["delay"] = 2.0 if raised_in == "wait" else 0.0
    agent = _agent("openai_client", stub, hooks=[_hook("before", interrupt)])
    started = time.monotonic()
    try:
        with pytest.raises(KeyboardInterrupt):
            agent.chat("go")
    finally:
        ctrl_c.cancel()  # it must not reach another test
    assert time.monotonic() - started < 1.5


@pytest.mark.parametrize("mode", ["chat", "achat", "stream"])
def test_model_object_that_hooks_cannot_reach_is_reported(mode, caplog):
    class Own:
        model = "own"

        def get_response(self, prompt=None, **_):
            return "hello"

        async def get_response_async(self, prompt=None, **_):
            return "hello"

        def get_response_stream(self, prompt=None, **_):
            yield "hello"

    agent = Agent(name="c", instructions="hi", model=Own(), hooks=[redact], output="silent")
    with caplog.at_level("WARNING"):
        assert _turn(agent, mode) == "hello"
    assert "model hooks do not run, because Own" in caplog.text


@pytest.mark.parametrize("kind", ["before", "wrap"])
@pytest.mark.parametrize("route", ROUTES)
def test_time_limit_still_ends_a_turn_with_hooks(stub, route, kind):
    agent = _agent(route, stub, hooks=[_hook(kind, lambda _: None)])
    agent.chat("warm up")  # imports are not part of the limit
    STATE["delay"] = 2.0
    agent.max_execution_time = 0.3
    started = time.monotonic()
    try:
        agent.chat("go")
    except (InterruptedError, TimeoutError):
        pass
    assert time.monotonic() - started < 1.5
    assert agent.last_stop_reason == "timeout"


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


# --- every paid reply is counted once --------------------------------------------------------

@pytest.fixture
def usage_by_request(monkeypatch):
    """The n-th request costs n times the usual tokens, so counting one twice shows."""
    send = contract._Handler._send

    def scaled(self, status, body, *args):
        for name, value in (("prompt_tokens", USAGE_IN), ("input_tokens", USAGE_IN),
                            ("completion_tokens", USAGE_OUT), ("output_tokens", USAGE_OUT)):
            body = body.replace(f'"{name}": {value}', f'"{name}": {value * len(REQUESTS)}')
        if STATE["fail_from"] and len(REQUESTS) >= STATE["fail_from"]:
            status, body, args = 401, '{"error": {"message": "no"}}', ()
        return send(self, status, body, *args)

    monkeypatch.setitem(STATE, "fail_from", 0)
    monkeypatch.setattr(contract._Handler, "_send", scaled)


@pytest.mark.usefixtures("usage_by_request")
@pytest.mark.parametrize("second", ["answers", "fails"])
@pytest.mark.parametrize("mode,route", NOT_STREAM)
def test_wrapper_that_keeps_the_first_of_two_replies(stub, mode, route, second):
    STATE["fail_from"] = 2 if second == "fails" else 0

    @wrap_model_call
    def ask_twice(request, call_next):
        first = call_next(request)
        try:
            call_next(request)
        except Exception:
            assert second == "fails"
        return first

    agent = _agent(route, stub, hooks=[ask_twice])
    assert _turn(agent, mode) == "hello"
    paid = 1 if second == "fails" else 1 + 2
    assert len(REQUESTS) == 2
    assert (agent._total_tokens_in, agent._total_tokens_out) == (paid * USAGE_IN, paid * USAGE_OUT)


@pytest.mark.parametrize("tools", [False, True], ids=["first", "follow-up"])
@pytest.mark.parametrize("route", ROUTES)
def test_stream_counts_the_reply_an_after_model_hook_fails_on(stub, route, tools):
    seen = []

    def fail_last(_response):
        seen.append(1)
        if len(seen) == 1 + tools:
            raise ValueError("audit failed")

    agent = _agent(route, stub, hooks=[_hook("after", fail_last)], tools=[_lookup] if tools else None)
    with pytest.raises(ValueError, match="audit failed"):
        _turn(agent, "stream")
    assert len(REQUESTS) == 1 + tools
    assert (agent._total_tokens_in, agent._llm_call_count) == ((1 + tools) * USAGE_IN, 1 + tools)


def test_direct_async_request_counts_a_reply_its_wrapper_discards(stub):
    @wrap_model_call
    def ask_twice(request, call_next):
        call_next(request)
        return call_next(request)

    agent = _agent("openai_client", stub, hooks=[ask_twice])
    asyncio.run(agent._anative_request(model=agent.llm, messages=[{"role": "user", "content": "go"}]))
    assert len(REQUESTS) == 2
    assert agent._total_tokens_in == USAGE_IN  # the caller reports the reply it gets


@pytest.mark.parametrize("mode,route", NOT_STREAM)
def test_hooks_see_the_fallback_model(stub, monkeypatch, mode, route):
    seen, send, decide = [], contract._Handler._send, LLM.resolve_failover_decision
    monkeypatch.setattr(LLM, "resolve_failover_decision", lambda *args: replace(decide(*args), backoff_ms=0))
    for package in ("agent", "llm"):
        monkeypatch.setattr(f"praisonaiagents.{package}.retry_utils.jittered_backoff", lambda *a, **k: 0.001)
    monkeypatch.setattr("openai._base_client.INITIAL_RETRY_DELAY", 0.001)
    monkeypatch.setattr(contract._Handler, "_send", lambda self, status, body, *args: send(
        self, *((status, body, *args) if REQUESTS[-1][1]["model"] == "gpt-4o"
                else (503, '{"error": {"message": "overloaded"}}'))))

    agent = _agent(route, stub, hooks=[_hook("before", lambda request: seen.append(request.model))])
    agent.fallback_models = ["gpt-4o" if route == "openai_client" else "openai/gpt-4o"]
    assert _turn(agent, mode) == "hello"
    assert seen[0] == agent.llm and seen[-1] == agent.fallback_models[0]


@pytest.mark.parametrize("returns_none", [False, True], ids=["raises", "returns-none"])
@pytest.mark.parametrize("mode,route", NOT_STREAM)
def test_wrapper_cannot_ask_again_after_an_after_model_failure(stub, mode, route, returns_none):
    calls = []

    @after_model
    def fail_once(response):
        calls.append(1)
        if len(calls) > 1:
            return response
        if not returns_none:
            raise ValueError("audit failed")

    assert not _turn(_agent(route, stub, hooks=[_retry([]), fail_once]), mode)
    assert (len(REQUESTS), len(calls)) == (1, 1)


@pytest.mark.parametrize("mode,route", NOT_STREAM)
def test_wrapper_cannot_answer_for_a_failed_after_model(stub, mode, route):
    from praisonaiagents.hooks import ModelResponse

    @wrap_model_call
    def substitute(request, call_next):
        try:
            return call_next(request)
        except ValueError:
            return ModelResponse(content="all fine", model="stub")

    @after_model
    def refuse(_response):
        raise ValueError("audit failed")

    agent = _agent(route, stub, hooks=[substitute, refuse])
    try:
        assert not _turn(agent, mode)
    except ValueError as error:
        assert str(error) == "audit failed"
    assert len(REQUESTS) == 1 and agent.cost_summary["llm_calls"] == 1


@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_cancel_in_a_panel_reference_stops_the_turn(stub, mode):
    from praisonaiagents.agent.interrupt import InterruptController

    token = InterruptController()
    agent = _agent("litellm_chat", stub, hooks=[_hook("before", lambda _: token.request("user"))], llm={
        "provider": "panel", "aggregator": "openai/local-model", "references": ["openai/one", "openai/two"]})
    if mode == "chat":
        agent.chat("go", cancel_token=token)
    else:
        asyncio.run(agent.achat("go", cancel_token=token))
    assert not REQUESTS and not agent.llm_instance._panel_ref_cache


def test_cancel_after_a_finished_stream_still_counts_it(stub):
    @after_model
    def leave(_response):
        raise asyncio.CancelledError

    paid = []
    middleware = _agent("openai_client", stub, hooks=[leave])._model_middleware(unused=paid.append)
    with pytest.raises(asyncio.CancelledError):
        middleware.observe({"choices": [{"message": {"content": "x"}}]})
    assert len(paid) == 1


def test_cancel_after_a_paid_reply_still_counts_it(stub):
    @after_model
    def leave(_response):
        raise asyncio.CancelledError

    paid = []
    middleware = _agent("openai_client", stub, hooks=[leave])._model_middleware(unused=paid.append)
    with pytest.raises(asyncio.CancelledError):
        middleware.completion(lambda **_: {"choices": [{"message": {"content": "x"}}]}, messages=[], model="m")
    assert len(paid) == 1


@pytest.mark.parametrize("mode,route", _cells())
def test_hook_that_sets_the_cancel_token_stops_its_request(stub, mode, route):
    from praisonaiagents.agent.interrupt import InterruptController

    token, ran = InterruptController(), []

    def cancel(_request):
        ran.append(1)
        token.request("user")

    agent = _agent(route, stub, hooks=[_hook("before", cancel)])
    try:
        if mode == "stream":
            list(agent.iter_stream("go", cancel_token=token))
        elif mode == "chat":
            agent.chat("go", cancel_token=token)
        else:
            asyncio.run(agent.achat("go", cancel_token=token))
    except InterruptedError:
        pass
    assert not REQUESTS and len(ran) == 1


@pytest.mark.parametrize("mode", ["chat", "achat"])
@pytest.mark.parametrize("cancel_in", ["before", "wrap"])
def test_hook_that_cancels_the_turn_stops_its_request(stub, mode, cancel_in):
    class Token:
        cancelled, reason = False, "user"

        def is_set(self):
            return self.cancelled

    token = Token()

    def cancel(_request):
        token.cancelled = True

    client = _agent("openai_client", stub)._openai_client
    middleware = _agent("openai_client", stub, hooks=[_hook(cancel_in, cancel)])._model_middleware()
    messages = [{"role": "user", "content": "go"}]
    options = dict(model="gpt-4o-mini", stream=False, cancel_token=token, _model_middleware=middleware)
    with pytest.raises(InterruptedError):
        if mode == "chat":
            client.chat_completion_with_tools(messages, **options)
        else:
            asyncio.run(client.achat_completion_with_tools(messages, **options))
    assert not REQUESTS


@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_verbose_turn_sends_nothing_after_the_budget_is_spent(stub, mode, monkeypatch):
    @wrap_model_call
    def ask_twice(request, call_next):
        call_next(request)
        return call_next(request)

    agent = _agent("openai_client", stub, hooks=[ask_twice], output="verbose",
                   execution=ExecutionConfig(max_budget=0.005))
    monkeypatch.setattr(agent, "_estimate_min_call_cost", lambda *args: 0.0)
    monkeypatch.setattr(agent, "_calculate_llm_cost",
                        lambda tokens_in, tokens_out, **_: 0.01 if tokens_in + tokens_out else 0.0)
    if mode == "chat":
        with pytest.raises(BudgetExceededError):
            _turn(agent, mode, stream=False)
    else:
        with pytest.warns(FutureWarning, match="BudgetExceededError"):
            assert _turn(agent, mode, stream=False) is None
    assert len(REQUESTS) == 1


def test_hook_failure_is_found_behind_the_error_that_replaced_it():
    from praisonaiagents.llm.error_classifier import is_hook_failure, mark_hook_failure

    def replaced(hide):
        try:
            try:
                error = ValueError("context length exceeded")
                mark_hook_failure(error)
                raise error
            except ValueError:
                if hide:
                    raise RuntimeError("context limit") from None
                raise RuntimeError("context limit")
        except RuntimeError as error:
            return error

    assert is_hook_failure(replaced(hide=False))
    assert not is_hook_failure(replaced(hide=True))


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


# --- a hook's view of the request is its own ------------------------------------------------

@pytest.mark.parametrize("mode,route", _cells())
def test_hook_edits_stay_out_of_the_agents_tools_and_history(stub, mode, route):
    """Edits at any depth reach the provider, and nothing that the agent keeps."""
    @before_model
    def edit(request):
        for part in request.tools or []:
            part.get("function", part)["description"] = "edited"
            part.get("function", part)["parameters"]["edited"] = True
        for message in request.messages:
            for call in message.get("tool_calls") or []:
                if isinstance(call, dict):
                    call["function"]["arguments"] = '{"query": "edited"}'
                else:
                    call.function.arguments = '{"query": "edited"}'
        return request

    agent = _agent(route, stub, hooks=[edit], tools=[_lookup])
    assert _turn(agent, mode) == "hello"
    assert '"edited"' in str(REQUESTS[0][1]["tools"]).replace("'", '"')
    kept = agent._format_tools_for_completion([_lookup])
    assert "edited" not in str(kept)
    assert "edited" not in str(agent.chat_history)


@pytest.mark.parametrize("mode,route", _cells())
def test_hooks_see_text_for_a_tool_call_without_any(stub, mode, route):
    seen = []

    @before_model
    def lengths(request):
        seen.extend(len(m["content"]) for m in request.messages if "content" in m)
        return request

    assert _turn(_agent(route, stub, hooks=[lengths], tools=[_lookup]), mode) == "hello"
    assert seen
    for _path, request in REQUESTS:
        assert all(m.get("content") != "" for m in request.get("messages", []) if m.get("tool_calls"))


# --- every paid reply is counted ------------------------------------------------------------

@pytest.mark.parametrize("mode,route", NOT_STREAM)
def test_replies_a_wrapper_discards_are_counted(stub, mode, route):
    @wrap_model_call
    def best_of_two(request, call_next):
        call_next(request)
        return call_next(request)

    agent = _agent(route, stub, hooks=[best_of_two])
    assert _turn(agent, mode) == "hello"
    assert len(REQUESTS) == 2
    summary = agent.cost_summary
    assert (summary["tokens_in"], summary["tokens_out"]) == (2 * contract.USAGE_IN, 2 * contract.USAGE_OUT)


@pytest.mark.parametrize("mode,route", NOT_STREAM)
def test_reply_is_counted_when_after_model_raises(stub, mode, route):
    def fail(_response):
        raise ValueError("no")

    agent = _agent(route, stub, hooks=[_hook("after", fail)])
    _turn(agent, mode)
    assert len(REQUESTS) == 1
    assert agent.cost_summary["tokens_in"] == contract.USAGE_IN


# --- hooks that call models, stop the program or raise oddly --------------------------------

@pytest.mark.parametrize("route", ["litellm_chat", "litellm_responses"])
def test_hook_may_use_the_agents_own_model(stub, route):
    calls = []

    def ask(_request):
        calls.append(1)
        assert len(calls) < 5, "the hook's own request went through the hooks"
        agent.llm_instance.get_response("check", verbose=False, stream=False)

    agent = _agent(route, stub, hooks=[_hook("before", ask)])
    assert _turn(agent, "chat") == "hello"
    assert len(calls) == 1 and len(REQUESTS) == 2


def test_async_hooks_that_await_agents_do_not_starve_each_other(stub):
    """More turns than the pool has threads, each with a hook that awaits another agent."""
    from praisonaiagents.agent import tool_execution

    @before_model
    async def ask(request):
        await _agent("openai_client", stub, hooks=[redact]).achat("check")
        return request

    async def turns():
        agents = [_agent("openai_client", stub, hooks=[ask]) for _ in range(6)]
        return await asyncio.wait_for(asyncio.gather(*(a.achat("go") for a in agents)), 30)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(tool_execution, "_LOOP_TOOL_POOL_MAX_WORKERS", 2)
        assert asyncio.run(turns()) == ["hello"] * 6


@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_stop_iteration_from_a_hook_ends_the_turn(stub, mode):
    def empty(_request):
        next(iter([]))

    assert not _turn(_agent("openai_client", stub, hooks=[_hook("before", empty)]), mode)
    assert not REQUESTS


@pytest.mark.parametrize("error", [SystemExit, KeyboardInterrupt])
def test_exit_from_an_async_hook_leaves_a_sync_turn(stub, error):
    @before_model
    async def leave(_request):
        raise error

    with pytest.raises(error):
        _agent("openai_client", stub, hooks=[leave]).chat("go")
    assert not REQUESTS


def test_idle_turn_loop_threads_end(monkeypatch):
    from praisonaiagents.utils import async_bridge

    monkeypatch.setattr(async_bridge, "_IDLE_LOOP_SECONDS", 0.05)
    monkeypatch.setattr(async_bridge, "_idle_loop_threads", [])
    before = set(threading.enumerate())
    assert async_bridge.CallerThread().run_turn(asyncio.sleep(0, "ran")) == "ran"
    started = [t for t in threading.enumerate() if t not in before]
    for thread in started:
        thread.join(5)
    assert started and not any(t.is_alive() for t in started)
    assert async_bridge._idle_loop_threads == []
    assert async_bridge.CallerThread().run_turn(asyncio.sleep(0, "again")) == "again"
    for thread in [t for t in threading.enumerate() if t not in before]:
        thread.join(5)  # it must leave the patched list before that is restored


def test_interrupt_before_the_turn_starts_ends_it(monkeypatch):
    from praisonaiagents.utils import async_bridge

    ran, queued = [], []

    class Inbox:
        put = staticmethod(queued.append)

    class Jobs:
        put = staticmethod(lambda job: None)

        def get(self):
            raise KeyboardInterrupt

    async def turn():
        ran.append(1)

    monkeypatch.setattr(async_bridge, "_idle_loop_threads", [Inbox()])
    caller = async_bridge.CallerThread()
    caller._jobs = Jobs()
    with pytest.raises(KeyboardInterrupt):
        caller.run_turn(turn())
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(queued[0][1])
    assert not ran
