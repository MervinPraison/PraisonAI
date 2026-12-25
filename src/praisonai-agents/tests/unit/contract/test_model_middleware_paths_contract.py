"""Model middleware (``hooks=[...]``) on every chat path, around every model request.

``HooksConfig(on_step=...)`` promises "one model call", ``ModelRequest`` is "request data
for model calls": a tool turn makes several. Same matrix and stub as
test_chat_path_contract.
"""

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor

import pytest

from praisonaiagents.config.feature_configs import HooksConfig
from praisonaiagents.hooks import ModelResponse, after_model, before_model, wrap_model_call
from praisonaiagents.streaming.events import StreamEventType
from tests.unit.contract.test_chat_path_contract import (  # noqa: F401  (fixture)
    REQUESTS, STATE, _agent, _cells, _tool_outputs, _turn, stub,
)

NOT_STREAM = [c for c in _cells() if c.values[0] != "stream"]
STREAM = [c for c in _cells() if c.values[0] == "stream"]


def _lookup_returning(text, calls=None):
    def lookup(query: str) -> str:
        """Look something up."""
        if calls is not None:
            calls.append(query)
        return text
    return lookup


@before_model
def redact(request):
    for message in request.messages:
        if isinstance(message.get("content"), str):
            message["content"] = message["content"].replace("s3cret", "[redacted]")
    return request


@pytest.mark.parametrize("mode,route", _cells())
def test_before_model_covers_every_request_of_a_tool_turn(stub, mode, route):
    STATE["tool_rounds"] = 2
    agent = _agent(route, stub, hooks=[redact], tools=[_lookup_returning("token s3cret")])
    assert _turn(agent, mode, "my key is s3cret") == "hello"
    assert len(REQUESTS) == 3
    assert "s3cret" not in str(REQUESTS)
    assert "[redacted]" in _tool_outputs()[-1]
    # The conversation keeps what was said, so a later turn is redacted by the hook, not by luck.
    assert agent.chat_history[0]["content"] == "my key is s3cret"
    assert _turn(agent, mode, "again") == "hello"
    assert "s3cret" not in str(REQUESTS)


@pytest.mark.parametrize("mode,route", _cells())
def test_added_message_is_sent_once_per_request(stub, mode, route):
    """The documented ``request.messages.append(...)`` does not pile up over the rounds."""
    @before_model
    def add_context(request):
        request.messages.append({"role": "user", "content": "EXTRA"})
        return request

    STATE["tool_rounds"] = 2
    agent = _agent(route, stub, hooks=[add_context], tools=[_lookup_returning("found")])
    assert _turn(agent, mode) == "hello"
    assert [str(request).count("EXTRA") for _, request in REQUESTS] == [1, 1, 1]
    assert "EXTRA" not in str(agent.chat_history)


@pytest.mark.parametrize("mode,route", _cells())
def test_on_step_fires_for_every_model_call(stub, mode, route):
    steps = []
    agent = _agent(route, stub, hooks=HooksConfig(on_step=steps.append), tools=[_lookup_returning("found")])
    assert _turn(agent, mode) == "hello"
    assert [step.content for step in steps] == ["", "hello"]


@pytest.mark.parametrize("asynchronous", [False, True], ids=["def", "async-def"])
@pytest.mark.parametrize("mode,route", NOT_STREAM)
@pytest.mark.parametrize("fresh", [False, True], ids=["same-object", "new-object"])
def test_after_model_rewrite_is_the_answer_and_keeps_tool_calls(stub, mode, route, fresh, asynchronous):
    def shout(response):
        if fresh:
            return ModelResponse(content=response.content.upper(), model=response.model)
        response.content = response.content.upper()
        return response

    async def ashout(response):
        await asyncio.sleep(0)
        return shout(response)

    calls = []
    agent = _agent(route, stub, hooks=[after_model(ashout if asynchronous else shout)],
                   tools=[_lookup_returning("found", calls)])
    assert _turn(agent, mode) == "HELLO"
    assert len(calls) == 1 and len(REQUESTS) == 2
    assert agent.chat_history[-1]["content"] == "HELLO"


@pytest.mark.parametrize("mode,route", NOT_STREAM)
def test_wrap_model_call_may_skip_retry_and_rewrite(stub, mode, route):
    @wrap_model_call
    def skip(request, call_next):
        return ModelResponse(content="cached", model=request.model)

    agent = _agent(route, stub, hooks=[skip], tools=[_lookup_returning("found")])
    assert (_turn(agent, mode), REQUESTS) == ("cached", [])
    assert agent.chat_history[-1]["content"] == "cached"

    @wrap_model_call
    def twice(request, call_next):
        call_next(request)
        response = call_next(request)
        response.content += "!"
        return response

    calls = []
    agent = _agent(route, stub, hooks=[twice], tools=[_lookup_returning("found", calls)])
    assert _turn(agent, mode) == "hello!"
    assert len(REQUESTS) == 4, "each of the two requests is sent twice"
    assert len(calls) == 1, "retrying a request never replays its tools"


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("mode,route", [c for c in NOT_STREAM if "litellm" in c.values[1]])
def test_llm_that_streams_inside_chat_is_rewritten_too(stub, mode, route, stream):
    """``get_response(stream=True)`` returns text, so a rewrite must reach it."""
    @after_model
    def shout(response):
        response.content = response.content.upper()
        return response

    deltas = []

    def events(event):
        if event.type in (StreamEventType.FIRST_TOKEN, StreamEventType.DELTA_TEXT):
            deltas.append(event.content)

    agent = _agent(route, stub, hooks=[shout, redact], tools=[_lookup_returning("s3cret")])
    llm = agent.llm_instance
    options = dict(prompt="go s3cret", stream=stream, verbose=False, tools=agent.tools,
                   stream_callback=events, emit_events=True)
    with agent._llm_usage_sink(llm):
        if mode == "chat":
            result = llm.get_response(execute_tool_fn=agent.execute_tool, **options)
        else:
            result = asyncio.run(llm.get_response_async(execute_tool_fn=agent.execute_tool_async, **options))
    assert result == "HELLO"
    assert [bool(request.get("stream")) for _, request in REQUESTS] == [stream] * 2
    assert "s3cret" not in str(REQUESTS)


@pytest.mark.parametrize("bad", ["raises", "returns-none"])
@pytest.mark.parametrize("mode,route", _cells())
def test_failing_before_model_sends_nothing(stub, mode, route, bad):
    @before_model
    def broken(request):
        if bad == "raises":
            raise ValueError("no policy loaded")

    agent = _agent(route, stub, hooks=[broken])
    assert _turn(agent, mode) in (None, "")
    assert REQUESTS == []
    assert agent.last_stop_reason == "error"
    expected = "no policy loaded" if bad == "raises" else "'broken' returned None"
    assert expected in str(agent._last_error)


@pytest.mark.parametrize("mode,route", _cells())
def test_failing_after_model_fails_the_turn(stub, mode, route):
    @after_model
    def broken(response):
        raise ValueError("cannot audit")

    agent = _agent(route, stub, hooks=[broken])
    try:
        result = _turn(agent, mode)
    except ValueError as error:  # a stream that already delivered text raises
        assert mode == "stream" and "cannot audit" in str(error)
    else:
        assert not result and "cannot audit" in str(agent._last_error)


@pytest.mark.parametrize("mode,route", STREAM)
def test_stream_says_what_it_cannot_honour(stub, mode, route, caplog):
    entered = []

    @wrap_model_call
    def guard(request, call_next):
        entered.append(request)
        return call_next(request)

    @after_model
    def shout(response):
        response.content = response.content.upper()
        return response

    agent = _agent(route, stub, hooks=[guard, shout])
    with caplog.at_level(logging.WARNING):
        assert _turn(agent, mode) == "hello"
    assert "wrap_model_call middleware is not applied to streamed responses" in caplog.text
    assert "an after_model change is not applied to streamed responses" in caplog.text
    assert entered == []
    assert agent.chat_history[-1]["content"] == "hello"


@pytest.mark.parametrize("mode,route", STREAM)
def test_stream_with_observers_does_not_warn(stub, mode, route, caplog):
    with caplog.at_level(logging.WARNING):
        assert _turn(_agent(route, stub, hooks=[redact, after_model(lambda r: r)]), mode) == "hello"
    assert "not applied" not in caplog.text


@pytest.mark.parametrize("mode,route", _cells())
def test_no_hooks_no_middleware(stub, mode, route, monkeypatch):
    from praisonaiagents.llm import _model_middleware

    def unexpected(*args, **kwargs):
        raise AssertionError("built without hooks")

    monkeypatch.setattr(_model_middleware.ModelMiddleware, "__init__", unexpected)
    assert _turn(_agent(route, stub), mode) == "hello"


@pytest.mark.parametrize("route", ["openai_client", "litellm_chat", "litellm_responses"])
def test_concurrent_turns_keep_their_own_requests(stub, route):
    """More turns than default-executor threads, on one agent."""
    seen = []

    @before_model
    def tag(request):
        seen.append(request.messages[-1]["content"])
        request.messages[-1]["content"] += " tagged"
        return request

    @wrap_model_call
    def through(request, call_next):
        return call_next(request)

    STATE["delay"] = 0.05
    agents = [_agent(route, stub, hooks=[tag, through]) for _ in range(2)]

    async def main():
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(1))
        return await asyncio.gather(*(agents[i % 2].achat(f"q{i}") for i in range(6)))

    assert asyncio.run(asyncio.wait_for(main(), 30)) == ["hello"] * 6
    assert sorted(seen) == [f"q{i}" for i in range(6)]
    assert all(str(request).count(" tagged") == 1 for _, request in REQUESTS)


@pytest.mark.parametrize("route", ["openai_client", "litellm_chat"])
def test_cancelled_turn_is_not_retried_by_a_wrapper(stub, route):
    attempts = []

    @wrap_model_call
    def stubborn(request, call_next):
        for _ in range(3):
            attempts.append(1)
            try:
                return call_next(request)
            except Exception:
                pass
        raise RuntimeError("gave up")

    STATE["delay"] = 0.3
    agent = _agent(route, stub, hooks=[stubborn])

    async def main():
        turn = asyncio.create_task(agent.achat("go"))
        while not REQUESTS:
            await asyncio.sleep(0.01)
        turn.cancel()
        with pytest.raises(asyncio.CancelledError):
            await turn

    asyncio.run(asyncio.wait_for(main(), 20))
    assert len(REQUESTS) == 1


def test_scripted_model_runs_the_middleware():
    from praisonaiagents import Agent
    from praisonaiagents.model_harness import ScriptedModel

    @after_model
    def shout(response):
        response.content = response.content.upper()
        return response

    model = ScriptedModel(script=["hello"])
    agent = Agent(instructions="hi", llm=model, hooks=[redact, shout], output="silent")
    assert agent.chat("s3cret") == "HELLO"
    assert "s3cret" not in str(model.requests)


@pytest.mark.parametrize("mode,route", _cells())
def test_hooked_turn_keeps_its_tool_exchange_in_history(stub, mode, route):
    """Hooks run once per request, and the next turn still sees the call and its result."""
    ran = []

    @before_model
    def before(request):
        ran.append("before")
        return request

    @after_model
    def after(response):
        ran.append("after")
        if mode != "stream":
            response.content = response.content.upper()
        return response

    @wrap_model_call
    def wrap(request, call_next):
        ran.append("wrap")
        return call_next(request)

    hooks = [before, after] if mode == "stream" else [before, after, wrap]
    agent = _agent(route, stub, hooks=hooks, tools=[_lookup_returning("found")])
    answer = "hello" if mode == "stream" else "HELLO"
    assert _turn(agent, mode) == answer
    assert len(REQUESTS) == 2
    assert {name: ran.count(name) for name in set(ran)} == {
        name: 2 for name in ("before", "after", "wrap")[:len(hooks)]}
    assert [m["role"] for m in agent.chat_history] == ["user", "assistant", "tool", "assistant"]
    assert agent.chat_history[-1]["content"] == answer
    REQUESTS.clear()
    _turn(agent, mode, "again")
    assert len(REQUESTS) == 1  # the stub asks for lookup again when it gets no earlier result
    assert _tool_outputs() == [agent.chat_history[2]["content"]] and "found" in _tool_outputs()[0]
    assert "call_1" in str(REQUESTS[0][1])
