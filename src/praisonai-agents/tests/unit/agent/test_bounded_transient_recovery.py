"""Bounded in-turn recovery after retries and fallbacks are exhausted.

The final tier is opt-in through ``RetryBackoffConfig.recovery_cycles``.  It
must only park a live turn for a retryable transport/5xx failure that happened
before any answer text streamed, and only after the ordinary retry budget and
the fallback chain are spent.  All other paths keep their existing error
behaviour.
"""

import asyncio
import json
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from praisonaiagents import Agent
from praisonaiagents.agent.retry_utils import RetryBackoffConfig
from praisonaiagents.errors import LLMError
from praisonaiagents.streaming.events import StreamEvent, StreamEventType


@pytest.fixture(autouse=True)
def _isolated_home(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


def _fast_config(**overrides):
    values = dict(
        base_delay=0.001,
        max_delay=0.002,
        jitter_ratio=0.0,
        max_retries=1,
        recovery_cycles=2,
        recovery_backoff=(0.001,),
        recovery_max_wait=0.01,
    )
    values.update(overrides)
    return RetryBackoffConfig(**values)


def _agent(config=None, **kwargs):
    return Agent(
        name="recovery-test",
        instructions="Be helpful",
        retry=config if config is not None else _fast_config(),
        output="silent",
        **kwargs,
    )


def _transient(message="503 Service Unavailable"):
    return LLMError(message, is_retryable=True)


def test_transient_recovery_reenters_and_returns_answer():
    agent = _agent()
    calls = {"n": 0}
    retry_events = []

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] <= 2:  # initial attempt + configured retry
            raise _transient()
        return "recovered answer"

    agent._execute_unified_chat_completion = flaky
    agent.stream_emitter.add_callback(retry_events.append)

    result = agent._chat_completion_with_retry(
        [{"role": "user", "content": "hi"}]
    )

    assert result == "recovered answer"
    assert calls["n"] == 3
    recovery_events = [
        e for e in retry_events if e.metadata.get("reason") == "provider_outage"
    ]
    assert len(recovery_events) == 1
    assert recovery_events[0].type == StreamEventType.RETRY
    assert recovery_events[0].metadata["attempt"] == 1
    assert recovery_events[0].metadata["max_attempts"] == 2


def test_recovery_is_off_by_default():
    agent = _agent(_fast_config(recovery_cycles=0))
    calls = {"n": 0}

    def always_transient(*args, **kwargs):
        calls["n"] += 1
        raise _transient()

    agent._execute_unified_chat_completion = always_transient

    with pytest.raises(LLMError):
        agent._chat_completion_with_retry([{"role": "user", "content": "hi"}])

    assert calls["n"] == 2  # initial attempt + one ordinary retry, no extra parks


def test_non_transient_error_is_not_parked():
    agent = _agent(_fast_config(max_retries=0))
    calls = {"n": 0}

    def bad_request(*args, **kwargs):
        calls["n"] += 1
        raise LLMError("400 Bad Request", is_retryable=False)

    agent._execute_unified_chat_completion = bad_request

    with pytest.raises(LLMError):
        agent._chat_completion_with_retry([{"role": "user", "content": "hi"}])

    assert calls["n"] == 1


def test_rate_limit_is_not_treated_as_transport_outage():
    agent = _agent(_fast_config(max_retries=0))
    calls = {"n": 0}

    def rate_limited(*args, **kwargs):
        calls["n"] += 1
        raise LLMError("rate limit exceeded (429)", is_retryable=True)

    agent._execute_unified_chat_completion = rate_limited

    with pytest.raises(LLMError):
        agent._chat_completion_with_retry([{"role": "user", "content": "hi"}])

    assert calls["n"] == 1


def test_partial_answer_blocks_recovery():
    agent = _agent(_fast_config(max_retries=0))
    calls = {"n": 0}
    streamed = []

    def fails_after_delta(*args, **kwargs):
        calls["n"] += 1
        callback = kwargs.get("stream_callback")
        callback(StreamEvent(type=StreamEventType.DELTA_TEXT, content="partial"))
        raise _transient()

    agent._execute_unified_chat_completion = fails_after_delta

    with pytest.raises(LLMError):
        agent._chat_completion_with_retry(
            [{"role": "user", "content": "hi"}], stream_callback=streamed.append
        )

    assert calls["n"] == 1
    assert streamed[0].content == "partial"


def test_recovery_cycles_exhausted_raises_last_error():
    agent = _agent(_fast_config(max_retries=0, recovery_cycles=2))
    calls = {"n": 0}
    retry_events = []

    def always_transient(*args, **kwargs):
        calls["n"] += 1
        raise _transient()

    agent._execute_unified_chat_completion = always_transient
    agent.stream_emitter.add_callback(retry_events.append)

    with pytest.raises(LLMError, match="503"):
        agent._chat_completion_with_retry([{"role": "user", "content": "hi"}])

    assert calls["n"] == 3  # initial attempt + 2 recovery cycles
    recovery_events = [
        e for e in retry_events if e.metadata.get("reason") == "provider_outage"
    ]
    assert [e.metadata["attempt"] for e in recovery_events] == [1, 2]


def test_recovery_waits_for_fallback_chain_exhaustion():
    config = _fast_config(max_retries=0, recovery_cycles=1)
    calls = {"n": 0}

    def first_fails_then_succeeds(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise _transient()
        return "ok"

    agent = _agent(config, fallback_models=["openai/gpt-4o"])
    agent._execute_unified_chat_completion = first_fails_then_succeeds

    # A fallback entry is still available: the ordinary fallback path owns the
    # retry, so recovery must not start early.
    with pytest.raises(LLMError):
        agent._chat_completion_with_retry(
            [{"role": "user", "content": "hi"}], _fallback_index=0
        )
    assert calls["n"] == 1

    calls["n"] = 0
    result = agent._chat_completion_with_retry(
        [{"role": "user", "content": "hi"}], _fallback_index=1
    )
    assert result == "ok"
    assert calls["n"] == 2


def test_tool_run_during_recovery_stops_remaining_cycles():
    agent = _agent(_fast_config(max_retries=0, recovery_cycles=2))
    tool_count = {"n": 0}
    calls = {"n": 0}
    agent._turn_tool_count = lambda: tool_count["n"]

    def tool_then_fail(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:  # first recovery attempt runs a tool, then 503s
            tool_count["n"] = 1
        raise _transient()

    agent._execute_unified_chat_completion = tool_then_fail

    with pytest.raises(LLMError):
        agent._chat_completion_with_retry([{"role": "user", "content": "hi"}])

    assert calls["n"] == 2  # cycle 2 must not replay after the tool ran


def test_chat_completion_recovers_raw_transient_provider_error():
    agent = _agent(_fast_config(max_retries=0, recovery_cycles=1))
    calls = {"n": 0}

    def raw_provider_error(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("503 Service Unavailable")
        return "ok"

    agent._execute_unified_chat_completion = raw_provider_error

    result = agent._chat_completion([{"role": "user", "content": "hi"}], stream=False)

    assert result == "ok"
    assert calls["n"] == 2


def test_recovery_failure_is_reclassified():
    agent = _agent(_fast_config(max_retries=0, recovery_cycles=1))
    calls = {"n": 0}

    def outage_then_auth(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("503 Service Unavailable")
        raise RuntimeError("401 Unauthorized")

    agent._execute_unified_chat_completion = outage_then_auth

    with pytest.raises(LLMError) as exc_info:
        agent._chat_completion([{"role": "user", "content": "hi"}], stream=False)

    assert exc_info.value.context["error_category"] == "auth"
    assert exc_info.value.is_retryable is False
    assert "401" in str(exc_info.value)


def test_recovery_delay_honours_retry_after_within_budget():
    agent = _agent()
    error = _transient()
    error.retry_after = 0.005

    assert agent._recovery_delay(0, error) == 0.005


@pytest.mark.parametrize("use_async", [False, True])
def test_recovery_skips_retry_after_exceeding_budget(monkeypatch, use_async):
    from praisonaiagents.agent import chat_mixin, retry_utils

    agent = _agent(_fast_config(max_retries=0, recovery_cycles=1))
    error = _transient()
    error.retry_after = 600.0

    def fail(*args, **kwargs):
        raise error

    async def afail(*args, **kwargs):
        raise error

    def unexpected_wait(*args, **kwargs):
        pytest.fail("The live turn must not park beyond its wait budget")

    agent._execute_unified_chat_completion = fail
    agent._execute_unified_achat_completion = afail
    monkeypatch.setattr(chat_mixin, "_sleep_unless_cancelled", unexpected_wait)
    monkeypatch.setattr(retry_utils, "interruptible_sleep", unexpected_wait)
    messages = [{"role": "user", "content": "hi"}]

    with pytest.raises(LLMError):
        if use_async:
            asyncio.run(agent._achat_completion_with_retry(messages))
        else:
            agent._chat_completion_with_retry(messages)


def test_retry_dict_carries_recovery_fields():
    """The existing retry= channel exposes recovery without a parallel config."""
    agent = _agent({
        "max_retries": 0,
        "base_delay": 0.001,
        "max_delay": 0.002,
        "recovery_cycles": 1,
        "recovery_backoff": [0.001],
        "recovery_max_wait": 0.01,
    })

    assert agent._retry_config.recovery_cycles == 1
    assert agent._retry_config.recovery_backoff == (0.001,)


def test_recovery_config_validation_and_defaults():
    assert RetryBackoffConfig().recovery_cycles == 0
    with pytest.raises(ValueError, match="recovery_cycles"):
        RetryBackoffConfig(recovery_cycles=-1)
    with pytest.raises(ValueError, match="recovery_backoff"):
        RetryBackoffConfig(recovery_backoff=())
    with pytest.raises(ValueError, match="recovery_max_wait"):
        RetryBackoffConfig(recovery_max_wait=0)
    with pytest.raises(ValueError, match="recovery_cycles"):
        RetryBackoffConfig(recovery_cycles=float("inf"))
    with pytest.raises(ValueError, match="recovery_max_wait"):
        RetryBackoffConfig(recovery_max_wait=float("nan"))
    with pytest.raises(ValueError, match="recovery_backoff"):
        RetryBackoffConfig(recovery_backoff=(float("inf"),))


def test_async_transient_recovery_reenters_and_returns_answer():
    agent = _agent()
    calls = {"n": 0}

    async def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise _transient()
        return "recovered answer"

    agent._execute_unified_achat_completion = flaky

    result = asyncio.run(
        agent._achat_completion_with_retry([{"role": "user", "content": "hi"}])
    )

    assert result == "recovered answer"
    assert calls["n"] == 3


def test_public_chat_rides_out_a_transient_provider_outage(monkeypatch):
    """End-to-end: the public chat() entry point survives one short 503 blip."""
    hits = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            self.rfile.read(int(self.headers.get("content-length", 0)))
            hits.append(1)
            if len(hits) == 1:
                body = json.dumps({
                    "error": {
                        "message": "503 Service Unavailable",
                        "type": "server_error",
                        "code": "503",
                    }
                }).encode()
                status = 503
            else:
                body = json.dumps({
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "gpt-4o-mini",
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": "recovered"},
                        "finish_reason": "stop",
                    }],
                    "usage": {
                        "prompt_tokens": 1,
                        "completion_tokens": 1,
                        "total_tokens": 2,
                    },
                }).encode()
                status = 200
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}/v1"
    monkeypatch.setenv("OPENAI_API_KEY", "sk-local-fake")
    monkeypatch.setenv("OPENAI_BASE_URL", base)
    monkeypatch.setenv("OPENAI_API_BASE", base)
    monkeypatch.setenv("OPENAI_MODEL_NAME", "gpt-4o-mini")
    monkeypatch.setenv("OPENAI_MAX_RETRIES", "0")
    monkeypatch.setenv("OPENAI_TIMEOUT", "2")
    try:
        agent = _agent(_fast_config(max_retries=0, recovery_cycles=2))
        result = agent.chat("hi", stream=False)
    finally:
        server.shutdown()

    assert result == "recovered"
    assert len(hits) == 2  # first request fails, one recovery cycle succeeds

class _FlakyCustomLLM:
    """Minimal custom model backend: transient failures then an answer."""

    model = "openai/gpt-4o-mini"

    def __init__(self, failures=1):
        self.failures = failures
        self.calls = 0

    def _answer(self):
        self.calls += 1
        if self.calls <= self.failures:
            raise _transient()
        return "custom recovered"

    def get_response(self, **kwargs):
        return self._answer()

    async def get_response_async(self, **kwargs):
        return self._answer()


def test_direct_retry_call_records_recovered_usage_and_after_llm_once():
    agent = _agent(_fast_config(max_retries=0, recovery_cycles=1))
    calls = {"n": 0}
    usage_records = []
    after_llm = []

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise _transient()
        return "ok"

    agent._execute_unified_chat_completion = flaky
    agent._record_llm_usage = lambda *args, **kwargs: usage_records.append(args)
    agent._emit_after_llm_hook = lambda *args, **kwargs: after_llm.append(args)

    # This is the planner's direct retry entry point: no outer _chat_completion
    # frame exists to do the recording.
    result = agent._chat_completion_with_retry([{"role": "user", "content": "hi"}])

    assert result == "ok"
    assert len(usage_records) == 1
    assert len(after_llm) == 1


def test_recovery_records_usage_hook_and_trace_once(monkeypatch):
    from praisonaiagents.trace.context_events import ContextTraceEmitter

    successful_responses = []

    def record_response(self, *args, **kwargs):
        if kwargs.get("finish_reason") != "error":
            successful_responses.append(kwargs)

    monkeypatch.setattr(ContextTraceEmitter, "llm_response", record_response)
    agent = _agent(_fast_config(max_retries=0, recovery_cycles=1))
    calls = {"n": 0}
    usage_records = []
    after_llm = []

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise _transient()
        return "ok"

    agent._execute_unified_chat_completion = flaky
    agent._record_llm_usage = lambda *args, **kwargs: usage_records.append(args)
    agent._emit_after_llm_hook = lambda *args, **kwargs: after_llm.append(args)

    result = agent._chat_completion([{"role": "user", "content": "hi"}], stream=False)

    assert result == "ok"
    assert len(usage_records) == 1
    assert len(after_llm) == 1
    assert len(successful_responses) == 1


def test_fallback_recovery_prices_usage_with_the_answering_model(monkeypatch):
    monkeypatch.setattr("praisonaiagents.agent.chat_mixin._sleep_unless_cancelled", lambda *args: None)

    class Usage:
        prompt_tokens = 120
        completion_tokens = 80

    class PricedResponse:
        usage = Usage()

        def __str__(self):
            return "priced response"

    agent = _agent(_fast_config(max_retries=0, recovery_cycles=2))
    agent.llm = "openai/primary"
    agent.fallback_models = ["openai/fallback"]
    calls = []
    usage_records = []
    priced_models = []

    def priced(prompt_tokens, completion_tokens, response=None, model=None):
        priced_models.append(model)
        prices = {"openai/primary": 0.5, "openai/fallback": 0.1}
        return prices.get(model, 0.3) * (prompt_tokens + completion_tokens)

    def flaky(*args, **kwargs):
        calls.append(agent.llm)
        if len(calls) <= 2:  # primary and its fallback are both down
            raise _transient()
        return PricedResponse()

    agent._execute_unified_chat_completion = flaky
    agent._calculate_llm_cost = priced
    agent._record_llm_usage = lambda *args, **kwargs: usage_records.append(args)
    agent._emit_after_llm_hook = lambda *args, **kwargs: None

    result = agent._chat_completion([{"role": "user", "content": "hi"}], stream=False)

    assert str(result) == "priced response"
    assert calls == ["openai/primary", "openai/fallback", "openai/primary"]
    # Recovery answered on the primary model: 120 + 80 tokens at its price,
    # recorded exactly once and never repriced with the restored fallback.
    assert usage_records == [(120, 80, 100.0)]


def test_custom_llm_path_uses_bounded_recovery():
    llm = _FlakyCustomLLM()
    agent = Agent(
        name="custom-recovery",
        instructions="Be helpful",
        model=llm,
        retry=_fast_config(max_retries=0, recovery_cycles=1),
        output="silent",
    )

    result = agent.chat("hi", stream=False)

    assert result == "custom recovered"
    assert llm.calls == 2


def test_custom_llm_partial_stream_blocks_recovery():
    llm = _FlakyCustomLLM()
    calls = {"n": 0}
    seen = {}

    def partial_then_fail(**kwargs):
        calls["n"] += 1
        seen.update(kwargs)
        callback = kwargs.get("stream_callback")
        callback(StreamEvent(type=StreamEventType.DELTA_TEXT, content="partial"))
        raise _transient()

    llm.get_response = partial_then_fail
    agent = Agent(
        name="custom-partial",
        instructions="Be helpful",
        model=llm,
        retry=_fast_config(max_retries=0, recovery_cycles=2),
        output="silent",
    )

    result = agent.chat("hi", stream=False)

    assert result is None
    assert calls["n"] == 1  # no replay after the partial answer reached the stream
    assert seen.get("stream_callback") is not None
    assert seen.get("emit_events") is True


def test_async_custom_llm_path_uses_bounded_recovery():
    llm = _FlakyCustomLLM()
    agent = Agent(
        name="custom-recovery-async",
        instructions="Be helpful",
        model=llm,
        retry=_fast_config(max_retries=0, recovery_cycles=1),
        output="silent",
    )

    result = asyncio.run(agent.achat("hi", stream=False))

    assert result == "custom recovered"
    assert llm.calls == 2


def test_litellm_chat_stream_emits_tracked_delta_events(monkeypatch):
    """The Chat Completions stream must expose answer deltas to the tracker."""
    from praisonaiagents.llm.llm import LLM

    fake_litellm = types.SimpleNamespace(set_verbose=False)
    monkeypatch.setitem(sys.modules, "litellm", fake_litellm)
    # The fake has no model data, and the empty answer would stay cached for later tests.
    monkeypatch.setattr("praisonaiagents.context.budgeter._bundled_model_cost", dict)
    monkeypatch.setattr(LLM, "_litellm_module", fake_litellm)
    monkeypatch.setattr(LLM, "_litellm_configured", True)
    monkeypatch.setattr(LLM, "_logging_configured", True)
    llm = LLM(model="gpt-4o-mini")
    llm._supports_responses_api = lambda: False

    class Chunk:
        def __init__(self, content):
            self.choices = [types.SimpleNamespace(
                delta=types.SimpleNamespace(
                    content=content, tool_calls=None, reasoning_content=None,
                ),
                finish_reason=None,
            )]
            self.usage = None

    llm._completion_with_retry = lambda **kwargs: iter(
        [Chunk("hello"), Chunk(" world")]
    )
    events = []

    result = llm.get_response(
        prompt="hi", stream=True, verbose=False,
        stream_callback=events.append, emit_events=True,
    )

    assert result == "hello world"
    delta_events = [e for e in events if e.type == StreamEventType.DELTA_TEXT]
    assert [e.content for e in delta_events] == [" world"]
    assert any(
        e.type == StreamEventType.FIRST_TOKEN and e.content == "hello"
        for e in events
    )


def test_partial_tool_call_delta_blocks_recovery():
    """Outer agent recovery must not replay after a DELTA_TOOL_CALL reached a listener."""
    agent = _agent(_fast_config(max_retries=0))
    calls = {"n": 0}
    streamed = []

    def fails_after_tool_delta(*args, **kwargs):
        calls["n"] += 1
        callback = kwargs.get("stream_callback")
        callback(StreamEvent(
            type=StreamEventType.DELTA_TOOL_CALL,
            tool_call={"index": 0, "id": "call_1", "name": "lookup", "arguments": '{"q":'},
        ))
        raise _transient()

    agent._execute_unified_chat_completion = fails_after_tool_delta

    with pytest.raises(LLMError):
        agent._chat_completion_with_retry(
            [{"role": "user", "content": "hi"}], stream_callback=streamed.append
        )

    assert calls["n"] == 1
    assert streamed[0].type == StreamEventType.DELTA_TOOL_CALL


def test_litellm_async_stream_does_not_retry_after_tool_call_delta_reaches_real_listener(monkeypatch):
    """Once DELTA_TOOL_CALL reached a real listener, async LiteLLM must not retry non-streaming."""
    from praisonaiagents.llm.llm import LLM
    from praisonaiagents.streaming.events import StreamEventEmitter

    fake_litellm = types.SimpleNamespace(set_verbose=False)
    monkeypatch.setitem(sys.modules, "litellm", fake_litellm)
    monkeypatch.setattr("praisonaiagents.context.budgeter._bundled_model_cost", dict)
    monkeypatch.setattr(LLM, "_litellm_module", fake_litellm)
    monkeypatch.setattr(LLM, "_litellm_configured", True)
    monkeypatch.setattr(LLM, "_logging_configured", True)

    llm = LLM(model="gpt-4o-mini")
    llm._supports_responses_api = lambda: False
    llm._is_streaming_error_recoverable = lambda _err: True

    def make_tool_delta_chunk():
        tc = types.SimpleNamespace(
            index=0,
            id="call_1",
            function=types.SimpleNamespace(name="lookup", arguments='{"q":'),
        )
        return types.SimpleNamespace(
            choices=[types.SimpleNamespace(
                delta=types.SimpleNamespace(content=None, tool_calls=[tc], reasoning_content=None),
                finish_reason=None,
            )],
            usage=None,
        )

    async def broken_stream():
        yield make_tool_delta_chunk()
        raise RuntimeError("mid-stream disconnect")

    fallback_reply = types.SimpleNamespace(
        choices=[types.SimpleNamespace(
            message=types.SimpleNamespace(content="fallback answer", tool_calls=None),
            finish_reason="stop",
        )],
        usage=None,
    )

    calls = []

    async def fake_acompletion(**params):
        calls.append(params.get("stream"))
        if params.get("stream"):
            return broken_stream()
        return fallback_reply

    llm._acompletion_with_retry = fake_acompletion

    # 1. Real listener attached: must NOT retry non-streaming after DELTA_TOOL_CALL was emitted.
    seen = []
    with pytest.raises(RuntimeError, match="mid-stream disconnect"):
        asyncio.run(llm.get_response_async(
            prompt="hi", stream=True, verbose=False,
            stream_callback=seen.append, emit_events=True,
        ))
    assert calls == [True]
    assert any(e.type == StreamEventType.DELTA_TOOL_CALL for e in seen)

    # 2. Metrics-only emitter (has_callbacks=False): retry/fallback still works.
    calls.clear()
    metrics_only = StreamEventEmitter()
    assert not metrics_only.has_callbacks
    result = asyncio.run(llm.get_response_async(
        prompt="hi", stream=True, verbose=False,
        stream_callback=metrics_only.emit, emit_events=True,
    ))
    assert result == "fallback answer"
    assert calls == [True, False]
