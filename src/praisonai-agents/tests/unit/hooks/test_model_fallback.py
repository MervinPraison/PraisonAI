"""
Unit tests for the MODEL_FALLBACK observability seam (Issue #3820).

When the primary model becomes unavailable mid-turn and the runtime switches to
the next entry in ``fallback_models``, that switch must be observable: a
``MODEL_FALLBACK`` hook fires (so plugins/gateways can notice/alert/meter) and,
when a stream callback is active, a ``StreamEventType.MODEL_FALLBACK`` event is
emitted. Backward compatible: with nothing subscribed the emit is a cheap no-op
that never raises.
"""

import asyncio
from types import SimpleNamespace

import pytest

from praisonaiagents.hooks.types import HookEvent, HookResult
from praisonaiagents.hooks.registry import HookRegistry
from praisonaiagents.hooks.runner import HookRunner
from praisonaiagents.hooks.events import ModelFallbackInput
from praisonaiagents.streaming.events import StreamEvent, StreamEventType
from praisonaiagents.agent.chat_mixin import ChatMixin


class _DummyAgent(ChatMixin):
    """Minimal stand-in exposing just the attributes the emitter reads.

    Carries its own ``_hook_runner`` (agent-scoped registry) so tests exercise
    the same registry the real agent dispatches through, not the process-wide
    default.
    """

    def __init__(self):
        self.name = "tester"
        self._session_id = "sess1"
        self._current_run_id = "run1"
        self._hook_runner = HookRunner(HookRegistry())


def test_model_fallback_input_to_dict_carries_payload():
    inp = ModelFallbackInput(
        session_id="s",
        cwd="/",
        event_name=HookEvent.MODEL_FALLBACK.value,
        timestamp="0",
        from_model="gpt-primary",
        to_model="backup",
        reason_category="rate_limit",
        fallback_index=2,
    )
    d = inp.to_dict()
    assert d["from_model"] == "gpt-primary"
    assert d["to_model"] == "backup"
    assert d["reason_category"] == "rate_limit"
    assert d["fallback_index"] == 2


def test_stream_event_type_has_model_fallback():
    assert StreamEventType.MODEL_FALLBACK.value == "model_fallback"


def test_emit_fires_hook_and_stream_event():
    captured = {}

    def hook(inp):
        captured["hook"] = inp.to_dict()
        return HookResult.allow()

    agent = _DummyAgent()
    agent._hook_runner.registry.register_function(HookEvent.MODEL_FALLBACK, hook)

    events = []
    agent._emit_model_fallback(
        from_model="gpt-primary",
        to_model="backup",
        reason_category="provider_down",
        fallback_index=1,
        stream_callback=events.append,
    )

    assert captured["hook"]["from_model"] == "gpt-primary"
    assert captured["hook"]["to_model"] == "backup"
    assert captured["hook"]["reason_category"] == "provider_down"
    assert captured["hook"]["fallback_index"] == 1

    assert len(events) == 1
    ev = events[0]
    assert isinstance(ev, StreamEvent)
    assert ev.type == StreamEventType.MODEL_FALLBACK
    assert ev.metadata["from_model"] == "gpt-primary"
    assert ev.metadata["to_model"] == "backup"
    assert ev.agent_id == "tester"
    assert ev.session_id == "sess1"
    assert ev.run_id == "run1"


def test_emit_uses_agent_registry_not_default():
    # A subscriber on the agent's own registry must be invoked. Regression guard
    # for the previous bug where the emitter dispatched through the process-wide
    # default registry, silently skipping agent-scoped hooks.
    seen = []
    agent = _DummyAgent()
    agent._hook_runner.registry.register_function(
        HookEvent.MODEL_FALLBACK, lambda inp: seen.append(inp.to_dict()) or HookResult.allow()
    )

    agent._emit_model_fallback(
        from_model="a", to_model="b", reason_category="rate_limit", fallback_index=0,
    )

    assert len(seen) == 1
    assert seen[0]["to_model"] == "b"


def test_async_emit_fires_hook_in_event_loop():
    # In an async recovery path the sync runner would raise inside a running
    # loop and drop the hook. The async emitter must await the runner so the
    # MODEL_FALLBACK hook actually executes.
    captured = {}
    agent = _DummyAgent()
    agent._hook_runner.registry.register_function(
        HookEvent.MODEL_FALLBACK,
        lambda inp: captured.setdefault("hook", inp.to_dict()) or HookResult.allow(),
    )

    async def _run():
        events = []
        await agent._aemit_model_fallback(
            from_model="p", to_model="q", reason_category="provider_down",
            fallback_index=3, stream_callback=events.append,
        )
        return events

    events = asyncio.run(_run())

    assert captured["hook"]["from_model"] == "p"
    assert captured["hook"]["fallback_index"] == 3
    assert len(events) == 1
    assert events[0].type == StreamEventType.MODEL_FALLBACK


def test_async_emit_suppresses_stream_when_callback_none():
    # Async recovery invoked with emit_events=False forwards stream_callback=None;
    # no stream event must leak, but hooks still fire.
    captured = {}
    agent = _DummyAgent()
    agent._hook_runner.registry.register_function(
        HookEvent.MODEL_FALLBACK,
        lambda inp: captured.setdefault("hook", inp.to_dict()) or HookResult.allow(),
    )

    async def _run():
        await agent._aemit_model_fallback(
            from_model="p", to_model="q", reason_category="", fallback_index=0,
            stream_callback=None,
        )

    asyncio.run(_run())
    assert captured["hook"]["to_model"] == "q"


def test_emit_is_noop_without_consumers():
    # No hook registered and no stream callback: must not raise and must not
    # emit anything (today's behaviour preserved).
    _DummyAgent()._emit_model_fallback(
        from_model="a",
        to_model="b",
        reason_category="",
        fallback_index=0,
    )


def test_emit_never_breaks_on_bad_stream_callback():
    def boom(_event):
        raise RuntimeError("callback failed")

    # A misbehaving consumer must not propagate out of the emitter.
    _DummyAgent()._emit_model_fallback(
        from_model="a",
        to_model="b",
        reason_category="rate_limit",
        fallback_index=0,
        stream_callback=boom,
    )


def test_build_fallback_dispatcher_does_not_touch_shared_state(monkeypatch):
    """The async fallback dispatcher is a throwaway bound to the fallback model
    and must never be written onto the shared ``self._unified_dispatcher`` or
    change ``self.llm`` — that is what keeps a concurrent turn on the original
    model with correct attribution.
    """
    from praisonaiagents import Agent
    from praisonaiagents import llm as _llm

    agent = Agent(name="t", instructions="x", llm="gpt-4o-mini",
                  fallback_models=["gpt-4o"])
    # Avoid needing a real OpenAI client/key: stub the openai client + factory.
    agent._Agent__openai_client = object()  # backing field of the lazy property
    built = []
    monkeypatch.setattr(
        _llm, "create_llm_dispatcher",
        lambda **kw: built.append(kw) or SimpleNamespace(model=kw.get("model")),
    )
    # Prime the shared dispatcher so we can assert it is left untouched.
    sentinel = object()
    agent._unified_dispatcher = sentinel

    disp = agent._build_fallback_dispatcher("gpt-4o")

    assert disp is not None
    assert disp is not sentinel                 # a distinct, throwaway dispatcher
    assert disp.model == "gpt-4o"               # bound to the fallback model
    assert agent._unified_dispatcher is sentinel  # shared cache untouched
    assert agent.llm == "gpt-4o-mini"             # shared model untouched


def test_async_fallback_passes_override_and_leaves_shared_state(monkeypatch):
    """The async fallback branch must run the retry against a throwaway
    dispatcher passed via ``_dispatcher=`` and must NOT mutate the shared
    ``self.llm`` / ``self._unified_dispatcher``, so a concurrent turn on the
    same Agent never observes the fallback model.

    Regression for the shared-Agent async fallback race (PR #4593 review).
    Exercises the fallback branch directly with a stubbed classifier so no real
    backoff/network is involved.
    """
    from praisonaiagents import Agent
    from praisonaiagents import llm as _llm
    from praisonaiagents.llm import error_classifier as _ec

    agent = Agent(name="t", instructions="x", llm="gpt-4o-mini",
                  fallback_models=["gpt-4o"])
    original_dispatcher = object()
    agent._unified_dispatcher = original_dispatcher
    # Avoid needing a real OpenAI client/key when the fallback dispatcher builds.
    agent._Agent__openai_client = object()
    monkeypatch.setattr(
        _llm, "create_llm_dispatcher",
        lambda **kw: SimpleNamespace(model=kw.get("model")),
    )

    # Force the classifier to request a model fallback with zero backoff.
    classification = SimpleNamespace(
        should_compress_context=False,
        should_rotate_credential=False,
        should_fallback_model=True,
        is_retryable=False,
        backoff_seconds=0,
        error_category="rate_limit",
        user_message="fallback",
    )
    monkeypatch.setattr(_ec, "classify_llm_error", lambda *a, **k: classification)

    async def _noop_emit(*a, **k):
        return None
    agent._aemit_model_fallback = _noop_emit  # type: ignore[assignment]

    used = []

    async def fake_execute(*args, _dispatcher=None, **kwargs):
        used.append(_dispatcher)
        return "ok-from-fallback"

    agent._execute_unified_achat_completion = fake_execute  # type: ignore[assignment]

    result = asyncio.run(agent._handle_async_llm_error(
        RuntimeError("rate limit exceeded"),
        [{"role": "user", "content": "hi"}], None, None, True,
        False, None, None, None, None, None, True, 0, 0,
    ))

    assert result == "ok-from-fallback"
    assert used and used[0] is not None          # retry ran on throwaway dispatcher
    assert used[0] is not original_dispatcher
    assert agent.llm == "gpt-4o-mini"            # shared model untouched
    assert agent._unified_dispatcher is original_dispatcher  # shared cache untouched


# --- Custom-LLM path (Issue #6030) ---------------------------------------------

class _Unavailable(Exception):
    status_code = 503


class _StubLLM:
    def __init__(self, model, fail, calls):
        self.model, self._fail, self._calls = model, fail, calls

    def _respond(self):
        self._calls.append(self.model)
        if self._fail:
            raise self._fail
        return f"answer from {self.model}"

    def get_response(self, **kwargs):
        return self._respond()

    async def get_response_async(self, **kwargs):
        return self._respond()


class _ToolThenFailLLM(_StubLLM):
    """Runs a tool, then fails, like a 503 on the follow-up model request."""

    def get_response(self, execute_tool_fn=None, **kwargs):
        execute_tool_fn("send_email", {})
        return self._respond()


def _custom_agent(primary_error, fallbacks):
    from praisonaiagents import Agent

    calls = []
    primary = _StubLLM("primary-model", primary_error, calls)
    agent = Agent(name="c", instructions="x", llm=primary, output="silent")
    agent.fallback_models = [_StubLLM(m, None, calls) for m in fallbacks]
    seen = []
    agent._hook_runner.registry.register_function(
        HookEvent.MODEL_FALLBACK, lambda inp: seen.append(inp) or HookResult.allow()
    )
    return agent, primary, calls, seen


def test_custom_llm_sync_falls_back_on_outage():
    agent, primary, calls, seen = _custom_agent(_Unavailable("503 overloaded"), ["backup"])
    assert agent.chat("hello") == "answer from backup"
    assert calls == ["primary-model", "backup"]
    assert len(seen) == 1 and seen[0].fallback_index == 0
    assert agent.llm_instance is primary  # shared state untouched


def test_custom_llm_async_falls_back_on_outage():
    agent, primary, calls, seen = _custom_agent(_Unavailable("503 overloaded"), ["backup"])
    assert asyncio.run(agent.achat("hello")) == "answer from backup"
    assert calls == ["primary-model", "backup"]
    assert len(seen) == 1
    assert agent.llm_instance is primary


def test_custom_llm_non_fallback_error_does_not_walk_chain():
    err = Exception("401 Unauthorized: invalid api key")
    err.status_code = 401
    agent, _, calls, seen = _custom_agent(err, ["backup"])
    assert agent.chat("hello") is None
    assert calls == ["primary-model"]
    assert seen == []


def test_fallback_llm_for_drops_connection_settings_across_providers(monkeypatch):
    import praisonaiagents.llm.llm as llm_mod

    built = []
    monkeypatch.setattr(llm_mod, "LLM", lambda **kw: built.append(kw) or kw)
    agent = _DummyAgent()
    agent.llm = "ollama/llama3"
    agent._llm_init_params = {"model": "ollama/llama3", "base_url": "http://h", "api_key": "k", "max_iter": 3}
    agent._fallback_llm_for("ollama/qwen")
    agent._fallback_llm_for("openai/gpt-4o-mini")
    assert built[0] == {"model": "ollama/qwen", "base_url": "http://h", "api_key": "k", "max_iter": 3}
    assert built[1] == {"model": "openai/gpt-4o-mini", "max_iter": 3}
    assert agent._llm_init_params["model"] == "ollama/llama3"


def test_fallback_llm_for_keeps_connection_settings_for_bare_names(monkeypatch):
    import praisonaiagents.llm.llm as llm_mod

    built = []
    monkeypatch.setattr(llm_mod, "LLM", lambda **kw: built.append(kw) or kw)
    agent = _DummyAgent()
    agent.llm = "model-a"
    agent._llm_init_params = {"model": "model-a", "base_url": "http://custom/v1", "api_key": "k"}
    agent._fallback_llm_for("model-b")
    assert built[0] == {"model": "model-b", "base_url": "http://custom/v1", "api_key": "k"}


def test_custom_llm_does_not_fall_back_after_a_tool_ran():
    from praisonaiagents import Agent

    calls, sent = [], []
    primary = _ToolThenFailLLM("primary-model", _Unavailable("503 overloaded"), calls)
    agent = Agent(name="c", instructions="x", llm=primary, output="silent")
    agent.fallback_models = [_StubLLM("backup", None, calls)]
    agent.execute_tool = lambda name, args, **kw: sent.append(name)
    assert agent.chat("hello") is None  # existing error handling, no replay
    assert calls == ["primary-model"]
    assert sent == ["send_email"]


def test_custom_llm_falls_back_on_rate_limit_429():
    err = Exception("HTTP 429: Too many requests, rate limit exceeded")
    err.status_code = 429  # type: ignore[attr-defined]
    agent, primary, calls, seen = _custom_agent(err, ["backup"])
    assert agent.chat("hello") == "answer from backup"
    assert calls == ["primary-model", "backup"]
    assert len(seen) == 1 and seen[0].reason_category == "rate_limit"
    assert agent.llm_instance is primary

    agent_a, primary_a, calls_a, seen_a = _custom_agent(err, ["backup"])
    assert asyncio.run(agent_a.achat("hello")) == "answer from backup"
    assert calls_a == ["primary-model", "backup"]
    assert len(seen_a) == 1 and seen_a[0].reason_category == "rate_limit"
    assert agent_a.llm_instance is primary_a


def test_custom_llm_falls_back_on_model_not_found_404():
    err = Exception("The model `primary-model` does not exist or you do not have access to it.")
    err.status_code = 404  # type: ignore[attr-defined]
    err.code = "model_not_found"  # type: ignore[attr-defined]
    agent, primary, calls, seen = _custom_agent(err, ["backup"])
    assert agent.chat("hello") == "answer from backup"
    assert calls == ["primary-model", "backup"]
    assert len(seen) == 1 and seen[0].reason_category == "model_error"
    assert agent.llm_instance is primary

    agent_a, primary_a, calls_a, seen_a = _custom_agent(err, ["backup"])
    assert asyncio.run(agent_a.achat("hello")) == "answer from backup"
    assert calls_a == ["primary-model", "backup"]
    assert len(seen_a) == 1 and seen_a[0].reason_category == "model_error"
    assert agent_a.llm_instance is primary_a


def test_custom_llm_ordinary_bad_request_does_not_walk_chain():
    err = Exception("400 Bad Request: invalid parameter temperature")
    err.status_code = 400  # type: ignore[attr-defined]
    agent, _, calls, seen = _custom_agent(err, ["backup"])
    assert agent.chat("hello") is None
    assert calls == ["primary-model"]
    assert seen == []



@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize(
    ("message", "status", "code", "body", "fallback"),
    [
        ("No such model: primary-model", None, None, None, True),
        ("Model primary-model has been retired", None, None, None, True),
        ("Access denied", 403, "model_not_found", None, True),
        ("Access denied", 403, None, {"error": {"code": "DeploymentNotFound"}}, True),
        ("For this model, parameter 'max_tokens' is deprecated", 400, None, None, False),
        ("Invalid request: model foo parameter temperature is not available", 400, None, None, False),
        ("Your key does not have access to this account for model foo", 403, "invalid_api_key", None, False),
        ("Budget limit reached, model foo is not available", 429, "insufficient_quota", None, False),
    ],
)
def test_custom_fallback_distinguishes_model_availability(
    use_async, message, status, code, body, fallback,
):
    error = Exception(message)
    if status is not None:
        error.status_code = status
    if code is not None:
        error.code = code
    if body is not None:
        error.body = body
    agent, primary, calls, seen = _custom_agent(error, ["backup"])

    reply = asyncio.run(agent.achat("hello")) if use_async else agent.chat("hello")

    if fallback:
        assert reply == "answer from backup"
        assert calls == ["primary-model", "backup"]
        assert [event.reason_category for event in seen] == ["model_error"]
        assert agent.llm_instance is primary
    else:
        assert reply is None
        assert calls == ["primary-model"]
        assert not seen


@pytest.mark.parametrize("category,waits", [("rate_limit", False), ("overloaded", False), ("unknown", True)])
def test_async_fallback_skips_primary_cooldown_for_rate_limit_and_overloaded(monkeypatch, category, waits):
    """A 429 or 503 is per model/upstream, so switching to a different backup must not wait out the primary's cooldown."""
    from praisonaiagents import Agent
    from praisonaiagents import llm as _llm
    from praisonaiagents.agent import chat_mixin as _cm
    from praisonaiagents.llm import error_classifier as _ec

    waited = []

    async def fake_backoff(agent, seconds, cancel_token):
        waited.append(seconds)
        return True

    monkeypatch.setattr(_cm, "_abackoff", fake_backoff)
    agent = Agent(name="t", instructions="x", llm="gpt-4o-mini", fallback_models=["gpt-4o"])
    agent._unified_dispatcher = object()
    agent._Agent__openai_client = object()
    monkeypatch.setattr(_llm, "create_llm_dispatcher", lambda **kw: SimpleNamespace(model=kw.get("model")))
    classification = SimpleNamespace(
        should_compress_context=False, should_rotate_credential=False,
        should_fallback_model=True, is_retryable=False,
        backoff_seconds=30, error_category=category, user_message="fallback",
    )
    monkeypatch.setattr(_ec, "classify_llm_error", lambda *a, **k: classification)

    async def _noop_emit(*a, **k):
        return None

    async def fake_execute(*args, **kwargs):
        return "ok-from-fallback"

    agent._aemit_model_fallback = _noop_emit  # type: ignore[assignment]
    agent._execute_unified_achat_completion = fake_execute  # type: ignore[assignment]

    result = asyncio.run(agent._handle_async_llm_error(
        RuntimeError("boom"),
        [{"role": "user", "content": "hi"}], None, None, True,
        False, None, None, None, None, None, True, 0, 0,
    ))
    assert result == "ok-from-fallback"
    assert bool(waited) is waits


@pytest.fixture
def dispatch_agent(monkeypatch, tmp_path):
    from praisonaiagents import Agent
    from praisonaiagents import llm

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

    def make_agent(respond, fallback_models):
        class Dispatcher:
            def __init__(self, model):
                self.model = model

            def chat_completion(self, **kwargs):
                return respond(self.model)

            async def achat_completion(self, **kwargs):
                return respond(self.model)

        monkeypatch.setattr(llm, "create_llm_dispatcher", lambda model, **kwargs: Dispatcher(model))
        return Agent(
            name="fallback-test", instructions="x", model="gpt-4o-mini",
            fallback_models=fallback_models, output="silent",
        )

    return make_agent


def _provider_error(status, code, message):
    error = RuntimeError(message)
    error.status_code = status
    error.code = code
    return error


def _chat_without_streaming(agent, use_async):
    if use_async:
        return asyncio.run(agent.achat("hello", stream=False))
    return agent.chat("hello", stream=False)


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("structured_error", [False, True])
def test_previous_availability_failure_does_not_classify_next_attempt(
    dispatch_agent, use_async, structured_error,
):
    calls = []

    def respond(model):
        calls.append(model)
        if len(calls) == 1:
            raise _provider_error(404, "model_not_found", "Model not found")
        if len(calls) == 2:
            if structured_error:
                raise _provider_error(400, "invalid_parameter", "Invalid parameter")
            raise RuntimeError("Current LLM request failed")
        return "unexpected third model"

    agent = dispatch_agent(respond, ["gpt-4o", "gpt-4.1"])
    assert _chat_without_streaming(agent, use_async) is None
    assert calls == ["gpt-4o-mini", "gpt-4o"]


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("repeat_primary", [False, True])
def test_rate_limited_model_has_cooldown_when_target_is_the_same(
    dispatch_agent, monkeypatch, use_async, repeat_primary,
):
    from praisonaiagents.agent import chat_mixin

    events = []

    def respond(model):
        events.append(model)
        if events.count(model) == 1:
            raise _provider_error(429, "rate_limit_exceeded", "Rate limit exceeded")
        return "answer after cooldown"

    async def wait_for_async_cooldown(agent, seconds, cancel_token):
        assert seconds > 0
        events.append("wait")
        return True

    def wait_for_sync_cooldown(seconds, cancel_token):
        assert seconds > 0
        events.append("wait")

    monkeypatch.setattr(chat_mixin, "_abackoff", wait_for_async_cooldown)
    monkeypatch.setattr(chat_mixin, "_sleep_unless_cancelled", wait_for_sync_cooldown)
    repeated_model = "gpt-4o-mini" if repeat_primary else "gpt-4o"
    fallbacks = [repeated_model] if repeat_primary else [repeated_model, repeated_model]

    agent = dispatch_agent(respond, fallbacks)
    assert _chat_without_streaming(agent, use_async) == "answer after cooldown"
    prefix = [] if repeat_primary else ["gpt-4o-mini"]
    assert events == [*prefix, repeated_model, "wait", repeated_model]


def test_async_before_llm_hook_receives_fallback_destination(dispatch_agent):
    def respond(model):
        if model == "gpt-4o-mini":
            raise _provider_error(404, "model_not_found", "Model not found")
        return "fallback answer"

    agent = dispatch_agent(respond, ["gpt-4o"])
    seen = []

    def record_model(event):
        seen.append(event.model)
        return HookResult.allow()

    agent._hook_runner.registry.register_function(HookEvent.BEFORE_LLM, record_model)
    assert _chat_without_streaming(agent, use_async=True) == "fallback answer"
    assert seen == ["gpt-4o-mini", "gpt-4o"]


@pytest.mark.parametrize("shared_custom_dispatcher", [False, True])
def test_async_fallback_cooldown_follows_actual_dispatcher(
    dispatch_agent, monkeypatch, shared_custom_dispatcher,
):
    from praisonaiagents.agent import chat_mixin

    events = []

    async def respond(**kwargs):
        events.append("same-model")
        if len(events) == 1:
            raise _provider_error(429, "rate_limit_exceeded", "Rate limit exceeded")
        return "answer after cooldown"

    async def wait(agent, seconds, cancel_token):
        assert seconds > 0
        events.append("wait")
        return True

    monkeypatch.setattr(chat_mixin, "_abackoff", wait)
    agent = dispatch_agent(lambda model: None, ["gpt-4o"])
    dispatcher = SimpleNamespace(model="gpt-4o-mini", achat_completion=respond)
    agent._unified_dispatcher = dispatcher
    if shared_custom_dispatcher:
        agent._using_custom_llm = True
        agent.llm_instance = _StubLLM("gpt-4o-mini", None, [])
    else:
        monkeypatch.setattr(agent, "_build_fallback_dispatcher", lambda model: dispatcher)

    assert asyncio.run(agent._execute_unified_achat_completion(
        [{"role": "user", "content": "hello"}], stream=False,
    )) == "answer after cooldown"
    assert events == ["same-model", "wait", "same-model"]


@pytest.mark.parametrize("use_async", [False, True])
def test_overloaded_503_switches_to_different_fallback_without_sleep(
    dispatch_agent, monkeypatch, use_async,
):
    from praisonaiagents.agent import chat_mixin

    events = []

    def respond(model):
        events.append(model)
        if model == "gpt-4o-mini":
            raise _provider_error(503, "service_unavailable", "Service temporarily unavailable")
        return "fallback answer"

    async def fail_if_async_sleep(agent, seconds, cancel_token):
        events.append(f"wait:{seconds}")
        return True

    def fail_if_sync_sleep(seconds, cancel_token):
        events.append(f"wait:{seconds}")

    monkeypatch.setattr(chat_mixin, "_abackoff", fail_if_async_sleep)
    monkeypatch.setattr(chat_mixin, "_sleep_unless_cancelled", fail_if_sync_sleep)

    agent = dispatch_agent(respond, ["gpt-4o"])
    agent._retry_config.max_retries = 0
    assert _chat_without_streaming(agent, use_async) == "fallback answer"
    assert events == ["gpt-4o-mini", "gpt-4o"]


@pytest.mark.parametrize("use_async", [False, True])
def test_overloaded_503_keeps_cooldown_when_fallback_is_same_model(
    dispatch_agent, monkeypatch, use_async,
):
    from praisonaiagents.agent import chat_mixin

    events = []

    def respond(model):
        events.append(model)
        if len(events) == 1:
            raise _provider_error(503, "service_unavailable", "Service temporarily unavailable")
        return "answer after cooldown"

    async def wait_async(agent, seconds, cancel_token):
        assert seconds > 0
        events.append("wait")
        return True

    def wait_sync(seconds, cancel_token):
        assert seconds > 0
        events.append("wait")

    monkeypatch.setattr(chat_mixin, "_abackoff", wait_async)
    monkeypatch.setattr(chat_mixin, "_sleep_unless_cancelled", wait_sync)

    agent = dispatch_agent(respond, ["gpt-4o-mini"])
    agent._retry_config.max_retries = 0
    assert _chat_without_streaming(agent, use_async) == "answer after cooldown"
    assert events == ["gpt-4o-mini", "wait", "gpt-4o-mini"]
