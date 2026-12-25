"""A cancelled stream stops promptly even while it produces no text."""

import threading
import time
from types import SimpleNamespace

import pytest
from praisonaiagents import Agent

pytest.importorskip("litellm")


class Token:
    reason = "user"

    def __init__(self):
        self._event = threading.Event()
        self.is_set = self._event.is_set

    def cancel_later(self, delay):
        timer = threading.Timer(delay, self._event.set)
        timer.daemon = True
        timer.start()


@pytest.fixture(autouse=True)
def _own_home(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


def _custom_agent(llm):
    agent = Agent(name="s", instructions="x", llm="gpt-4o-mini", output="silent")
    agent._using_custom_llm = True
    agent.llm_instance = llm
    return agent


class _SilentChunksLLM:
    model = "fake/model"

    def __init__(self, iterations=200):
        self.iterations = iterations
        self.started = threading.Event()
        self.closed = threading.Event()

    def get_response_stream(self, **kwargs):
        try:
            self.started.set()
            for _ in range(self.iterations):
                time.sleep(0.02)
                yield ""
        finally:
            self.closed.set()


def test_cancel_stops_custom_llm_stream_that_only_yields_empty_chunks():
    llm = _SilentChunksLLM()
    token = Token()

    def cancel_after_start():
        llm.started.wait(1)
        time.sleep(0.15)
        token._event.set()

    threading.Thread(target=cancel_after_start, daemon=True).start()
    started = time.monotonic()
    out = "".join(_custom_agent(llm).iter_stream("hi", cancel_token=token))
    elapsed = time.monotonic() - started

    assert out == "Task interrupted: user"
    assert elapsed < 0.8
    assert llm.closed.wait(1)


def test_cancel_stops_custom_llm_stream_blocked_before_first_chunk():
    started, release = threading.Event(), threading.Event()

    class _BlockingLLM:
        model = "fake/model"

        def get_response_stream(self, **kwargs):
            try:
                started.set()
                release.wait(2)
                yield "late"
            finally:
                pass

    token = Token()

    def cancel_after_start():
        started.wait(1)
        time.sleep(0.15)
        token._event.set()

    threading.Thread(target=cancel_after_start, daemon=True).start()
    began = time.monotonic()
    try:
        out = "".join(
            _custom_agent(_BlockingLLM()).iter_stream("hi", cancel_token=token)
        )
        elapsed = time.monotonic() - began
    finally:
        release.set()

    assert out == "Task interrupted: user"
    assert elapsed < 0.8


def test_uncancelled_custom_llm_stream_still_completes():
    llm = _SilentChunksLLM(iterations=3)
    agent = _custom_agent(llm)
    out = "".join(agent.iter_stream("hi"))

    assert out == ""
    assert llm.closed.wait(1)


def test_direct_llm_stream_cancels_while_provider_sends_no_text(monkeypatch):
    from praisonaiagents.llm.llm import LLM

    release = threading.Event()

    def silent_stream(**kwargs):
        yield SimpleNamespace(choices=[])
        release.wait(2)
        yield SimpleNamespace(choices=[])

    llm = LLM(model="openai/local-model")
    monkeypatch.setattr(llm, "_completion_with_retry", silent_stream)
    token = Token()
    token.cancel_later(0.15)
    started = time.monotonic()
    try:
        out = "".join(llm.get_response_stream(prompt="hi", cancel_token=token))
        elapsed = time.monotonic() - started
    finally:
        release.set()

    assert out == "Task interrupted: user"
    assert elapsed < 0.8


def test_direct_llm_responses_stream_cancels_before_first_event(monkeypatch):
    import litellm
    from praisonaiagents.llm.llm import LLM

    release = threading.Event()

    def silent_responses(**kwargs):
        release.wait(2)
        yield {"type": "response.completed", "response": {"id": "r"}}

    monkeypatch.setattr(
        "praisonaiagents.llm.llm.check_model_request", lambda *args: None
    )
    monkeypatch.setattr(litellm, "responses", silent_responses)
    llm = LLM(model="gpt-4o-mini")
    monkeypatch.setattr(llm, "_should_use_responses_api", lambda kwargs: True)
    token = Token()
    token.cancel_later(0.15)
    started = time.monotonic()
    try:
        out = "".join(llm.get_response_stream(prompt="hi", cancel_token=token))
        elapsed = time.monotonic() - started
    finally:
        release.set()

    assert out == "Task interrupted: user"
    assert elapsed < 0.8


def test_custom_generator_keeps_contextvars_across_reads():
    from contextvars import ContextVar

    state = ContextVar("state", default="idle")
    seen = []

    class _CtxLLM:
        model = "fake/model"

        def get_response_stream(self, **kwargs):
            token = state.set("active")
            try:
                yield "hello"
                seen.append(state.get())
                yield "world"
            finally:
                state.reset(token)

    out = "".join(_custom_agent(_CtxLLM()).iter_stream("hi", cancel_token=Token()))

    assert out == "helloworld"
    assert seen == ["active"]


def test_llm_subclass_stream_override_is_guarded():
    from praisonaiagents.llm.llm import LLM

    started = threading.Event()

    class _OverrideLLM(LLM):
        def get_response_stream(self, **kwargs):
            started.set()
            for _ in range(200):
                time.sleep(0.02)
                yield ""

    llm = _OverrideLLM(model="openai/local-model")
    token = Token()

    def cancel_after_start():
        started.wait(1)
        time.sleep(0.15)
        token._event.set()

    threading.Thread(target=cancel_after_start, daemon=True).start()
    began = time.monotonic()
    out = "".join(_custom_agent(llm).iter_stream("hi", cancel_token=token))

    assert out == "Task interrupted: user"
    assert time.monotonic() - began < 0.8


def test_sync_usage_stream_exposes_provider_stream_for_unblocking():
    from praisonaiagents.llm.llm import LLM

    class _Provider:
        def __init__(self):
            self.response = object()
            self.completion_stream = object()
            self.closed = False

        def __iter__(self):
            return iter(())

        def close(self):
            self.closed = True

    provider = _Provider()
    llm = LLM(model="openai/local-model")
    wrapped = llm._track_stream_usage(provider)

    assert wrapped.response is provider.response
    assert wrapped.completion_stream is provider.completion_stream
    assert list(wrapped) == []
    wrapped.close()
    assert provider.closed


def test_explicit_token_cancels_stream_already_bound_to_another_token(monkeypatch):
    import litellm
    from praisonaiagents.llm.llm import LLM, _bind_agent_request_limiter

    release = threading.Event()

    def silent_completion(**kwargs):
        def stream():
            yield SimpleNamespace(choices=[])
            release.wait(2)
            yield SimpleNamespace(choices=[])

        return stream()

    monkeypatch.setattr(
        "praisonaiagents.llm.llm.check_model_request", lambda *args: None
    )
    monkeypatch.setattr(litellm, "completion", silent_completion)
    llm = LLM(model="openai/local-model")
    monkeypatch.setattr(llm, "_stream_usage_supported", lambda *args: False)
    bound, explicit = Token(), Token()
    explicit.cancel_later(0.15)
    started = time.monotonic()
    try:
        with _bind_agent_request_limiter(llm, None, bound):
            out = "".join(llm.get_response_stream(prompt="hi", cancel_token=explicit))
        elapsed = time.monotonic() - started
    finally:
        release.set()

    assert out == "Task interrupted: user"
    assert elapsed < 0.8
