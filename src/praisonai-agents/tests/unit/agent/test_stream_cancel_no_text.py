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
