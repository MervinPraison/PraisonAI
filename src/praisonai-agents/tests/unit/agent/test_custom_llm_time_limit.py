"""A backend object of the user's own cannot hold chat()/achat() past the turn's limit or a cancel.

The backend stays silent until the test releases it, so nothing here waits long
unless the limit is ignored.
"""
import asyncio
import threading
import time

import pytest

from praisonaiagents import Agent
from praisonaiagents.agent.chat_mixin import _achat_or_raise_if_cut, _chat_or_raise_if_cut
from praisonaiagents.agent.interrupt import InterruptController
from praisonaiagents.config.feature_configs import ExecutionConfig

LIMIT, IGNORED = 2.0, 20.0


class Backend:
    """Answers "a1", "a2"...; the call numbered ``silent`` answers only when released."""

    model = "own"

    def __init__(self, silent=1, tool=False):
        self.silent, self.tool, self.calls = silent, tool, 0
        self.release, self.asked, self.cancelled, self.late = threading.Event(), threading.Event(), False, []
        self.done = threading.Event()

    def _late_tool(self, options):
        if self.tool:
            self.late.append(options["execute_tool_fn"]("note", {}))
        self.done.set()

    def get_response(self, prompt, **options):
        self.calls += 1
        number = self.calls
        if number == self.silent:
            self.asked.set()
            self.release.wait(IGNORED)
            self._late_tool(options)
        return f"a{number}"

    async def get_response_async(self, prompt, **options):
        self.calls += 1
        number = self.calls
        if number == self.silent:
            self.asked.set()
            try:
                await asyncio.sleep(IGNORED)
            except asyncio.CancelledError:
                self.cancelled = True
                raise
        return f"a{number}"


class Token:
    reason = "user"

    def __init__(self):
        self.event = threading.Event()

    def is_set(self):
        return self.event.is_set()


@pytest.fixture(autouse=True)
def _own_home(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


def make(backend, limit=LIMIT, **options):
    # The first turn's imports are not part of the limit.
    Agent(name="warm up", instructions="x", llm=Backend(silent=0), output="silent").chat("hi")
    return Agent(name="a", instructions="x", llm=backend, output="silent",
                 execution=ExecutionConfig(max_execution_time=limit), **options)


def run(agent, mode, **options):
    began = time.monotonic()
    reply = agent.chat("hi", **options) if mode == "chat" else asyncio.run(agent.achat("hi", **options))
    return reply, time.monotonic() - began


@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_the_limit_ends_the_wait_for_the_backend(mode):
    backend = Backend()
    agent = make(backend)
    reply, elapsed = run(agent, mode)
    backend.release.set()
    assert reply == "Task interrupted: timeout"
    assert elapsed < IGNORED / 2
    assert agent.last_stop_reason == "timeout"
    assert backend.cancelled is (mode == "achat")
    agent.max_execution_time = None
    assert backend.calls == 1 and run(agent, mode)[0] == "a2"


@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_a_cancel_ends_the_wait_for_the_backend(mode):
    backend, token = Backend(), Token()
    agent = make(backend, limit=None)

    def cancel():
        backend.asked.wait(IGNORED)
        token.event.set()

    threading.Thread(target=cancel, daemon=True).start()
    reply, elapsed = run(agent, mode, cancel_token=token)
    backend.release.set()
    assert reply == "Task interrupted: user"
    assert elapsed < IGNORED / 2
    assert agent.last_stop_reason == "cancelled"


@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_the_limit_holds_when_a_guardrail_asks_again(mode):
    backend = Backend(silent=2)
    agent = make(backend, guardrails=lambda output: (output.raw != "a1", "again"))
    reply, elapsed = run(agent, mode)
    backend.release.set()
    assert reply == "Task interrupted: timeout"
    assert elapsed < IGNORED / 2


@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_callers_that_need_an_answer_see_the_cut(mode):
    backend = Backend()
    agent = make(backend)
    with pytest.raises(InterruptedError, match="timeout"):
        if mode == "chat":
            _chat_or_raise_if_cut(agent, "hi")
        else:
            asyncio.run(_achat_or_raise_if_cut(agent, "hi"))
    backend.release.set()


@pytest.mark.parametrize("cut", ["limit", "interrupt"])
def test_a_backend_left_behind_starts_no_tool(cut):
    ran = []

    def note():
        """Note."""
        ran.append(True)

    backend, controller = Backend(tool=True), InterruptController()
    agent = make(backend, limit=LIMIT if cut == "limit" else None, tools=[note], interrupt_controller=controller)
    if cut == "interrupt":
        threading.Thread(target=lambda: backend.asked.wait(IGNORED) and controller.request("user"),
                         daemon=True).start()
    assert run(agent, "chat")[0] == f"Task interrupted: {'timeout' if cut == 'limit' else 'user'}"
    assert run(agent, "chat")[0] == "a2"  # the next turn is not stopped, and does not free the last one
    backend.release.set()
    assert backend.done.wait(IGNORED)
    assert not ran and "not started" in str(backend.late)


@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_an_answer_in_time_and_the_backends_own_error_are_unchanged(mode):
    assert run(make(Backend(silent=0), limit=60), mode)[0] == "a1"

    class Broken(Backend):
        def get_response(self, prompt, **options):
            raise InterruptedError("mine")

        async def get_response_async(self, prompt, **options):
            raise InterruptedError("mine")

    agent = make(Broken(), limit=60)
    with pytest.warns(FutureWarning, match="InterruptedError"):
        assert run(agent, mode)[0] is None
    assert str(agent._last_error) == "mine"


def test_without_a_limit_the_backend_runs_on_the_callers_thread():
    class Where(Backend):
        def get_response(self, prompt, **options):
            return threading.current_thread().name

    assert run(make(Where(), limit=None), "chat")[0] == threading.current_thread().name
