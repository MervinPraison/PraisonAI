"""The agent's own approval backend governs loop verdicts, and a console prompt without a terminal can't hang forever."""

import io
import os
import sys
import time

import pytest

from praisonaiagents import Agent
from praisonaiagents.approval import get_approval_registry
from praisonaiagents.approval import backends as approval_backends
from praisonaiagents.approval.backends import ConsoleBackend
from praisonaiagents.approval.protocols import ApprovalConfig, ApprovalDecision, ApprovalRequest


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PRAISONAI_AUTO_APPROVE", raising=False)
    monkeypatch.setattr(Agent, "_is_interactive_session", staticmethod(lambda: False))
    registry = get_approval_registry()
    monkeypatch.setattr(registry, "_agent_backends", {})
    monkeypatch.setattr(registry, "_global_backend", None)
    registry.clear_approved()
    yield
    get_approval_registry().clear_approved()


class _Recorder:
    def __init__(self, approved):
        self.approved, self.requests = approved, []

    def request_approval_sync(self, request, timeout=None):
        self.requests.append(request)
        self.timeouts = getattr(self, "timeouts", []) + [timeout]
        return ApprovalDecision(approved=self.approved, reason="recorder")

    async def request_approval(self, request):
        return self.request_approval_sync(request)


_VERDICT = {"stuck": True, "level": "critical", "detector": "generic_repeat", "count": 20}


@pytest.mark.parametrize("approved", [True, False])
def test_loop_verdict_asks_the_agents_own_backend(approved):
    backend = _Recorder(approved)
    agent = Agent(name="own-backend", instructions="x", model="gpt-4o-mini", approval=backend, output="silent")
    assert agent._doom_loop_approved("get_weather", {"city": "Paris"}, _VERDICT) is approved
    assert [r.tool_name for r in backend.requests] == ["__doom_loop__"]


@pytest.mark.asyncio
async def test_async_loop_verdict_asks_the_agents_own_backend():
    backend = _Recorder(True)
    agent = Agent(name="own-backend-async", instructions="x", model="gpt-4o-mini", approval=backend, output="silent")
    assert await agent._doom_loop_approved_async("get_weather", {"city": "Paris"}, _VERDICT) is True
    assert len(backend.requests) == 1


def test_loop_verdict_uses_the_agents_approval_timeout():
    backend = _Recorder(True)
    agent = Agent(name="own-timeout", instructions="x", model="gpt-4o-mini",
                  approval=ApprovalConfig(backend=backend, timeout=5), output="silent")
    assert agent._doom_loop_approved("get_weather", {"city": "Paris"}, _VERDICT) is True
    assert backend.timeouts == [5]


def test_loop_approval_from_a_stopped_turn_is_dropped(monkeypatch):
    backend = _Recorder(True)
    agent = Agent(name="stopped-turn", instructions="x", model="gpt-4o-mini", approval=backend, output="silent")
    monkeypatch.setattr(agent, "_current_turn_liveness", lambda: (lambda: False))
    assert agent._doom_loop_approved("get_weather", {"city": "Paris"}, _VERDICT) is False


def test_approval_true_does_not_switch_off_the_loop_check():
    agent = Agent(name="auto", instructions="x", model="gpt-4o-mini", approval=True, output="silent")
    assert agent._doom_loop_approved("get_weather", {"city": "Paris"}, _VERDICT) is False


def test_global_backend_still_used_when_the_agent_has_none():
    registry = get_approval_registry()
    backend = _Recorder(True)
    registry.set_backend(backend, agent_name="global-only")
    try:
        agent = Agent(name="global-only", instructions="x", model="gpt-4o-mini", output="silent")
        assert agent._doom_loop_approved("get_weather", {"city": "Paris"}, _VERDICT) is True
        assert len(backend.requests) == 1
    finally:
        registry.remove_backend("global-only")


@pytest.fixture
def pipe_stdin(monkeypatch):
    """Point stdin at a pipe; yields a writer. Waits for any stalled reader to finish afterwards."""
    read_fd, write_fd = os.pipe()
    stdin = os.fdopen(read_fd, "r")
    monkeypatch.setattr(sys, "stdin", stdin)
    open_fds = [write_fd]
    yield lambda data: os.write(write_fd, data)
    for fd in open_fds:
        os.close(fd)  # EOF releases a reader still blocked on the pipe
    deadline = time.monotonic() + 5
    while approval_backends._stdin_stalled.is_set() and time.monotonic() < deadline:
        time.sleep(0.01)
    stdin.close()


def _request():
    return ApprovalRequest(tool_name="write_file", arguments={"path": "a.txt"}, risk_level="high", agent_name="a")


def test_console_prompt_on_a_silent_pipe_denies_after_the_wait(pipe_stdin):
    started = time.monotonic()
    decision = ConsoleBackend().request_approval_sync(_request(), timeout=0.3)
    assert decision.approved is False
    assert "no terminal" in decision.reason
    assert time.monotonic() - started < 5


def test_later_prompts_on_a_stalled_pipe_deny_at_once(pipe_stdin):
    ConsoleBackend().request_approval_sync(_request(), timeout=0.3)
    started = time.monotonic()
    decision = ConsoleBackend().request_approval_sync(_request(), timeout=30)
    assert decision.approved is False
    assert time.monotonic() - started < 1


def test_a_late_answer_frees_stdin_for_the_next_prompt(pipe_stdin):
    ConsoleBackend().request_approval_sync(_request(), timeout=0.3)
    pipe_stdin(b"o\n")  # the expired prompt takes this line and lets go of stdin
    deadline = time.monotonic() + 5
    while approval_backends._stdin_stalled.is_set() and time.monotonic() < deadline:
        time.sleep(0.01)
    pipe_stdin(b"o\n")
    assert ConsoleBackend().request_approval_sync(_request(), timeout=5).approved is True


def test_console_prompt_still_reads_a_piped_answer(pipe_stdin):
    pipe_stdin(b"o\n")
    assert ConsoleBackend().request_approval_sync(_request(), timeout=5).approved is True


class _AnswerOncePromptIsSeen(io.StringIO):
    """A caller that sends *data* when flushed output shows *text*."""

    def __init__(self, send, text, data):
        super().__init__()
        self._send, self._text, self._data = send, text, data

    def flush(self):
        if self._data and self._text in self.getvalue():
            self._send(self._data)
            self._data = b""


def test_ready_only_prompt_is_shown_before_it_waits(pipe_stdin, monkeypatch):
    monkeypatch.setattr(sys, "stdout", _AnswerOncePromptIsSeen(pipe_stdin, "Choice", b"o\n"))
    assert ConsoleBackend(ready_answers_only=True).request_approval_sync(_request(), timeout=10).approved is True


@pytest.mark.parametrize("sent", [b"", b"x\n"])
def test_ready_only_prompt_on_a_silent_pipe_is_denied(pipe_stdin, sent):
    pipe_stdin(sent)
    started = time.monotonic()
    decision = ConsoleBackend(ready_answers_only=True).request_approval_sync(_request(), timeout=30)
    assert decision.approved is False and "no terminal" in decision.reason
    assert time.monotonic() - started < 10


@pytest.mark.skipif(sys.platform == "win32", reason="no select on a pipe")
def test_an_interrupted_wait_leaves_the_prompt_free(pipe_stdin, monkeypatch):
    import select
    import threading

    lock = threading.Lock()
    monkeypatch.setattr(approval_backends, "_console_prompt_lock", lock)

    def interrupted(*args):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(select, "select", interrupted)
        try:
            ConsoleBackend(ready_answers_only=True).request_approval_sync(_request(), timeout=5)
        except KeyboardInterrupt:
            pass
    assert lock.acquire(timeout=5)
    lock.release()


@pytest.mark.parametrize("sent, expected", [
    (b"o\ns\n", [("once", None), ("session", None)]),
    ("d\r\nnur lesen \u00e4\u20ac\r\no\r\n".encode(), [(None, "nur lesen \u00e4\u20ac"), ("once", None)]),
])
def test_ready_only_prompts_use_answers_sent_together(pipe_stdin, monkeypatch, sent, expected):
    sys.stdin.reconfigure(encoding="utf-8")
    pipe_stdin(sent)
    decisions = [ConsoleBackend(ready_answers_only=True).request_approval_sync(_request(), timeout=10)
                 for _ in expected]
    assert [(d.scope if d.approved else None, d.feedback) for d in decisions] == expected


@pytest.mark.parametrize("text", ["one\ntwo", "one\r\ntwo"])
@pytest.mark.parametrize("ending", ["", "\n"])
def test_read_ready_line_reads_to_the_end_of_input(tmp_path, monkeypatch, text, ending):
    (tmp_path / "in").write_bytes((text + ending).encode())
    with open(tmp_path / "in") as stdin:
        for stream in (stdin, io.StringIO((text + ending).replace("\r", ""))):
            monkeypatch.setattr(sys, "stdin", stream)
            assert [approval_backends.read_ready_line() for _ in range(2)] == ["one", "two"]
            with pytest.raises(EOFError):
                approval_backends.read_ready_line()


def test_read_ready_line_starts_with_text_python_already_buffered(pipe_stdin):
    pipe_stdin(b"first\nsecond\n")
    assert sys.stdin.readline() == "first\n"  # takes both lines off the pipe
    pipe_stdin(b"third\n")
    assert approval_backends.read_ready_line() == "second"


@pytest.fixture(params=["select", "peek"])
def poll(request, monkeypatch):
    """Both ways to look at a pipe; off Windows, stand-ins answer for its two modules."""
    if sys.platform == "win32":
        return
    if request.param == "peek":
        import fcntl
        import select
        import struct
        import termios
        from types import SimpleNamespace

        def peek(fd, size):
            held = struct.unpack("i", fcntl.ioctl(fd, termios.FIONREAD, b"\0" * 4))[0]
            if not held and select.select([fd], [], [], 0)[0]:
                raise BrokenPipeError
            return held, 0

        monkeypatch.setitem(sys.modules, "_winapi", SimpleNamespace(PeekNamedPipe=peek))
        monkeypatch.setitem(sys.modules, "msvcrt", SimpleNamespace(get_osfhandle=lambda fd: fd))
        monkeypatch.setattr(sys, "platform", "win32")


@pytest.mark.parametrize("sent", [b"", b"o", b"o\r", b"\xc3"])
def test_a_line_that_does_not_end_is_no_answer(poll, pipe_stdin, sent):
    pipe_stdin(sent)
    started = time.monotonic()
    with pytest.raises(TimeoutError):
        approval_backends.read_ready_line()
    assert time.monotonic() - started < 5
    pipe_stdin(b"o\ns\n")  # the end of the line that was given up, and the next answer
    assert approval_backends.read_ready_line() == ("s" if sent else "o")


def test_a_line_that_never_ends_is_read_for_a_moment_only(monkeypatch):
    monkeypatch.setattr(approval_backends, "_stdin_ready", lambda wait: True)
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BufferedReader(_Endless())))
    started = time.monotonic()
    with pytest.raises(TimeoutError):
        approval_backends.read_ready_line()
    assert time.monotonic() - started < 5


class _Endless(io.RawIOBase):
    def readable(self):
        return True

    def readinto(self, buffer):
        buffer[:] = b"x" * len(buffer)
        return len(buffer)


def test_ready_only_prompt_is_denied_when_the_answer_does_not_end(poll, pipe_stdin):
    pipe_stdin(b"o")
    started = time.monotonic()
    decision = ConsoleBackend(ready_answers_only=True).request_approval_sync(_request(), timeout=30)
    assert decision.approved is False and "no terminal" in decision.reason
    assert time.monotonic() - started < 10


@pytest.mark.asyncio
async def test_async_loop_console_receives_timeout(monkeypatch):
    backend = ConsoleBackend()
    received = []

    def prompt(request, timeout=None):
        received.append(timeout)
        return ApprovalDecision(approved=False, reason="no")

    monkeypatch.setattr(backend, "request_approval_sync", prompt)
    agent = Agent(instructions="x", approval=ApprovalConfig(backend=backend, timeout=2), output="silent")
    assert not await agent._doom_loop_approved_async("example", {}, _VERDICT)
    assert received == [2]


def test_prompt_waiting_for_lock_does_not_mark_stdin_stalled(monkeypatch):
    import threading

    monkeypatch.setattr(approval_backends, "_stdin_is_terminal", lambda: False)
    monkeypatch.setattr(approval_backends, "_stdin_stalled", threading.Event())
    with approval_backends._console_prompt_lock:
        assert not ConsoleBackend().request_approval_sync(_request(), timeout=0.02).approved
    assert not approval_backends._stdin_stalled.is_set()


@pytest.mark.parametrize("timeout", [0, -1])
def test_loop_uses_backend_default_when_timeout_nonpositive(timeout):
    class DefaultTimeout(_Recorder):
        def request_approval_sync(self, request, timeout=7):
            return super().request_approval_sync(request, timeout)

    backend = DefaultTimeout(True)
    agent = Agent(instructions="x", approval=ApprovalConfig(backend=backend, timeout=timeout), output="silent")
    assert agent._doom_loop_approved("example", {}, _VERDICT)
    assert backend.timeouts == [7]


@pytest.mark.parametrize("answer", [True, False])
def test_sync_path_awaits_an_async_callback(answer):
    """An ``async def`` callback must decide on the sync path too, not its truthy coroutine."""
    from praisonaiagents.approval.backends import CallbackBackend
    from praisonaiagents.approval.protocols import ApprovalRequest

    async def callback(tool_name, arguments, risk_level):
        return answer

    decision = CallbackBackend(callback).request_approval_sync(
        ApprovalRequest(tool_name="t", arguments={}, risk_level="high")
    )
    assert decision.approved is answer


@pytest.mark.asyncio
async def test_async_loop_awaits_callable_object():
    class Deny:
        async def __call__(self, tool_name, arguments, risk_level):
            return False

    backend = approval_backends.CallbackBackend(Deny())
    agent = Agent(instructions="x", approval=backend, output="silent")
    assert await agent._doom_loop_approved_async("example", {}, _VERDICT) is False


def test_sync_loop_rejects_late_approval():
    def delayed(tool_name, arguments, risk_level):
        time.sleep(0.03)
        return True

    backend = approval_backends.CallbackBackend(delayed)
    agent = Agent(instructions="x", approval=ApprovalConfig(backend=backend, timeout=0.01), output="silent")
    assert agent._doom_loop_approved("example", {}, _VERDICT) is False


@pytest.mark.asyncio
@pytest.mark.parametrize("configured", [0, 0.01])
async def test_async_loop_rejects_approval_after_timeout_suppressed(monkeypatch, configured):
    import asyncio

    class Late(_Recorder):
        async def request_approval(self, request):
            try:
                await asyncio.sleep(5)
            except asyncio.CancelledError:
                return ApprovalDecision(approved=True)

    monkeypatch.setattr(get_approval_registry(), "timeout", 0.01)
    agent = Agent(instructions="x", approval=ApprovalConfig(backend=Late(True), timeout=configured), output="silent")
    assert await agent._doom_loop_approved_async("example", {}, _VERDICT) is False
