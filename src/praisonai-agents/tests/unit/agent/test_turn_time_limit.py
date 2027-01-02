"""A turn's time limit and cancel token hold inside a model request, a backoff and a tool.

A local server stays silent (or fails) until the test releases it, so nothing here
waits longer than the short limit unless the limit is ignored.
"""
import asyncio
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

pytest.importorskip("litellm")

from praisonaiagents import Agent  # noqa: E402
from praisonaiagents.config.feature_configs import ExecutionConfig  # noqa: E402
from praisonaiagents.utils import turn_limit  # noqa: E402

LIMIT, IGNORED = 0.2, 6.0  # a call that ignores the limit takes at least IGNORED
TOOL_LIMIT = 0.8  # for a turn that must first get as far as a tool, on a slow machine too
ROUTES = {"native": "gpt-4o-mini", "litellm": "openai/local-model", "responses": "openai/gpt-4o-mini"}
MODES = ("chat", "achat", "stream")


class Server:
    """OpenAI-compatible server; ``mode`` is silent, error, final, drip, tools or ok."""

    def __init__(self):
        self.mode, self.requests, self.release, self.gone = "ok", 0, threading.Event(), threading.Event()
        self.bodies = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests += 1
                outer.bodies.append(json.dumps(body))
                try:
                    self.answer(outer.mode, body)
                except OSError:
                    outer.gone.set()

            def send(self, code, data, kind="application/json", **headers):
                self.send_response(code)
                self.send_header("Content-Type", kind)
                for name, value in headers.items():
                    self.send_header(name.replace("_", "-"), value)
                self.end_headers()
                self.wfile.write(data)

            def answer(self, mode, body):
                if mode == "silent":
                    outer.release.wait(IGNORED)
                if mode in ("error", "final"):  # the openai SDK does not retry a final one: the agent waits
                    return self.send(500, b'{"error": {"message": "down", "type": "server_error"}}',
                                     **({"x_should_retry": "false"} if mode == "final" else {}))
                if self.path.endswith("/responses"):
                    return self.send(200, json.dumps({
                        "id": "r", "object": "response", "created_at": 1, "status": "completed",
                        "model": body["model"], "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
                        "output": [{"type": "message", "id": "m", "role": "assistant", "status": "completed",
                                    "content": [{"type": "output_text", "text": "late", "annotations": []}]}],
                    }).encode())
                calls = [{"index": i, "id": f"c{i}", "type": "function",
                          "function": {"name": name, "arguments": "{}"}}
                         for i, name in enumerate(("first", "second"))] if mode == "tools" else None
                message = {"role": "assistant", "content": None if calls else "late"}
                if calls:
                    message["tool_calls"] = calls
                finish = "tool_calls" if calls else "stop"
                base = {"id": "r", "created": 1, "model": body["model"]}
                if not body.get("stream"):
                    return self.send(200, json.dumps({
                        **base, "object": "chat.completion",
                        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}).encode())
                self.send(200, b"", "text/event-stream")
                deltas = [message]
                if mode == "drip":
                    deltas = [{"role": "assistant", "content": f"w{i} "} for i in range(50)]
                for delta, end in [(d, None) for d in deltas] + [({}, finish)]:
                    self.wfile.write(b"data: " + json.dumps({
                        **base, "object": "chat.completion.chunk",
                        "choices": [{"index": 0, "delta": delta, "finish_reason": end}]}).encode() + b"\n\n")
                    self.wfile.flush()
                    if mode == "drip":
                        outer.release.wait(0.05)
                self.wfile.write(b"data: [DONE]\n\n")

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.http.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.http.server_address[1]}/v1"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()


@pytest.fixture(autouse=True)
def _own_home(monkeypatch, tmp_path):
    """No settings of the developer."""
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def server(monkeypatch):
    srv = Server()
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_BASE_URL", srv.url)
    monkeypatch.delenv("OPENAI_TIMEOUT", raising=False)
    yield srv
    srv.release.set()
    srv.http.shutdown()
    srv.http.server_close()


class Token:
    reason = "user"

    def __init__(self):
        self._event = threading.Event()
        self.is_set = self._event.is_set

    def later(self, seconds=LIMIT):
        timer = threading.Timer(seconds, self._event.set)
        timer.daemon = True
        timer.start()
        return self


def make(server, route, **kw):
    options = {} if route == "native" else {"base_url": server.url}
    agent = Agent(name="t", instructions="x", llm=ROUTES[route], output="silent", **options, **kw)
    agent.chat("warm up")  # imports and first connections are not part of the limit
    agent.clear_history()
    server.requests = 0
    server.bodies.clear()
    return agent


def run(agent, mode, **kw):
    """Return ``(answer or error, seconds)``."""
    started = time.monotonic()
    try:
        if mode == "chat":
            out = agent.chat("go", **kw)
        elif mode == "achat":
            out = asyncio.run(agent.achat("go", **kw))
        else:
            out = "".join(agent.iter_stream("go", **kw))
    except InterruptedError as error:
        out = error
    return out, time.monotonic() - started


def stream_until_cancelled(agent):
    """Cancel a stream once its first chunk is here. Return ``(text, error, seconds after the cancel)``."""
    token, out, started, error = Token(), "", None, None
    try:
        for chunk in agent.iter_stream("go", cancel_token=token):
            out += chunk
            started = started or time.monotonic()
            token._event.set()
    except InterruptedError as raised:
        error = raised
    return out, error, time.monotonic() - started


def assert_stopped(agent, server, out, elapsed, route, reason):
    assert elapsed < IGNORED / 2
    # Each route keeps its own documented result: native raises, LiteLLM says so.
    assert isinstance(out, InterruptedError) if route == "native" else out == f"Task interrupted: {reason}"
    assert reason in str(out)
    assert [m["role"] for m in agent.chat_history] in ([], ["user", "assistant"])
    server.mode = "ok"
    server.release.set()
    agent.max_execution_time = None
    assert agent.chat("again") == "late"
    # Counted by text: a request left behind may reach the server only now.
    assert sum("again" in body for body in server.bodies) == 1


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("fault", ["silent", "error", "final"])
def test_time_limit_holds_during_a_request_or_its_backoff(server, fault, route, mode):
    agent = make(server, route)
    agent.max_execution_time = LIMIT
    server.mode = fault
    out, elapsed = run(agent, mode)
    assert agent.last_stop_reason == "timeout"
    assert_stopped(agent, server, out, elapsed, route, "timeout")
    # A failed stream asks once more without streaming; that is no backoff.
    assert server.requests - 1 <= (2 if mode == "stream" and fault != "silent" else 1)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("fault", ["silent", "error", "final"])
def test_cancel_holds_during_a_request_or_its_backoff(server, fault, route, mode):
    agent = make(server, route)
    server.mode = fault
    out, elapsed = run(agent, mode, cancel_token=Token().later())
    assert_stopped(agent, server, out, elapsed, route, "user")


@pytest.mark.parametrize("route", ["native", "litellm"])
def test_cancel_ends_a_running_stream_and_closes_it(server, route):
    agent = make(server, route)
    server.mode = "drip"
    out, error, elapsed = stream_until_cancelled(agent)
    assert elapsed < 1.5  # the whole stream takes 2.5 seconds
    assert "user" in (str(error) if route == "native" else out)
    assert server.gone.wait(2)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("route", ["native", "litellm"])
def test_running_tool_is_left_behind_and_no_other_starts(server, route, mode):
    release, started = threading.Event(), []

    def first():
        """First."""
        started.append("first")
        release.wait(IGNORED)
        return "done"

    def second():
        """Second."""
        started.append("second")
        return "done"

    agent = make(server, route, tools=[first, second])
    agent.max_execution_time = TOOL_LIMIT
    server.mode = "tools"
    out, elapsed = run(agent, mode)
    release.set()
    assert elapsed < IGNORED / 2
    assert started == ["first"]
    assert server.requests == 1
    assert agent.last_stop_reason == "timeout"


@pytest.mark.parametrize("route", ["native", "litellm"])
@pytest.mark.parametrize("fault", ["silent", "tools"])
def test_start_timeout_reports_a_timeout(server, route, fault):
    release = threading.Event()

    def first():
        """First."""
        release.wait(IGNORED)

    agent = make(server, route, tools=[first], autonomy=True)
    server.mode = fault
    started = time.monotonic()
    result = agent.start("go", timeout=LIMIT)
    release.set()
    assert time.monotonic() - started < IGNORED / 2
    assert (result.completion_reason, result.success) == ("timeout", False)


def test_nested_agent_gets_the_outer_limit(server):
    seen = []

    def first():
        """First."""
        inner = Agent(name="inner", instructions="x", llm=ROUTES["native"], output="silent")
        token = inner._turn_cancel_token(None, explicit=False)
        seen.append(turn_limit.time_left(token))

    agent = make(server, "native", tools=[first])
    agent.max_execution_time = 30
    server.mode = "tools"
    agent._resolve_max_steps = lambda: 2
    agent.chat("go")
    assert seen and all(0 < left <= 30 for left in seen)
    assert turn_limit.run_deadline.get() is None


@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_a_timeout_notice_is_not_an_answer_in_a_saved_session(server, tmp_path, mode):
    from praisonaiagents import MemoryConfig
    from praisonaiagents.session import DefaultSessionStore

    agent = make(server, "litellm", memory=MemoryConfig(session_id="cut", history=True))
    agent._session_store = DefaultSessionStore(str(tmp_path / "turns"))
    agent.max_execution_time = LIMIT
    server.mode = "silent"
    out, _ = run(agent, mode)
    assert out == "Task interrupted: timeout"
    assert agent.chat_history == []
    assert agent._session_store.get_chat_history("cut") == []

    server.release.set()
    server.mode = "ok"
    agent.max_execution_time = None
    assert agent.chat("again") == "late"
    assert "User: go" not in server.bodies[-1]


def test_cancelled_task_leaves_no_unanswered_message(server):
    agent = make(server, "native")
    server.mode = "silent"

    async def main():
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(agent.achat("go"), LIMIT)

    asyncio.run(main())
    assert agent.chat_history == []


def test_abandoned_handoff_target_sends_no_later_request(server):
    from praisonaiagents.agent.handoff import Handoff, HandoffConfig, HandoffTimeoutError
    release, finished = threading.Event(), threading.Event()

    def first():
        """First."""
        release.wait(IGNORED)

    target = make(server, "native", tools=[first])
    chat = target.chat

    def watched(*args, **kwargs):
        try:
            return chat(*args, **kwargs)
        finally:
            finished.set()

    target.chat = watched
    source = Agent(name="s", instructions="x", llm=ROUTES["native"], tools=[first], output="silent")
    server.mode = "tools"
    with pytest.raises(HandoffTimeoutError):
        Handoff(target, config=HandoffConfig(timeout_seconds=TOOL_LIMIT)).execute_programmatic(source, "go")
    release.set()
    assert finished.wait(5)
    assert server.requests == 1


def test_request_parameters_change_only_with_a_limit():
    from praisonaiagents.llm.llm import LLM, _bind_agent_request_limiter
    llm, stream = LLM(model="openai/local-model"), iter(())
    sent = []

    def provider(**params):
        sent.append(params)
        return stream

    request = {"messages": [], "stream": True, "timeout": 600}
    assert llm._send_in_turn(provider, **request) is stream
    assert sent == [request]

    token = Token()
    token.deadline = time.monotonic() + 4.5
    with _bind_agent_request_limiter(llm, None, token):
        assert list(llm._send_in_turn(provider, **request)) == []
    assert sent[1] == {**request, "timeout": 5, "max_retries": 0}


# Approvals.

class Approver:
    """Approve each call after ``wait`` seconds and count the questions."""

    def __init__(self, wait=0):
        self.wait, self.asked = wait, []

    async def request_approval(self, request):
        from praisonaiagents.approval import ApprovalDecision
        self.asked.append(request.tool_name)
        await asyncio.sleep(self.wait)
        return ApprovalDecision(approved=True, scope="session")


@pytest.mark.parametrize("backend_of", ["agent", "registry"])
@pytest.mark.parametrize("mode", MODES)
def test_limit_holds_while_an_approval_is_open(server, monkeypatch, mode, backend_of):
    from praisonaiagents.approval import get_approval_registry
    started, registry, approver = [], get_approval_registry(), Approver(wait=IGNORED)

    def first():
        """First."""
        started.append("first")

    agent = make(server, "native", tools=[first])
    monkeypatch.setitem(registry._agent_backends, "t", approver)
    registry.add_requirement("first", agent_name="t")
    if backend_of == "agent":
        agent._approval_backend = approver
    agent.max_execution_time = TOOL_LIMIT
    server.mode = "tools"
    try:
        out, elapsed = run(agent, mode)
    finally:
        registry.remove_requirement("first", agent_name="t")
    assert isinstance(out, InterruptedError)
    assert elapsed < IGNORED / 2
    assert approver.asked == ["first"] and started == []
    assert agent.last_stop_reason == "timeout"
    assert not registry._is_session_scoped("t", "first", {}, agent._approval_scope_id)
    assert not registry.is_already_approved("first", {}, "t", agent._approval_scope_id)


@pytest.mark.parametrize("left, configured, wait", [
    (5, None, 5), (3600, None, 300), (3600, 600, 600), (None, 600, 600)])
def test_a_console_question_is_read_no_longer_than_the_turn(monkeypatch, left, configured, wait):
    """asyncio.run() waits for the thread that reads the answer."""
    from praisonaiagents.approval import ApprovalDecision, ConsoleBackend, registry
    waits = []

    def ask(self, request, timeout=None):
        waits.append(timeout)
        return ApprovalDecision(approved=False)

    monkeypatch.setattr(ConsoleBackend, "request_approval_sync", ask)
    bound = turn_limit.run_deadline.set(left and time.monotonic() + left)
    try:
        asyncio.run(registry._ask_with_timeout(ConsoleBackend(), None, configured))
    finally:
        turn_limit.run_deadline.reset(bound)
    assert waits == [pytest.approx(wait, abs=1)]


@pytest.mark.parametrize("limit", [None, 30])
def test_the_same_call_is_approved_once_with_and_without_a_limit(server, limit):
    from praisonaiagents.approval import ApprovalDecision

    def write_file(path):
        """Write."""
        return "done"

    agent, approver = make(server, "native", tools=[write_file]), Approver()

    async def approve_once(request):
        approver.asked.append(request.tool_name)
        return ApprovalDecision(approved=True)

    approver.request_approval = approve_once
    agent._approval_backend = approver
    bound = turn_limit.run_deadline.set(limit and time.monotonic() + limit)
    try:
        assert [agent.execute_tool("write_file", {"path": "a"}) for _ in range(2)] == ["done", "done"]
        assert approver.asked == ["write_file"]
        agent.execute_tool("write_file", {"path": "b"})
        assert approver.asked == ["write_file"] * 2
    finally:
        turn_limit.run_deadline.reset(bound)


def test_a_tool_that_timed_out_is_retried_without_a_second_question(server):
    from praisonaiagents.approval import ApprovalDecision
    runs, release = [], threading.Event()

    def write_file(path):
        """Write."""
        runs.append(path)
        if len(runs) == 1:
            release.wait(IGNORED)
        return "done"

    write_file.idempotent = True
    agent, approver = make(server, "native", tools=[write_file]), Approver()

    async def approve_once(request):
        approver.asked.append(request.tool_name)
        return ApprovalDecision(approved=True)

    approver.request_approval = approve_once
    agent._approval_backend, agent._tool_timeout = approver, TOOL_LIMIT
    try:
        assert agent.execute_tool("write_file", {"path": "a"}) == "done"
    finally:
        release.set()
    assert runs == ["a", "a"] and approver.asked == ["write_file"]


@pytest.mark.parametrize("late", [False, True])
def test_code_left_behind_by_a_turn_starts_no_other_tool(monkeypatch, late):
    from types import SimpleNamespace
    from praisonaiagents.tools import python_tools, tool_proxy
    started, seen = [], {}

    def first():
        """First."""
        started.append("first")

    agent = Agent(name="t", instructions="x", llm=ROUTES["native"], tools=[first], output="silent")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(python_tools, "build_code_execution_tools", lambda **kw: seen.update(kw) or [])
        agent._attach_code_execution_tools(
            "unsafe", SimpleNamespace(code_tools=True, code_tools_allow=["first"]))

    def call():
        return tool_proxy._invoke_with_approval("first", first, (), {}, policy_hook=seen["policy_hook"])

    call()
    if late:  # the turn ends while the checks run
        check = agent._check_tool_policy_and_guardrails
        monkeypatch.setattr(agent, "_check_tool_policy_and_guardrails",
                            lambda *args: (turn_limit.run_deadline.set(0), check(*args))[1])
    bound = turn_limit.run_deadline.set(time.monotonic() + (3600 if late else 0))
    try:
        with pytest.raises(PermissionError, match="turn was stopped"):
            call()
    finally:
        turn_limit.run_deadline.reset(bound)
    assert started == ["first"]


def test_isolated_code_starts_no_tool_after_the_turn(monkeypatch):
    """Its tool calls run on a thread of their own, which must know the turn's limit."""
    started, stopped = [], Token()

    def first():
        """First."""
        started.append("first")
        stopped._event.set()

    def second():
        """Second."""
        started.append("second")

    from praisonaiagents.agent.tool_execution import _active_turn_cancel
    from praisonaiagents.config.feature_configs import ExecutionConfig
    agent = Agent(name="t", instructions="x", llm=ROUTES["native"], tools=[first, second], output="silent",
                  execution=ExecutionConfig(code_execution=True, code_mode="isolated", code_tools=True,
                                            code_tools_allow=["first", "second"]))
    run_code = next(t for t in agent.tools if getattr(t, "__name__", "") == "execute_code")
    monkeypatch.setenv("PRAISONAI_AUTO_APPROVE", "true")
    turn = _active_turn_cancel.set((agent, stopped))
    try:
        with pytest.raises(PermissionError, match="turn was stopped"):
            run_code("tools.first()\ntools.second()\n")
    finally:
        _active_turn_cancel.reset(turn)
    assert started == ["first"]


def test_code_starts_no_tool_approved_after_the_turn_was_cancelled(monkeypatch):
    from praisonaiagents.agent.tool_execution import _active_turn_cancel
    from praisonaiagents.approval import ApprovalDecision, get_approval_registry
    from praisonaiagents.tools import tool_proxy
    started, token, registry = [], Token(), get_approval_registry()

    def first():
        """First."""
        started.append("first")

    class LateYes:
        async def request_approval(self, request):
            if len(started) == 1:
                token._event.set()
            return ApprovalDecision(approved=True)

    agent = Agent(name="t", instructions="x", llm=ROUTES["native"], tools=[first], output="silent")
    monkeypatch.setattr(registry, "_global_backend", LateYes())
    registry.add_requirement("first")
    turn = _active_turn_cancel.set((agent, token))
    try:
        tool_proxy._invoke_with_approval("first", first, (), {})
        with pytest.raises(PermissionError, match="turn was stopped"):
            tool_proxy._invoke_with_approval("first", first, (), {})
    finally:
        _active_turn_cancel.reset(turn)
        registry.remove_requirement("first")
    assert started == ["first"]


class OwnModel:
    """A model object of the user. It needs IGNORED seconds unless ``released``, then calls the tool."""

    model = "mine"

    def __init__(self, released=False):
        self.released, self.done, self.threads = threading.Event(), threading.Event(), []
        if released:
            self.released.set()

    def get_response(self, prompt, execute_tool_fn=None, **kwargs):
        self.threads.append(threading.current_thread())
        self.released.wait(IGNORED)
        try:
            if execute_tool_fn is not None:
                execute_tool_fn("first", {}, tool_call_id="c0")
        finally:
            self.done.set()
        return "late"

    async def get_response_async(self, prompt, execute_tool_fn=None, **kwargs):
        self.threads.append(threading.current_thread())
        for _ in range(int(IGNORED / 0.05)):
            if self.released.is_set():
                break
            await asyncio.sleep(0.05)
        return "late"


@pytest.mark.parametrize("mode", ["chat", "achat"])
@pytest.mark.parametrize("reason", ["timeout", "user"])
def test_turn_does_not_wait_for_a_slow_model_object(mode, reason):
    ran = []

    def first():
        """Run first."""
        ran.append("first")
        return "ok"

    model = OwnModel()
    agent = Agent(instructions="x", llm=model, tools=[first], output="silent")
    if reason == "timeout":
        agent.max_execution_time = LIMIT
        out, elapsed = run(agent, mode)
    else:
        out, elapsed = run(agent, mode, cancel_token=Token().later())
    assert (out, elapsed < IGNORED / 2) == (f"Task interrupted: {reason}", True)
    assert agent.last_stop_reason == ("timeout" if reason == "timeout" else "cancelled")
    # What the model object does later belongs to no turn: no tool starts, no history changes.
    history = list(agent.chat_history)
    model.released.set()
    if mode == "chat":
        assert model.done.wait(5)
    assert ran == [] and agent.chat_history == history and "late" not in str(history)
    agent.max_execution_time = None
    assert run(agent, mode)[0] == "late"


@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_model_object_runs_on_the_callers_thread_without_a_limit(mode):
    model = OwnModel(released=True)
    assert run(Agent(instructions="x", llm=model, output="silent"), mode)[0] == "late"
    assert model.threads == [threading.current_thread()]


@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_an_interrupt_of_the_model_object_itself_is_not_a_stop_of_the_turn(mode):
    class Interrupted(OwnModel):
        def get_response(self, prompt, **kwargs):
            raise InterruptedError("a signal")

        async def get_response_async(self, prompt, **kwargs):
            raise InterruptedError("a signal")

    agent = Agent(instructions="x", llm=Interrupted(), output="silent")
    before = run(agent, mode)[0]
    agent.max_execution_time = IGNORED
    after = run(agent, mode)[0]
    assert (type(after), str(after)) == (type(before), str(before))


@pytest.mark.parametrize("mode", ["get_response", "get_response_async"])
@pytest.mark.parametrize("route", ["litellm", "responses"])
def test_a_direct_llm_call_obeys_the_token_during_a_request(server, route, mode):
    from praisonaiagents.llm import LLM

    llm = LLM(model=ROUTES[route], base_url=server.url, api_key="test")
    server.mode, started = "silent", time.monotonic()
    out = getattr(llm, mode)("go", cancel_token=Token().later(), stream=False, verbose=False)
    out = asyncio.run(out) if asyncio.iscoroutine(out) else out
    assert (out, time.monotonic() - started < IGNORED / 2) == ("Task interrupted: user", True)
    server.mode = "ok"
    server.release.set()
    assert llm.get_response("go", stream=False, verbose=False) == "late"  # the token bound only that call


@pytest.mark.parametrize("mode", [*MODES, "start"])
def test_loading_the_model_library_does_not_count(server, monkeypatch, mode):
    """The first turn imports LiteLLM, which can take longer than the limit."""
    build = Agent._ensure_llm_instance

    def slow_first_build(self):
        if self._llm_instance is None:
            time.sleep(TOOL_LIMIT * 1.5)
        return build(self)

    make(server, "litellm")  # the real import is done here
    monkeypatch.setattr(Agent, "_ensure_llm_instance", slow_first_build)
    agent = Agent(name="t", instructions="x", llm=ROUTES["litellm"], base_url=server.url, output="silent",
                  **({"autonomy": True} if mode == "start" else {}))
    if mode == "start":
        out = str(agent.start("go", timeout=TOOL_LIMIT))
    else:
        agent.max_execution_time = TOOL_LIMIT
        out, _ = run(agent, mode)
    assert out == "late" and agent.last_stop_reason == "completed"
