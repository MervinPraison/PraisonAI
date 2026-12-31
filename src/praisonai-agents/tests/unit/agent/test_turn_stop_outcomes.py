"""What a turn stopped by its time limit or its cancel token reports, and what it leaves alone.

Uses the local server of ``test_turn_time_limit``; nothing leaves the machine.
"""
import asyncio
import json
import threading
import time
from types import SimpleNamespace

import pytest

pytest.importorskip("litellm")

from praisonaiagents import Agent, AgentTeam, Task  # noqa: E402
from praisonaiagents.agent import chat_mixin  # noqa: E402
from praisonaiagents.agent.handoff import Handoff  # noqa: E402
from praisonaiagents.agent.interrupt import InterruptController  # noqa: E402
from praisonaiagents.config.feature_configs import ExecutionConfig  # noqa: E402
from praisonaiagents.hooks import before_tool  # noqa: E402
from praisonaiagents.tools import RetryPolicy  # noqa: E402
from praisonaiagents.tools.call_executor import DeferredToolResult, get_deferred_resolver  # noqa: E402
from praisonaiagents.utils import turn_limit  # noqa: E402

from .test_turn_time_limit import (  # noqa: E402,F401
    IGNORED, LIMIT, MODES, ROUTES, TOOL_LIMIT, Token, _own_home, make, run, server, stream_until_cancelled,
)

TWO_ROUTES = ("native", "litellm")


def answer_with(server, modes):
    """Answer request ``n`` in mode ``modes[n]``, and the rest in the last one."""
    handler = server.http.RequestHandlerClass
    answer, sent = handler.answer, []

    def next_mode(self, mode, body):
        sent.append(body)
        answer(self, modes[min(len(sent), len(modes)) - 1], body)

    handler.answer = next_mode
    return sent


def two_tools(first, second=None):
    def ok():
        """Second."""
        return "ok"

    second = second or ok
    first.__name__, second.__name__ = "first", "second"
    first.__doc__ = first.__doc__ or "First."
    return [first, second]


def turn_steps():
    return [t for t in threading.enumerate() if t.name == "turn-step"]


# A member's own limit is a failed task, not an answer and not the end of the team.

def run_team(team, start):
    return asyncio.run(team.astart()) if start == "astart" else team.start()


@pytest.mark.parametrize("start", ["start", "astart"])
@pytest.mark.parametrize("route", ROUTES)
def test_member_out_of_time_fails_its_task_and_the_team_goes_on(server, route, start):
    slow, other = make(server, route), make(server, route)
    slow.max_execution_time = LIMIT
    server.http.RequestHandlerClass.answer = (
        lambda self, mode, body, answer=server.http.RequestHandlerClass.answer:
        answer(self, "silent" if "slow one" in json.dumps(body) else "ok", body))
    first = Task(name="a", description="slow one", expected_output="x", agent=slow, on_error="continue")
    second = Task(name="b", description="next", expected_output="x", agent=other)
    run_team(AgentTeam(agents=[slow, other], tasks=[first, second], output="silent"), start)
    assert (first.status, first.result) == ("failed", None)
    assert "timeout" in str(first._last_error)
    assert (second.status, second.result.raw) == ("completed", "late")
    assert server.requests == 2  # not retried


@pytest.mark.parametrize("start", ["start", "astart"])
@pytest.mark.parametrize("route", TWO_ROUTES)
def test_member_out_of_time_in_a_tool_fails_its_task(server, route, start):
    release = threading.Event()

    def first():
        release.wait(IGNORED)

    agent = make(server, route, tools=two_tools(first))
    agent.max_execution_time = TOOL_LIMIT
    server.mode = "tools"
    task = Task(description="go", expected_output="x", agent=agent)
    run_team(AgentTeam(agents=[agent], tasks=[task], output="silent"), start)
    release.set()
    assert (task.status, task.result, server.requests) == ("failed", None, 1)


def test_cancel_still_stops_the_team(server):
    controller = InterruptController()
    agent, other = make(server, "native", interrupt_controller=controller), make(server, "native")
    server.mode = "silent"
    tasks = [Task(description="go", expected_output="x", agent=a) for a in (agent, other)]
    threading.Timer(LIMIT, controller.request).start()
    with pytest.raises(InterruptedError):
        AgentTeam(agents=[agent, other], tasks=tasks, output="silent").start()
    assert (tasks[1].status, server.requests) == ("not started", 1)


def test_team_out_of_time_is_not_a_members_limit(server):
    agent = make(server, "native")
    agent.max_execution_time = 30
    server.mode = "silent"
    team = AgentTeam(agents=[agent], tasks=[Task(description="go", expected_output="x", agent=agent)], output="silent")
    outer = turn_limit.run_deadline.set(time.monotonic() + LIMIT)
    try:
        with pytest.raises(InterruptedError):
            team.start()
    finally:
        turn_limit.run_deadline.reset(outer)


@pytest.mark.parametrize("run_async", [False, True])
@pytest.mark.parametrize("route", ROUTES)
def test_handoff_to_an_agent_out_of_time_fails(server, route, run_async):
    target, source = make(server, route), make(server, route)
    target.max_execution_time = LIMIT
    server.mode = "silent"
    handoff = Handoff(target)
    result = (asyncio.run(handoff.execute_async(source, "go")) if run_async
              else handoff.execute_programmatic(source, "go"))
    assert (result.success, result.response) == (False, None)
    assert "timeout" in result.error


# Requests around the answer obey the turn too.

@pytest.mark.parametrize("how", ["limit", "cancel"])
@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_reflection_ends_with_the_turn(server, mode, how, caplog):
    agent = make(server, "native", reflection=True)
    server.requests = 0
    caplog.clear()
    answer_with(server, ["ok", "silent"])
    stop = {}
    if how == "limit":
        agent.max_execution_time = TOOL_LIMIT
    else:
        stop["cancel_token"] = Token().later(TOOL_LIMIT)
    out, elapsed = run(agent, mode, **stop)
    assert isinstance(out, InterruptedError)
    assert elapsed < IGNORED / 2
    assert server.requests == 2
    assert agent.chat_history == []
    assert "Reflection parsing failed" not in caplog.text  # the stop is not a bad reflection


def test_stream_that_falls_back_keeps_its_limit(server):
    """The request without streaming gets the time that is left, not a new limit."""
    agent, deadlines, enter = make(server, "native"), [], chat_mixin._enter_turn

    def watched(agent, cancel):
        deadlines.append(cancel.deadline)
        return enter(agent, cancel)

    server.mode = "error"
    agent._openai_client.sync_client.max_retries = 0
    agent.max_execution_time = 30
    started = time.monotonic()
    stream = agent.iter_stream("go")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(chat_mixin, "_enter_turn", watched)
        patch.setattr(chat_mixin.ChatMixin, "_stream_fallback_chat",
                      lambda *args, run=chat_mixin.ChatMixin._stream_fallback_chat:
                      (setattr(server, "mode", "ok"), time.sleep(LIMIT), run(*args))[-1])
        assert "".join(stream) == "late"
    assert deadlines and deadlines[-1] - started < 30 + LIMIT


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_wait_before_a_tool_retry_ends_with_the_turn(server, mode):
    def first():
        raise ConnectionError("connection reset")

    agent = make(server, "native", tools=two_tools(first))
    agent.tool_retry_policy = agent._tool_retry_policy = RetryPolicy(
        max_attempts=2, initial_delay_ms=20_000, max_delay_ms=20_000, backoff_factor=1, jitter=False)
    turn, started = chat_mixin._enter_turn(agent, Token().later()), time.monotonic()
    try:
        result = (agent.execute_tool("first", {}) if mode == "sync"
                  else asyncio.run(agent.execute_tool_async("first", {})))
    finally:
        chat_mixin._exit_turn(agent, turn)
    assert time.monotonic() - started < 10
    assert "was not started" in result["error"]


@pytest.mark.parametrize("cut_by, failures", [("turn", 0), ("tool", 1)])
def test_only_the_tools_own_timeout_counts_against_it(server, cut_by, failures):
    async def first():
        await asyncio.sleep(30)

    agent = make(server, "native", tools=two_tools(first))
    if cut_by == "tool":
        agent._tool_timeout = LIMIT
    breaker = agent._get_tool_circuit_breaker("first")
    before = breaker.stats.failure_count
    limit = turn_limit.run_deadline.set(time.monotonic() + (LIMIT if cut_by == "turn" else 30))
    try:
        assert asyncio.run(agent.execute_tool_async("first", {}))["timeout"] is True
    finally:
        turn_limit.run_deadline.reset(limit)
    assert breaker.stats.failure_count - before == failures


def test_a_timeout_the_tool_raised_itself_is_not_the_turns_limit(server):
    async def first():
        raise asyncio.TimeoutError("database is slow")

    first.retry_policy = RetryPolicy(max_attempts=1)
    results = []
    for seconds in (None, 30):  # the same answer without and with a limit
        agent = make(server, "native", tools=[first])
        limit = turn_limit.run_deadline.set(seconds and time.monotonic() + seconds)
        try:
            results.append(asyncio.run(agent.execute_tool_async("first", {})))
        finally:
            turn_limit.run_deadline.reset(limit)
    assert "database is slow" in results[0]["error"]
    assert results[1] == results[0]


# One outcome on the native route, wherever the stop lands.

@pytest.mark.parametrize("how", ["limit", "cancel"])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("route", TWO_ROUTES)
def test_stop_during_a_tool_reports_like_a_stop_during_a_request(server, route, mode, how):
    token = Token()

    def first():
        if how == "cancel":
            token._event.set()
        else:
            time.sleep(TOOL_LIMIT * 2)

    agent = make(server, route, tools=two_tools(first))
    server.mode = "tools"
    agent.max_execution_time = TOOL_LIMIT if how == "limit" else None
    out, _ = run(agent, mode, **({"cancel_token": token} if how == "cancel" else {}))
    reason = "timeout" if how == "limit" else "user"
    assert isinstance(out, InterruptedError) if route == "native" else out == f"Task interrupted: {reason}"
    assert reason in str(out)
    assert agent.last_stop_reason == ("timeout" if how == "limit" else "cancelled")
    assert server.requests == 1


@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_limit_reached_before_the_first_request_is_not_a_silent_none(server, mode):
    agent = make(server, "native")
    agent.max_execution_time = 1e-6
    out, _ = run(agent, mode)
    assert isinstance(out, InterruptedError)
    assert server.requests == 0


@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_limit_reached_in_a_tool_hook_is_not_a_tool_error(server, mode):
    started = []

    @before_tool
    def slow(request):
        time.sleep(LIMIT * 2)
        return request

    agent = make(server, "native", tools=two_tools(lambda: started.append(1)), hooks=[slow])
    agent.max_execution_time = LIMIT
    server.mode = "tools"
    out, _ = run(agent, mode)
    assert isinstance(out, InterruptedError)
    assert started == []


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("route", TWO_ROUTES)
def test_cancel_starts_no_tool_and_no_retry(server, route, mode):
    token, started = Token(), []

    @before_tool
    def stop_first(request):
        token._event.set()
        return request

    agent = make(server, route, tools=two_tools(lambda: started.append(1)), hooks=[stop_first])
    server.mode = "tools"
    run(agent, mode, cancel_token=token)
    assert started == []

    token, runs = Token(), []

    def failing():
        runs.append(1)
        token._event.set()
        raise ConnectionError("connection reset")

    server.mode = "ok"
    agent = make(server, route, tools=two_tools(failing))
    agent.tool_retry_policy = agent._tool_retry_policy = RetryPolicy(
        max_attempts=4, initial_delay_ms=10, backoff_factor=1, jitter=False)
    server.mode = "tools"
    run(agent, mode, cancel_token=token)
    assert runs == [1]


def test_cut_litellm_stream_keeps_its_notice_apart(server):
    agent = make(server, "litellm")
    server.mode = "drip"
    out, _, _ = stream_until_cancelled(agent)
    assert out.startswith("w0 ")
    assert out.endswith("\n\nTask interrupted: user")
    assert agent.last_stop_reason == "cancelled"


# Requests under a limit reuse connections, clients and the SDK's quick retries.

def test_request_timeouts_fall_into_few_buckets():
    seen = {turn_limit.request_timeout(None, left / 10) for left in range(1, 6000)}
    assert seen == {1, 2, 5, 10, 20, 50, 100, 200, 500, 1000}
    assert all(turn_limit.request_timeout(None, left) >= left for left in (0.1, 1, 1.1, 10, 10.1, 599))
    assert turn_limit.request_timeout(45, 60) == 45
    assert turn_limit.request_timeout(600, 4.5) == 5


@pytest.mark.parametrize("mode", MODES)
def test_brief_server_errors_recover_fast_with_a_token(server, mode):
    agent = make(server, "litellm")
    answer_with(server, ["error", "error", "ok"])
    out, elapsed = run(agent, mode, cancel_token=Token())
    assert out == "late"
    assert elapsed < 5  # the general backoff alone waits 2 + 4 seconds
    assert server.requests == 3


def test_no_quick_retry_when_the_server_names_the_wait_or_forbids_it():
    import openai

    from praisonaiagents.llm.llm import _sdk_retry_delay

    def failed(status=503, **headers):
        error = openai.APIStatusError.__new__(openai.APIStatusError)  # no HTTP library's response type
        error.status_code = status
        error.response = SimpleNamespace(headers={k.replace("_", "-"): v for k, v in headers.items()})
        wrapped = RuntimeError("litellm")
        wrapped.__cause__ = error
        return wrapped

    assert [_sdk_retry_delay(failed(), n) for n in (0, 1)] == [0.5, 1.0]
    assert _sdk_retry_delay(failed(400), 0) is None
    assert _sdk_retry_delay(failed(retry_after="7"), 0) is None
    assert _sdk_retry_delay(failed(x_should_retry="false"), 0) is None
    assert _sdk_retry_delay(RuntimeError("no server answered"), 0) is None


@pytest.mark.parametrize("how", ["token", "limit"])
def test_native_stream_uses_the_agents_own_client(server, how):
    import openai

    class Gateway(openai.OpenAI):
        def __init__(self, tenant):
            super().__init__(api_key=tenant, base_url=server.url)

    agent = make(server, "native")
    agent._openai_client._sync_client = client = Gateway("acme")
    create, traced, options = client.chat.completions.create, [], []

    def traced_create(*args, **kwargs):
        traced.append(1)
        return create(*args, **kwargs)

    build = client._build_request

    def record(sent, **kwargs):
        options.append(sent.timeout)
        return build(sent, **kwargs)

    client.chat.completions.create = traced_create
    client._build_request = record
    if how == "limit":
        agent.max_execution_time = 300
    out, _ = run(agent, "stream", **({"cancel_token": Token()} if how == "token" else {}))
    assert (out, traced) == ("late", [1])
    if how == "limit":  # each phase keeps its own shorter time
        assert (options[0].connect, options[0].read) == (client.timeout.connect, 500)

    agent.max_execution_time = LIMIT  # the SDK's retries still end with the turn
    server.mode, server.requests = "error", 0
    out, _ = run(agent, "stream")
    assert isinstance(out, InterruptedError)
    time.sleep(1)
    assert server.requests <= 1


# One reader per stream, and none left behind.

def test_one_reader_per_stream_ends_with_it():
    before = set(turn_steps())
    readers = set()

    def chunks():
        for n in range(50):
            readers.add(threading.get_ident())
            yield n

    assert list(turn_limit.LimitedStream(lambda: None, chunks())) == list(range(50))
    assert len(readers) == 1
    paused = turn_limit.LimitedStream(lambda: None, chunks())
    assert next(paused) == 0
    del paused  # dropped without close()
    for _ in range(100):
        if set(turn_steps()) <= before:
            break
        time.sleep(0.02)
    assert set(turn_steps()) <= before


@pytest.mark.parametrize("route", TWO_ROUTES)
def test_cancelled_read_leaves_no_thread(server, route):
    handler, silence = server.http.RequestHandlerClass, threading.Event()

    def stall(self, mode, body):
        self.send(200, b"", "text/event-stream")
        self.wfile.write(b'data: {"id": "r", "created": 1, "model": "m", "object": "chat.completion.chunk", '
                         b'"choices": [{"index": 0, "delta": {"content": "a"}, "finish_reason": null}]}\n\n')
        self.wfile.flush()
        silence.wait(IGNORED)

    agent, before = make(server, route), set(turn_steps())
    handler.answer = stall
    run(agent, "stream", cancel_token=Token().later(TOOL_LIMIT))
    time.sleep(0.5)
    left = set(turn_steps()) - before
    silence.set()
    assert not left


@pytest.mark.parametrize("how", ["limit", "cancel"])
@pytest.mark.parametrize("mode", MODES)
def test_a_deferred_result_of_a_cut_turn_is_not_stored_without_its_call(server, mode, how):
    """The turn is cut in its second request; the background job of its first round ends later."""
    handle = f"cut-{mode}-{how}"
    agent = make(server, "native", tools=two_tools(lambda: DeferredToolResult(handle_id=handle, note="started")))
    sent = answer_with(server, ["tools", "silent"])
    agent.max_execution_time = TOOL_LIMIT if how == "limit" else None
    out, _ = run(agent, mode, **({"cancel_token": Token().later(TOOL_LIMIT)} if how == "cancel" else {}))
    assert isinstance(out, InterruptedError) and len(sent) == 2
    get_deferred_resolver().resolve(handle, "ready")
    assert agent.chat_history == []


@pytest.mark.parametrize("cut_in, kept", [("first", []), ("second", ["c0"]), ("request", ["c0", "c1"])])
@pytest.mark.parametrize("mode", MODES)
def test_a_cut_litellm_turn_keeps_only_the_tool_calls_that_ended(server, tmp_path, mode, cut_in, kept):
    from praisonaiagents.config import MemoryConfig
    from praisonaiagents.session.store import DefaultSessionStore
    release = threading.Event()

    def tool(name):
        def body():
            if name == cut_in:
                release.wait(IGNORED)
            return name
        return body

    agent = make(server, "litellm", tools=two_tools(tool("first"), tool("second")),
                 memory=MemoryConfig(session_id=f"{mode}-{cut_in}", history=True))
    agent._session_store, agent._session_store_initialized = DefaultSessionStore(str(tmp_path / "s")), True
    sent = answer_with(server, ["tools", "silent" if cut_in == "request" else "ok", "ok"])
    agent.max_execution_time = TOOL_LIMIT
    out, _ = run(agent, mode)
    release.set()
    server.release.set()
    assert out == "Task interrupted: timeout"
    agent.max_execution_time = None
    stored = agent._session_store.get_chat_history(f"{mode}-{cut_in}")
    assert agent.chat("again") == "late"
    for messages in (agent.chat_history, stored, sent[-1]["messages"]):
        assert [c["id"] for m in messages for c in m.get("tool_calls") or ()] == kept
        assert [m["tool_call_id"] for m in messages if m["role"] == "tool"] == kept


@pytest.mark.parametrize("parallel", [False, True], ids=["one-by-one", "parallel"])
@pytest.mark.parametrize("mode", MODES)
def test_an_error_a_tool_returned_before_the_cut_is_kept(server, mode, parallel):
    release = threading.Event()
    agent = make(server, "litellm", tools=two_tools(lambda: {"error": "not found"}, lambda: release.wait(IGNORED)),
                 execution=ExecutionConfig(parallel_tool_calls=parallel))
    answer_with(server, ["tools", "ok"])
    agent.max_execution_time = TOOL_LIMIT
    out, _ = run(agent, mode)
    release.set()
    assert out == "Task interrupted: timeout"
    assert [c["id"] for m in agent.chat_history for c in m.get("tool_calls") or ()] == ["c0"]
    assert [m["tool_call_id"] for m in agent.chat_history if m["role"] == "tool"] == ["c0"]


@pytest.mark.parametrize("how", ["limit", "cancel"])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("route", TWO_ROUTES)
def test_the_closing_request_at_the_step_limit_ends_with_the_turn(server, route, mode, how):
    # Native chat() and achat() spend their last step on it, the others send one more request.
    steps = 2 if route == "native" and mode != "stream" else 1
    agent = make(server, route, tools=two_tools(lambda: "ok"), execution=ExecutionConfig(max_steps=steps))
    sent = answer_with(server, ["tools", "silent"])
    agent.max_execution_time = TOOL_LIMIT if how == "limit" else None
    out, elapsed = run(agent, mode, **({"cancel_token": Token().later(TOOL_LIMIT)} if how == "cancel" else {}))
    assert elapsed < IGNORED / 2 and len(sent) == 2
    assert isinstance(out, InterruptedError) if route == "native" else out.startswith("Task interrupted: ")
    assert agent.last_stop_reason == ("timeout" if how == "limit" else "cancelled")


@pytest.mark.parametrize("how", ["limit", "cancel"])
@pytest.mark.parametrize("last", ["silent", "tools"])
def test_a_cut_fallback_stores_its_prompt_and_steering_once(server, last, how):
    """The server refuses the stream; the chat() that replaces it is cut in its request or its tool."""
    started, stored, token = [], [], Token()

    def first():
        started.append("first")
        token._event.set() if how == "cancel" else time.sleep(TOOL_LIMIT * 2)

    agent = make(server, "native", tools=two_tools(first, lambda: started.append("second")), message_steering=True)
    agent._persist_message = lambda role, content, *a, **k: role != "user" or not stored.append(content)
    handler = server.http.RequestHandlerClass
    answer, streamed = handler.answer, []

    def refuse_streams(self, mode, body):
        streamed.append(bool(body.get("stream")))
        if streamed[-1]:
            return self.send(400, b'{"error": {"message": "Streaming unsupported"}}')
        answer(self, last, body)

    handler.answer = refuse_streams
    agent.steer("focus on cost")
    agent.max_execution_time = TOOL_LIMIT if how == "limit" else None
    out, _ = run(agent, "stream", **({"cancel_token": token if last == "tools" else token.later()}
                                     if how == "cancel" else {}))
    assert isinstance(out, InterruptedError) and streamed == [True, False]
    assert agent.last_stop_reason == ("timeout" if how == "limit" else "cancelled")
    assert started == (["first"] if last == "tools" else [])
    assert len(stored) == 2 and stored[0] == "go" and "focus on cost" in stored[1]
    assert agent.chat_history == []


@pytest.mark.parametrize("reply,checked", [
    ("Task interrupted: user", False),
    ("Task interrupted: s3cret", True),
    ("Task interrupted: user, and here is more", True),
])
def test_the_guardrail_skips_only_the_notice_of_the_stopped_turn(reply, checked):
    """A model can write a reply that starts like the notice."""
    from praisonaiagents.agent.chat_mixin import _TurnCancelToken
    from praisonaiagents.agent.tool_execution import _active_turn_cancel

    agent = Agent(name="a", instructions="x", guardrails=lambda output: (True, "checked"), output="silent")
    stop = Token()
    stop._event.set()
    turn = _TurnCancelToken(stop)
    assert turn.is_set()
    bound = _active_turn_cancel.set((agent, turn, {"emptied": False}))
    try:
        assert agent._validate_with_guardrail(reply) == (True, "checked" if checked else reply, None)
    finally:
        _active_turn_cancel.reset(bound)


def test_a_cancel_stays_a_cancel_when_the_time_runs_out_before_validation():
    """The notice names the cancel: the guardrail must know it, and the turn did not time out."""
    from praisonaiagents.agent.chat_mixin import _TurnCancelToken
    from praisonaiagents.agent.tool_execution import _active_turn_cancel

    agent = Agent(name="a", instructions="x", guardrails=lambda output: (True, "checked"), output="silent")
    stop = Token()
    stop._event.set()
    turn = _TurnCancelToken(stop, deadline=time.monotonic() + 60)
    assert turn.is_set()
    turn.deadline = time.monotonic() - 1
    assert turn.is_set()
    assert (turn.reason, turn.timed_out) == ("user", False)
    bound = _active_turn_cancel.set((agent, turn))
    try:
        assert agent._validate_with_guardrail("Task interrupted: user") == (True, "Task interrupted: user", None)
    finally:
        _active_turn_cancel.reset(bound)


@pytest.mark.parametrize("ended_by", ["cancel", "limit"])
@pytest.mark.parametrize("mode", ["chat", "achat"])
@pytest.mark.parametrize("route", ROUTES)
def test_an_answer_that_begins_like_the_notice_is_kept(server, route, mode, ended_by):
    """The turn is stopped just after the model answered."""
    from praisonaiagents.agent.chat_mixin import _achat_or_raise_if_cut, _chat_or_raise_if_cut

    answer, token = "Task interrupted: timeout is what the log says.", Token()
    agent = make(server, route)

    def stop_now(output):
        turn = agent._turn_token()
        if ended_by == "cancel":
            token._event.set()
        else:
            turn.deadline = time.monotonic() - 1
        assert turn.is_set()
        return True, answer

    agent._guardrail_fn = stop_now
    if mode == "chat":
        assert _chat_or_raise_if_cut(agent, "go", cancel_token=token) == answer
    else:
        assert asyncio.run(_achat_or_raise_if_cut(agent, "go", cancel_token=token)) == answer


@pytest.mark.parametrize("route", ROUTES)
def test_a_hook_that_rewrites_the_notice_does_not_make_it_an_answer(server, route):
    from praisonaiagents.agent.chat_mixin import _chat_or_raise_if_cut
    from praisonaiagents.hooks import HookEvent, HookRegistry

    hooks = HookRegistry()

    @hooks.on(HookEvent.AFTER_AGENT)
    def sign(data):
        data.response = f"Reply: {data.response}"

    agent = make(server, route, hooks=hooks)
    server.mode = "silent"
    with pytest.raises(InterruptedError, match="user"):
        _chat_or_raise_if_cut(agent, "go", cancel_token=Token().later())
