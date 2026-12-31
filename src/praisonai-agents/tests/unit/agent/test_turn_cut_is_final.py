"""A turn cut by its time limit is over: nothing runs it again or keeps a request open."""
import asyncio
import json
import threading
import time
from types import SimpleNamespace

import pytest

pytest.importorskip("litellm")

from praisonaiagents import Agent  # noqa: E402
from praisonaiagents.guardrails import GuardrailChain  # noqa: E402
from praisonaiagents.utils import turn_limit  # noqa: E402
from tests.unit.agent.test_turn_time_limit import IGNORED, LIMIT, MODES, ROUTES, TOOL_LIMIT, Token, _own_home, make, run, server  # noqa: E402,F401  (fixtures)

routes = pytest.mark.parametrize("route", ["native", "litellm"])
CHARGE_LIMIT = 2.0  # the turn must reach the tool before its time is up, on a slow machine too


@pytest.fixture
def script(server, monkeypatch):
    """Answer each request with ``script(names, tool_results)``: a text, or a tool to call."""
    def use(decide):
        def answer(self, mode, body):
            results = [m["content"] for m in body["messages"] if m["role"] == "tool"]
            text, call = decide([t["function"]["name"] for t in body.get("tools") or ()], results)
            message = {"role": "assistant", "content": text}
            if call:
                message["tool_calls"] = [{"id": "c0", "type": "function",
                                          "function": {"name": call, "arguments": "{}"}}]
            self.send(200, json.dumps({
                "id": "r", "created": 1, "object": "chat.completion", "model": body["model"],
                "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if call else "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}).encode())
        monkeypatch.setattr(server.http.RequestHandlerClass, "answer", answer)
    return use


def _charging_agent(server, route):
    """An agent that charges once and is then out of time, waiting for the model."""
    charged = []

    def charge():
        """Charge the card."""
        charged.append(1)
        return "charged"

    agent = make(server, route, tools=[charge])
    agent.max_execution_time = CHARGE_LIMIT
    return agent, charged, charge


def _slow_after_charge(server, tools, results):
    if not results:
        return None, "charge"
    server.release.wait(CHARGE_LIMIT * 3)
    return "late", None


@pytest.mark.parametrize("mode", ["chat", "achat"])
@pytest.mark.parametrize("kind", ["handoff", "function"])
@routes
def test_a_tool_whose_agent_ran_out_of_time_is_not_run_again(server, script, route, kind, mode):
    target, charged, charge = _charging_agent(server, route)
    target.name = "target"

    def ask():
        """Ask the other agent."""
        return target.chat("go", stream=False)

    # A target runs only the tools that its source has too.
    options = {"tools": [charge], "handoffs": [target]} if kind == "handoff" else {"tools": [ask]}
    source = make(server, route, **options)
    seen = []

    def decide(tools, results):
        call = next((n for n in tools if n != "charge"), None)
        if call is None:
            return _slow_after_charge(server, tools, results)
        seen.extend(results)
        return ("done", None) if results else (None, call)

    script(decide)
    answer = source.chat("go", stream=False) if mode == "chat" else asyncio.run(source.achat("go"))
    assert answer == "done"
    assert len(charged) == 1
    assert "timeout" in seen[0]
    assert (source.last_stop_reason, target.last_stop_reason) == ("completed", "timeout")


@routes
def test_a_workflow_step_out_of_time_fails_once(server, script, route):
    from praisonaiagents.workflows import Workflow, WorkflowHooksConfig
    agent, charged, _ = _charging_agent(server, route)
    errors = []
    script(lambda tools, results: _slow_after_charge(server, tools, results))
    flow = Workflow(steps=[agent], hooks=WorkflowHooksConfig(on_step_error=lambda name, e: errors.append(str(e))))
    result = flow.run("go")
    assert result["status"] == "failed"
    assert len(charged) == len(errors) == 1
    assert "timeout" in errors[0]


@routes
def test_a_step_inside_a_pattern_out_of_time_fails_once(server, script, route):
    from praisonaiagents.workflows import Workflow, parallel
    agent, charged, _ = _charging_agent(server, route)
    script(lambda tools, results: _slow_after_charge(server, tools, results))
    result = Workflow(steps=[parallel([agent])]).run("go")
    assert (result["status"], len(charged)) == ("failed", 1)


class _Stream:
    """An async provider stream that sends one chunk and then stays silent or fails."""

    def __init__(self, error=None):
        self.error, self.sent, self.closed = error, False, 0

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self.sent:
            self.sent = True
            return "chunk"
        if self.error:
            raise self.error
        await asyncio.sleep(30)

    async def close(self):
        await asyncio.sleep(0)
        self.closed += 1


@pytest.mark.parametrize("end", ["limit", "error", "task cancelled"])
def test_an_async_stream_that_stops_early_is_closed(end):
    async def main():
        source = _Stream(ValueError("broken") if end == "error" else None)
        limit = time.monotonic() + (LIMIT if end == "limit" else 30)

        def check():
            if time.monotonic() > limit:
                raise InterruptedError("timeout")

        stream = turn_limit.LimitedStream(check, source)
        assert await stream.__anext__() == "chunk"
        read = asyncio.ensure_future(stream.__anext__())
        if end == "task cancelled":
            await asyncio.sleep(LIMIT / 2)
            read.cancel()
        expected = {"limit": InterruptedError, "error": ValueError, "task cancelled": asyncio.CancelledError}[end]
        with pytest.raises(expected):
            await read
        assert source.closed == 1
        with pytest.raises(StopAsyncIteration):
            await stream.__anext__()

    asyncio.run(main())


def test_an_abandoned_worker_sends_nothing_after_the_turn_returned():
    """The turn's token no longer says "cancelled" by then, but it was seen to be."""
    from praisonaiagents.agent import chat_mixin

    class Client:
        timeout = 5

        def _prepare_options(self, options):
            return "sent"

    client, token = Client(), Token()
    token._observed = True
    chat_mixin._obey_turn(client)
    bound = chat_mixin._sending_for.set(token)
    try:
        with pytest.raises(InterruptedError):
            client._prepare_options(None)
    finally:
        chat_mixin._sending_for.reset(bound)


def test_a_native_request_has_a_timeout_even_if_the_sdk_hook_is_gone():
    """``_prepare_options`` is private to the SDK; the time limit must not depend on it."""
    from praisonaiagents.agent import chat_mixin
    token, sent = Token(), []
    token.deadline = time.monotonic() + LIMIT
    client = type("Client", (), {"timeout": 600})()

    def create(**params):
        sent.append(params)
        time.sleep(LIMIT * 5)

    token.is_set = lambda: time.monotonic() >= token.deadline
    started = time.monotonic()
    with pytest.raises(InterruptedError):
        chat_mixin._send_natively(client, create, token, {"model": "m"})
    assert time.monotonic() - started < LIMIT * 5
    assert sent == [{"model": "m", "timeout": 1}]


def test_the_fast_client_starts_no_attempt_after_the_turn(server, monkeypatch):
    """With PRAISONAI_NATIVE=1 a stream goes through an SDK client inside the fast one."""
    monkeypatch.setenv("PRAISONAI_NATIVE", "1")
    agent = make(server, "native")
    assert type(agent._openai_client.sync_client).__name__ == "FastOpenAIClient"
    agent.max_execution_time = LIMIT
    server.mode = "error"
    with pytest.raises(InterruptedError):
        "".join(agent.iter_stream("go"))
    time.sleep(1)  # the SDK retries after about half a second
    assert server.requests <= 1


def test_background_work_does_not_inherit_the_limit(server):
    from praisonaiagents.background import BackgroundRunner

    async def main():
        bound = turn_limit.run_deadline.set(time.monotonic())
        try:
            async def left():
                return turn_limit.time_left()
            task = await BackgroundRunner().submit(left)
            await task._future
            return task.result
        finally:
            turn_limit.run_deadline.reset(bound)

    assert asyncio.run(main()) is None

    # Nor the cancel token: a job may use its agent's tools after that turn ended.
    from praisonaiagents.agent import chat_mixin

    def ping():
        """Ping."""
        return "pong"

    async def job():
        token = Token()
        token._event.set()
        turn = chat_mixin._enter_turn(agent, token)
        try:
            task = await BackgroundRunner().submit(lambda: agent.execute_tool("ping", {}))
            await task._future
            return task.result
        finally:
            chat_mixin._exit_turn(agent, turn)

    agent = make(server, "native", tools=[ping])
    assert asyncio.run(job()) == "pong"


def test_background_work_goes_on_after_the_team_that_submitted_it_returned(server):
    """``astart()`` and parallel steps set their stop when they return, finished or not."""
    from praisonaiagents.agent import chat_mixin
    from praisonaiagents.background import BackgroundRunner
    agent = make(server, "native")

    async def main():
        with chat_mixin._stop_scope():
            task = await BackgroundRunner().submit_agent(agent, "a long job")
            await asyncio.sleep(0)
        await task._future
        return task

    task = asyncio.run(main())
    assert (task.error, task.result) == (None, "late")


def test_the_turn_of_a_background_job_is_not_its_submitters(server):
    """A team reads its member's last turn; a job of that member is not the member's answer."""
    from praisonaiagents.agent import chat_mixin
    from praisonaiagents.background import BackgroundRunner
    agent = make(server, "native")

    async def main():
        with chat_mixin._record_turns() as turns:
            turn = chat_mixin._enter_turn(agent, None)
            try:
                task = await BackgroundRunner().submit_agent(agent, "a job")
                await task._future
            finally:
                chat_mixin._exit_turn(agent, turn)
        return task.result, len(turns)

    assert asyncio.run(main()) == ("late", 1)


class _Guard:
    """Decides on every answer with ``check`` and keeps what it was asked about."""
    def __init__(self, check):
        self.check, self.seen = check, []

    def validate_output(self, content, **kwargs):
        self.seen.append(content)
        return self.check(content)


@pytest.mark.parametrize("entry", ["start", "astart"])
@pytest.mark.parametrize("check", [lambda text: (True, "[redacted]"), lambda text: (True, ""),
                                   lambda text: (False, "no")], ids=["rewrites", "empties", "rejects"])
@routes
def test_a_guardrail_does_not_turn_a_cut_turn_into_an_answer(server, route, check, entry):
    from praisonaiagents import AgentTeam, Task
    guard = _Guard(check)
    member, last = make(server, route), make(server, route)
    member._guardrail_fn = GuardrailChain([guard])
    member.max_execution_time = LIMIT
    first = Task(name="a", description="go", agent=member, on_error="continue")
    second = Task(name="b", description="next", agent=last)
    server.mode = "silent"
    execute = last.chat, last.achat

    def answers(*args, **kwargs):
        server.mode = "ok"
        return execute[0](*args, **kwargs)

    async def aanswers(*args, **kwargs):
        server.mode = "ok"
        return await execute[1](*args, **kwargs)

    last.chat, last.achat = answers, aanswers
    team = AgentTeam(agents=[member, last], tasks=[first, second], output="silent")
    asyncio.run(team.astart()) if entry == "astart" else team.start()
    assert (first.status, first.result, second.status) == ("failed", None, "completed")
    assert guard.seen == []


AMPLE = 50  # a limit that no request reaches: the test ends the time itself


def _end_time(agent):
    """Let the limit of the turn that ``agent`` runs, and of its caller, pass now."""
    turn = token = agent._turn_token()
    while token is not None:
        if getattr(token, "deadline", None) is not None:
            token.deadline = time.monotonic() - 1
        token = vars(token).get("_source")
    assert turn.is_set() and turn.reason == "timeout"


@pytest.mark.parametrize("rewrite", ["[redacted]", ""])
@pytest.mark.parametrize("entry", ["start", "astart"])
@routes
def test_an_answer_rewritten_as_the_time_ends_still_counts(server, route, entry, rewrite):
    from praisonaiagents import AgentTeam, Task

    def check(text):
        _end_time(member)
        return True, rewrite

    member = make(server, route)
    member._guardrail_fn = GuardrailChain([_Guard(check)])
    member.max_execution_time = AMPLE
    task = Task(name="a", description="go", agent=member)
    team = AgentTeam(agents=[member], tasks=[task], output="silent")
    asyncio.run(team.astart()) if entry == "astart" else team.start()
    assert task.status == "completed"
    assert task.result.raw == member.chat_history[-1]["content"] == rewrite


@pytest.mark.parametrize("rewrite", ["[redacted]", ""])
@routes
def test_start_timeout_keeps_an_answer_rewritten_as_the_time_ends(server, route, rewrite):
    def check(text):
        _end_time(agent)
        return True, rewrite

    agent = make(server, route, autonomy={"mode": "caller"})
    agent._guardrail_fn = GuardrailChain([_Guard(check)])
    result = agent.start("go", timeout=AMPLE)
    assert (result.success, result.completion_reason, result.output) == (True, "caller_mode", rewrite)


@pytest.mark.parametrize("ending,stored", [
    ("rewritten", ("completed", "succeeded")), ("emptied", ("completed", "succeeded")),
    ("rejected", ("cancelled", "cancelled")), ("cut", ("cancelled", "cancelled"))])
@pytest.mark.parametrize("ended_by", ["limit", "cancel"])
@pytest.mark.parametrize("mode", ["chat", "achat"])
@routes
def test_the_stored_run_says_whether_the_stopped_turn_answered(server, route, mode, ended_by, ending, stored, tmp_path):
    from praisonaiagents import ExecutionConfig
    from praisonaiagents.runtime import RunJournal

    token, ends = Token(), []

    def check(text):
        _end_time(agent) if ended_by == "limit" else token._event.set()
        return ending != "rejected", "[redacted]" if ending == "rewritten" else ""

    path = str(tmp_path / "journal.db")
    agent = make(server, route, execution=ExecutionConfig(durable=True, journal_path=path))
    agent._db = SimpleNamespace(on_run_start=lambda **kw: None, on_run_end=lambda **kw: ends.append(kw["status"]))
    agent._guardrail_fn = GuardrailChain([_Guard(check)])
    agent.max_execution_time = AMPLE
    if ending == "cut":
        server.mode = "silent"
        if ended_by == "limit":
            agent.max_execution_time = LIMIT
        else:
            token.later()
    run(agent, mode, cancel_token=token)
    journal = RunJournal(path)
    assert (*ends, journal.run_meta(agent.last_durable_run_id).status) == stored
    journal.close()


@routes
def test_start_timeout_keeps_an_answer_that_begins_like_the_notice(server, route):
    answer = "Task interrupted: timeout is what the log says."

    def check(text):
        _end_time(agent)
        return True, answer

    agent = make(server, route, autonomy={"mode": "caller"})
    agent._guardrail_fn = GuardrailChain([_Guard(check)])
    result = agent.start("go", timeout=AMPLE)
    assert (result.success, result.output) == (True, answer)


@routes
def test_start_timeout_is_not_hidden_by_a_guardrail_that_empties(server, route):
    agent = make(server, route, autonomy={"mode": "caller"})
    agent._guardrail_fn = GuardrailChain([_Guard(lambda text: (True, ""))])
    server.mode = "silent"
    result = agent.start("go", timeout=LIMIT)
    assert (result.success, result.completion_reason) == (False, "timeout")


@routes
def test_a_member_out_of_time_after_its_background_job_ended_fails_only_its_task(server, script, route):
    from praisonaiagents import AgentTeam, Task
    from praisonaiagents.background import BackgroundRunner
    helper, jobs = make(server, route), []

    async def delegate():
        """Hand a job to the background and see it end."""
        task = await BackgroundRunner().submit_agent(helper, "a job")
        await task._future
        jobs.append(task.result)
        return "started"

    member, last = make(server, route, tools=[delegate]), make(server, route)
    member.max_execution_time = TOOL_LIMIT * 2

    def decide(tools, results):
        if results:
            server.release.wait(TOOL_LIMIT * 4)
        return ("done", None) if results or "delegate" not in tools else (None, "delegate")

    script(decide)
    first = Task(name="a", description="go", agent=member, on_error="continue")
    second = Task(name="b", description="next", agent=last)
    asyncio.run(AgentTeam(agents=[member, last], tasks=[first, second], output="silent").astart())
    assert jobs == ["done"]
    assert (first.status, second.status) == ("failed", "completed")


@pytest.mark.parametrize("steering", [None, "be brief"])
def test_start_in_a_terminal_runs_a_cut_turn_once(server, monkeypatch, steering):
    """The animated status line once took a failed turn for a failed steering check."""
    import sys
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True, raising=False)
    agent = make(server, "native")
    agent.verbose, agent.max_execution_time, server.mode = True, LIMIT, "silent"
    chat, prompts = agent.chat, []
    agent._check_steering_messages = lambda: steering
    agent.chat = lambda prompt, **kw: (prompts.append(prompt), chat(prompt, **kw))[1]
    with pytest.raises(InterruptedError):
        agent.start("go", output="verbose")
    assert prompts == ["go" if steering is None else "go\n\nbe brief"]


@pytest.mark.parametrize("wait", ["followup", "recovery"])
def test_a_limit_reached_while_achat_waits_is_named(server, wait):
    """Bots and the gateway read the reason from the error."""
    from praisonaiagents.agent import chat_mixin
    from praisonaiagents.agent.retry_utils import RetryBackoffConfig
    agent = make(server, "native")
    agent._retry_config = RetryBackoffConfig(max_retries=2, base_delay=30, max_delay=30, recovery_cycles=1)
    token, error = chat_mixin._TurnCancelToken(None, deadline=time.monotonic() + LIMIT), ConnectionError("down")
    state = {"answer_streamed": False, "tool_runs": agent._turn_tool_count(), "recovery_cycle": 0}
    agent._followup_delay = agent._recovery_delay = lambda *a: 30
    agent._is_transient_transport_error = lambda e: True

    async def never():
        raise AssertionError("asked again")

    waiting = (agent._wait_for_followup(error, 0, token) if wait == "followup" else
               agent._abounded_transient_recovery(error, state, retry_call=never, fallback_index=0, cancel_token=token))
    with pytest.raises(InterruptedError, match="timeout$"):
        asyncio.run(waiting)


def test_a_spawned_team_member_does_not_inherit_the_limit(server):
    from praisonaiagents import AgentTeam, Task
    agent, seen = make(server, "native"), []

    async def astart(task):
        seen.append(turn_limit.time_left())

    agent.astart = astart
    team = AgentTeam(agents=[agent], tasks=[Task(description="go", agent=agent)], output="silent")

    async def main():
        bound = turn_limit.run_deadline.set(time.monotonic())
        try:
            await team.aspawn_sub_agent(agent, "go")
            await asyncio.gather(*team._bg_spawn_tasks)
        finally:
            turn_limit.run_deadline.reset(bound)

    asyncio.run(main())
    assert seen == [None]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("route", ROUTES)
def test_a_turn_cancelled_before_it_starts_says_so(server, route, mode):
    agent, token = make(server, route), Token()
    token._event.set()
    out, _ = run(agent, mode, cancel_token=token)
    assert isinstance(out, InterruptedError)
    assert (agent.last_stop_reason, server.requests) == ("cancelled", 0)


# Other callers of an agent that ran out of time.

@pytest.mark.parametrize("pick", ["factory", "resolver"])
@routes
def test_a_subagent_out_of_time_fails_once(server, script, route, pick):
    from praisonaiagents.tools.subagent_tool import create_subagent_tool
    target, charged, _ = _charging_agent(server, route)
    options = {"agent_factory": lambda **_: target} if pick == "factory" else {"agent_resolver": lambda name: target}
    spawn = create_subagent_tool(**options)["function"]
    source = make(server, route, tools=[spawn])
    seen = []

    def decide(tools, results):
        if "spawn_subagent" not in tools:
            return _slow_after_charge(server, tools, results)
        seen.extend(results)
        return ("done", None) if results else (None, "spawn_subagent")

    script(decide)
    outcome = source._execute_tool_with_circuit_breaker("spawn_subagent", {"task": "go", "agent_name": "t"})
    assert (outcome["success"], len(charged)) == (False, 1)
    assert "timeout" in outcome["error"]


@pytest.mark.parametrize("run", ["execute", "aexecute"])
@routes
def test_a_managed_workflow_step_out_of_time_fails_once(server, script, tmp_path, route, run):
    from praisonaiagents.workflows import Task, Workflow, WorkflowManager
    agent, charged, _ = _charging_agent(server, route)
    script(lambda tools, results: _slow_after_charge(server, tools, results))
    manager = WorkflowManager(workspace_path=str(tmp_path))
    manager._workflows["w"], manager._loaded = Workflow(name="w", steps=[Task(name="s", action="go")]), True
    result = getattr(manager, run)("w", default_agent=agent)
    result = asyncio.run(result) if run == "aexecute" else result
    assert (result["success"], len(charged)) == (False, 1)
    assert "timeout" in str(result)


def test_a_handoff_answer_counts_even_if_the_caller_wakes_late(server, monkeypatch):
    """Dropping it would report a timeout, which is retried although the target has done its work."""
    from praisonaiagents.agent.handoff import Handoff, HandoffConfig
    target, source = make(server, "native"), make(server, "native")
    join = threading.Thread.join

    def late(self, timeout=None):
        join(self, 30 if self.name.startswith("handoff-") else timeout)
        if self.name.startswith("handoff-"):
            time.sleep(1)

    monkeypatch.setattr(threading.Thread, "join", late)
    handoff = Handoff(target, config=HandoffConfig(timeout_seconds=1))
    target.chat = lambda *args, **kwargs: "answer"
    result = handoff.execute_programmatic(source, "go")
    assert (result.success, result.response) == (True, "answer")

    def fail(*args, **kwargs):
        raise ValueError("its own error")

    target.chat = fail
    result = handoff.execute_programmatic(source, "go")
    assert (result.success, result.error) == (False, "its own error")

    def stop(*args, **kwargs):
        raise InterruptedError("its own limit")

    target.chat = stop  # its tools may have run: not a timeout, which is tried again
    try:
        error = handoff.execute_programmatic(source, "go").error
    except InterruptedError as raised:
        error = str(raised)
    assert error == "its own limit"


# Nothing stays open or running after a stop.

def test_a_litellm_async_stream_is_really_closed(server):
    import litellm

    async def main():
        cut = []

        def check():
            if cut:
                raise InterruptedError("timeout")

        source = await litellm.acompletion(
            model="openai/local-model", messages=[{"role": "user", "content": "x"}], stream=True,
            api_base=server.url, api_key="sk-test")
        connection = source.completion_stream.response
        stream = turn_limit.LimitedStream(check, source)
        await stream.__anext__()
        assert not connection.is_closed
        cut.append(1)
        with pytest.raises(InterruptedError):
            await stream.__anext__()
        assert connection.is_closed

    server.mode = "drip"
    asyncio.run(main())


@pytest.mark.parametrize("how", ["ignores the cancel", "finishes as the task is cancelled"])
def test_a_stream_opened_as_the_turn_stops_is_closed(how):
    async def main():
        source, opened = _Stream(), asyncio.Event()

        async def create():
            try:
                await opened.wait()
            except asyncio.CancelledError:
                pass
            return source

        def check():
            if stop:
                raise InterruptedError("timeout")

        stop = []
        request = asyncio.ensure_future(turn_limit.acall(check, create()))
        await asyncio.sleep(0.01)
        if how == "ignores the cancel":
            stop.append(1)
        else:
            opened.set()
            await asyncio.sleep(0)
            request.cancel()
        with pytest.raises((InterruptedError, asyncio.CancelledError)):
            await request
        assert source.closed == 1

    asyncio.run(main())


def test_a_sync_stream_whose_turn_ends_between_two_reads_is_closed():
    closed, over = [], []

    class Stream(list):
        def close(self):
            closed.append(1)

    def check():
        if over:
            raise InterruptedError("out of time")

    stream = turn_limit.LimitedStream(check, Stream("ab"))
    assert next(stream) == "a"
    over.append(1)
    with pytest.raises(InterruptedError):
        next(stream)
    assert closed == [1]


def test_a_sync_stream_that_fails_is_closed():
    closed = []

    class Broken:
        def __iter__(self):
            return self

        def __next__(self):
            raise ValueError("broken")

        def close(self):
            closed.append(1)

    stream = turn_limit.LimitedStream(lambda: None, Broken())
    with pytest.raises(ValueError):
        next(stream)
    assert closed == [1]
    assert list(stream) == []


class _Late:
    """A stream whose first chunk, and a request whose answer, come just after the limit."""

    def __init__(self, error=None):
        self.closed, self.over, self.error = [], False, error

    def check(self):
        if self.over:
            raise InterruptedError("out of time")

    def __iter__(self):
        return self

    def __next__(self):
        time.sleep(0.01)  # well inside one poll
        self.over = True
        if self.error:
            raise self.error
        return "late"

    def request(self):
        next(self)
        return self

    async def arequest(self):
        return self.request()

    def close(self):
        self.closed.append(1)


@pytest.mark.parametrize("error", [None, ValueError("late error")])
@pytest.mark.parametrize("how", ["call", "acall", "stream"])
def test_an_answer_that_comes_after_the_limit_does_not_count(how, error):
    late = _Late(error)
    with pytest.raises(InterruptedError):
        if how == "call":
            turn_limit.call(late.check, late.request)
        elif how == "acall":
            asyncio.run(turn_limit.acall(late.check, late.arequest()))
        else:
            next(turn_limit.LimitedStream(late.check, late))
    assert late.closed or error


def test_a_stopped_retry_wait_leaves_no_thread():
    from praisonaiagents.llm.llm import LLM, _AgentRequestCancelled, _bind_agent_request_limiter
    llm, before, sent = LLM(model="openai/local-model"), set(threading.enumerate()), []
    llm._unreachable_retry_delay = lambda error, state: state.setdefault("n", 1) and 30

    def provider(**params):
        sent.append(1)
        raise ConnectionError("refused")

    with _bind_agent_request_limiter(llm, None, Token().later()), pytest.raises(_AgentRequestCancelled):
        llm._call_with_retry(provider, messages=[])
    assert sent == [1]
    time.sleep(0.1)  # the thread that sent the request ends by itself
    assert not [t for t in set(threading.enumerate()) - before if t.name == "turn-step"]


# Limits at the edges.

@pytest.mark.parametrize("route", ["native", "litellm"])
@pytest.mark.parametrize("limit", [float("inf"), 1e12])
def test_a_limit_beyond_any_wait_is_no_limit(server, route, limit):
    def ping():
        """Ping."""
        return "pong"

    agent = make(server, route, tools=[ping])
    agent.max_execution_time = limit
    assert agent.execute_tool("ping", {}) == "pong"
    assert agent.chat("go") == "late"
    bound = turn_limit.run_deadline.set(time.monotonic() + limit)
    try:
        assert agent.execute_tool("ping", {}) == "pong"
    finally:
        turn_limit.run_deadline.reset(bound)


def test_a_tool_that_queued_gets_only_the_time_that_is_left(server):
    """Waiting for a free worker used to restart the turn's limit."""
    from praisonaiagents.agent import tool_execution
    release, busy = threading.Event(), tool_execution._TOOL_POOL_MAX_WORKERS

    def hang():
        """Hang."""
        release.wait(30)

    agent = make(server, "native", tools=[hang])
    queue_done = threading.Event()
    for _ in range(busy):
        agent._submit_to_tool_pool(queue_done.wait, 30)
    threading.Timer(1.8, queue_done.set).start()
    bound = turn_limit.run_deadline.set(time.monotonic() + 2)
    started = time.monotonic()
    try:
        result = agent.execute_tool("hang", {})
        elapsed = time.monotonic() - started
    finally:
        turn_limit.run_deadline.reset(bound)
        release.set()
    assert "timed out" in result["error"]
    assert elapsed < 3  # 3.8 if the limit starts again


def test_start_in_a_terminal_keeps_the_limit_of_the_turn_it_runs_in(server, monkeypatch):
    """The terminal display runs the chat on a thread of its own."""
    import io
    import sys
    from praisonaiagents.agent.tool_execution import _active_turn_cancel
    seen, helper, token = [], make(server, "native"), Token()

    class Terminal(io.StringIO):
        def isatty(self):
            return True

    monkeypatch.setattr(helper, "chat", lambda *a, **k: seen.append(
        (threading.current_thread(), turn_limit.run_deadline.get(), _active_turn_cancel.get())) or "ok")
    monkeypatch.setattr(sys, "stdout", Terminal())
    deadline, turn = time.monotonic() + 60, (helper, token)
    bound, active = turn_limit.run_deadline.set(deadline), _active_turn_cancel.set(turn)
    try:
        helper.start("go", stream=False, output="verbose")
    finally:
        _active_turn_cancel.reset(active)
        turn_limit.run_deadline.reset(bound)
    [(thread, *limits)] = seen
    assert thread is not threading.main_thread()
    assert limits == [deadline, turn]


@pytest.mark.parametrize("run", ["start_for_each", "astart_for_each"])
@routes
def test_a_batch_item_out_of_time_is_a_failed_item(server, script, route, run):
    """The team itself returns normally when a task fails."""
    from praisonaiagents import AgentTeam, Task
    agent, charged, _ = _charging_agent(server, route)
    script(lambda tools, results: _slow_after_charge(server, tools, results))
    team = AgentTeam(agents=[agent], tasks=[Task(description="go {{n}}", agent=agent)])

    def batch(**options):
        result = getattr(team, run)([{"n": 1}], **options)
        return asyncio.run(result) if run == "astart_for_each" else result

    result = batch()
    assert (result["failed"], len(charged)) == (1, 1)
    assert "timeout" in result["items"][0]["error"]
    with pytest.raises(InterruptedError):
        batch(on_error="fail_fast")


@pytest.mark.parametrize("run", ["start_for_each", "astart_for_each"])
def test_a_batch_reports_the_error_of_the_task_that_stopped_the_team(run):
    from praisonaiagents import AgentTeam, Task

    def fail(message):
        def handler(context):
            raise ValueError(message)
        return handler

    team = AgentTeam(agents=[], output="silent", tasks=[
        Task(name="optional", description="d", handler=fail("may fail"), on_error="continue", max_retries=0),
        Task(name="needed", description="d", handler=fail("the reason"), max_retries=0),
    ])
    result = getattr(team, run)([{"n": 1}])
    if run == "astart_for_each":
        result = asyncio.run(result)
    assert "the reason" in result["items"][0]["error"]


def test_a_stopped_batch_item_does_not_stop_the_next_one():
    from praisonaiagents import AgentTeam, Task
    agent = Agent(name="t", instructions="x", output="silent")
    team = AgentTeam(agents=[agent], tasks=[Task(description="go", agent=agent)])
    team._team_stopped = True
    team._reset_task_state_for_item()
    team._raise_if_stopped()


@pytest.mark.parametrize("cancel", ["handoff", "subagent"])
@routes
def test_an_agent_that_was_cancelled_has_not_done_its_task(server, route, cancel):
    """LiteLLM answers a cancel with a text, which is not the result."""
    from praisonaiagents.agent.handoff import Handoff
    from praisonaiagents.tools.subagent_tool import create_subagent_tool
    target, source, token = make(server, route), make(server, "native"), Token()
    chat = target.chat
    target.chat = lambda *args, **kwargs: chat(*args, **{**kwargs, "cancel_token": token.later()})
    server.mode = "silent"
    if cancel == "handoff":
        try:
            result = Handoff(target).execute_programmatic(source, "go")
            success, error = result.success, result.error
        except InterruptedError as raised:
            success, error = False, str(raised)
    else:
        result = create_subagent_tool(agent_resolver=lambda name: target)["function"](task="go", agent_name="t")
        success, error = result["success"], result["error"]
    assert not success and "user" in error


def test_the_older_async_route_reads_its_stream_no_longer_than_the_turn(server):
    from types import SimpleNamespace as Reply

    def first():
        """First."""
        return "1"

    agent = make(server, "native", tools=[first])
    call = Reply(id="c", function=Reply(name="first", arguments="{}"))
    asked = Reply(choices=[Reply(message=Reply(content=None, tool_calls=[call]))])
    server.mode = "drip"

    async def turn():
        from praisonaiagents.agent.chat_mixin import _enter_turn, _exit_turn, _TurnCancelToken
        token = _TurnCancelToken(None, deadline=time.monotonic() + TOOL_LIMIT)
        entered = _enter_turn(agent, token)
        try:
            return await agent._achat_completion(asked, [first])
        finally:
            _exit_turn(agent, entered)

    with pytest.raises(InterruptedError):
        asyncio.run(turn())


def test_an_answer_cut_off_by_its_length_is_no_answer_once_the_turn_is_cancelled(server, monkeypatch):
    from types import SimpleNamespace
    from praisonaiagents.llm import _continuation
    from praisonaiagents.llm.openai_client import OpenAIClient
    token = Token()
    # Cancelled once the answer is in, before the request for its rest is out.
    monkeypatch.setattr(_continuation, "warnings", SimpleNamespace(warn=lambda *args, **kw: token._event.set()))

    def answer(self, mode, body):
        self.send(200, json.dumps({
            "id": "r", "created": 1, "object": "chat.completion", "model": body["model"],
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "half"}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}).encode())

    monkeypatch.setattr(server.http.RequestHandlerClass, "answer", answer)
    client = OpenAIClient(api_key="x", base_url=server.url)
    with pytest.raises(InterruptedError):
        asyncio.run(client.achat_completion_with_tools(
            [{"role": "user", "content": "go"}], model="gpt-4o-mini", stream=False,
            cancel_token=token, raise_when_cancelled=True))
    assert server.requests == 1


def test_a_sync_limiter_does_not_hold_up_a_loop_that_closes():
    """asyncio.run() waits for the threads of its pool."""
    from praisonaiagents.llm.openai_client import OpenAIClient
    end = threading.Event()

    class Limiter:
        def acquire(self):
            end.wait(IGNORED)

    started = time.monotonic()
    with pytest.raises(InterruptedError):
        asyncio.run(OpenAIClient(api_key="x").achat_completion_with_tools(
            [{"role": "user", "content": "go"}], model="gpt-4o-mini", rate_limiter=Limiter(),
            cancel_token=Token().later(), raise_when_cancelled=True))
    end.set()
    assert time.monotonic() - started < IGNORED / 2


def test_a_stop_at_a_sync_limiter_reports_the_usage_once(server, script):
    """The limiter's thread sees the stop too."""
    from praisonaiagents.llm.openai_client import OpenAIClient
    end, token, reported = threading.Event(), Token(), []

    class Limiter:
        waits = 0

        def acquire(self):
            self.waits += 1
            if self.waits == 2:
                token.later()
                end.wait(IGNORED)

    def look():
        """Look."""

    async def execute(*args, **kwargs):
        return "found"

    script(lambda tools, results: (None, "look"))
    try:
        with pytest.raises(InterruptedError):  # run() returns after the limiter's thread
            asyncio.run(OpenAIClient(api_key="x", base_url=server.url).achat_completion_with_tools(
                [{"role": "user", "content": "go"}], model="gpt-4o-mini", tools=[look], stream=False,
                execute_tool_fn=execute, rate_limiter=Limiter(), cancel_token=token,
                raise_when_cancelled=True, usage_callback=reported.append))
    finally:
        end.set()
    assert len(reported) == 1


@pytest.mark.parametrize("ends", ["with an answer", "with an error"])
def test_wait_for_keeps_how_the_work_ended_after_its_time(ends):
    async def work():
        try:
            await asyncio.sleep(LIMIT * 100)
        except asyncio.CancelledError:
            if ends == "with an error":
                raise ValueError("clean-up")
            return "partial"

    if ends == "with an error":
        with pytest.raises(ValueError, match="clean-up"):
            asyncio.run(turn_limit.wait_for(work(), 0.01))
    else:
        assert asyncio.run(turn_limit.wait_for(work(), 0.01)) == "partial"


@pytest.mark.parametrize("loses", ["a context variable", "a cancel"])
def test_wait_for_loses_nothing_on_an_older_python(loses):
    import contextvars
    seen = contextvars.ContextVar("seen", default=0)

    async def main():
        task = asyncio.current_task()

        async def work():
            seen.set(1)
            if loses == "a cancel":
                task.cancel()
            return "done"

        return await turn_limit.wait_for(work(), 5), seen.get()

    if loses == "a cancel":
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(main())
    else:
        assert asyncio.run(main()) == ("done", 1)


@pytest.mark.parametrize("fails_with_left, counted", [(None, ["usage"]), (2, []), (1, ["usage"])])
def test_a_stream_that_outlives_its_turn_is_counted_and_closed(monkeypatch, fails_with_left, counted):
    """A caller such as the scheduler gives up on the turn, but still wants to know the cost."""
    over, seen, logged = [], [], []
    monkeypatch.setattr(turn_limit.logger, "debug", lambda *args, **kwargs: logged.append(args[0]))

    class Stream:
        chunks = [SimpleNamespace(usage=usage) for usage in (None, None, "usage", None)]

        def __init__(self):
            self.closed = asyncio.Event()
            self.left = list(self.chunks)

        def __aiter__(self):
            return self

        async def __anext__(self):
            if len(self.left) == fails_with_left:
                raise ConnectionError
            if not self.left:
                raise StopAsyncIteration
            return self.left.pop(0)

        async def aclose(self):
            self.closed.set()

    def check():
        if over:
            raise InterruptedError

    async def main():
        stream = Stream()
        limited = turn_limit.LimitedStream(check, stream, lambda reply: seen.append(reply.usage))
        await limited.__anext__()
        over.append(1)
        with pytest.raises(InterruptedError):
            await limited.__anext__()
        await asyncio.wait_for(stream.closed.wait(), 10)
        await asyncio.sleep(0)  # the reply is handed over right after
        await asyncio.sleep(0)

    asyncio.run(main())
    assert seen == counted
    assert logged == ["Reading an abandoned stream failed"] * (fails_with_left is not None)
