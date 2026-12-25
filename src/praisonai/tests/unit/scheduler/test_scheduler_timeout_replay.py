"""A scheduled run that started a tool is not run again; one that did nothing is.

Real agents against a local stub model. No clock decides anything: an attempt
times out when ``over`` is set, and whatever hangs does so until ``release`` is.
"""

import asyncio
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from praisonaiagents import Agent, AgentTeam, OutputConfig, Task
from pydantic import BaseModel

from praisonai.scheduler.agent_scheduler import AgentScheduler, RecipeExecutorAgent
from praisonai.scheduler.async_agent_scheduler import AsyncAgentScheduler, AsyncRecipeExecutorAgent

TIMEOUT = 1234  # the scheduler's; tells its wait_for() from all others
CALL = {"role": "assistant", "content": None, "tool_calls": [
    {"id": "c1", "type": "function", "function": {"name": "pay", "arguments": "{}"}}]}
HELLO = {"role": "assistant", "content": "hello"}


@pytest.fixture
def world(monkeypatch):
    """The stub model, the tool ``pay`` and the events that drive them."""
    w = SimpleNamespace(over=threading.Event(), release=threading.Event(), paid=[], requests=0,
                        tool_hangs=True, first_request_hangs=False, status=200, on_second_request=None)
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["content-length"])))
            with lock:
                w.requests += 1
                first = w.requests == 1
            status = w.status
            if w.on_second_request:  # the first is cut, and ends while the second waits
                message = HELLO
                if first:
                    w.over.set()
                    w.release.wait(10)
                else:
                    status = 200
                    w.release.set()
                    w.on_second_request()
            elif w.first_request_hangs:
                message = CALL if first else HELLO
                if first:
                    w.over.set()
                    w.release.wait(10)
            else:
                message = HELLO if request["messages"][-1]["role"] == "tool" else CALL
            body = json.dumps({
                "id": "x", "object": "chat.completion", "created": 1, "model": "gpt-4o-mini",
                "choices": [{"index": 0, "message": message,
                             "finish_reason": "tool_calls" if message is CALL else "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}).encode()
            kind = "application/json"
            if request.get("stream") and status == 200:
                chunk = {"id": "x", "object": "chat.completion.chunk", "created": 1, "model": "gpt-4o-mini"}
                kind, body = "text/event-stream", b"".join(b"data: %s\n\n" % data for data in (
                    json.dumps({**chunk, "choices": [{"index": 0, "delta": message, "finish_reason": "stop"}]}).encode(),
                    json.dumps({**chunk, "choices": [], "usage": json.loads(body)["usage"]}).encode(), b"[DONE]"))
            try:
                self.send_response(status)
                self.send_header("content-type", kind)
                self.send_header("retry-after-ms", "1")
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except OSError:
                pass  # the abandoned run has hung up

    def pay():
        """Pay the bill."""
        w.paid.append(1)
        if w.tool_hangs:
            w.over.set()
            w.release.wait(10)
        return "paid"

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    monkeypatch.setenv("OPENAI_API_KEY", "sk-x")
    monkeypatch.setenv("OPENAI_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
    w.pay = pay
    w.agent = lambda cls=Agent: cls(name="a", instructions="hi", output="silent", llm="gpt-4o-mini", tools=[pay])
    yield w
    w.release.set()
    server.shutdown()
    server.server_close()


def _run_sync(w, agent, timeout, **options):
    scheduler = AgentScheduler(agent, "task", timeout=timeout, **options)
    scheduler._stop_event = SimpleNamespace(wait=lambda seconds: False)  # no backoff
    with ThreadPoolExecutor(3) as pool:
        def submit(*call):
            ended = threading.Event()
            future = pool.submit(*call)
            future.add_done_callback(lambda _: ended.set())

            def result(timeout):
                while not (w.over.is_set() or ended.wait(0.01)):
                    pass
                if w.over.is_set():
                    w.over.clear()
                    raise FuturesTimeout
                return type(future).result(future)
            future.result = result
            return future

        scheduler._get_timeout_executor = lambda: SimpleNamespace(submit=submit)
        try:
            scheduler._execute_with_retry(3)
        finally:
            w.release.set()
    return scheduler  # the abandoned runs have ended too


def _run_async(w, agent, timeout, monkeypatch, **options):
    scheduler = AsyncAgentScheduler(agent, "task", timeout=timeout, **options)
    scheduler._sleep_or_stop = AsyncMock(return_value=False)
    real = asyncio.wait_for

    async def wait_for(awaitable, timeout):
        if timeout != TIMEOUT:
            return await real(awaitable, timeout)
        task = asyncio.ensure_future(awaitable)
        while not (w.over.is_set() or task.done()):
            await asyncio.sleep(0.01)
        if w.over.is_set():
            w.over.clear()
            task.cancel()
            raise asyncio.TimeoutError
        return task.result()

    async def run():
        try:
            await scheduler._execute_with_retry(3)
        finally:
            w.release.set()

    monkeypatch.setattr(asyncio, "wait_for", wait_for)
    asyncio.run(run())
    return scheduler


@pytest.fixture(params=["sync", "async"])
def schedule(request, world, monkeypatch):
    def run(agent, timeout=TIMEOUT, **options):
        if request.param == "sync":
            return _run_sync(world, agent, timeout, **options)
        return _run_async(world, agent, timeout, monkeypatch, **options)
    run.kind = request.param
    return run


@pytest.mark.parametrize("kind", ["agent", "team", "recipe"])
def test_a_run_that_timed_out_in_a_tool_is_not_run_again(schedule, world, monkeypatch, kind):
    target = world.agent()
    if kind == "team":
        target = AgentTeam(agents=[target], output="silent",
                           tasks=[Task(description="t", expected_output="o", agent=target)])
    elif kind == "recipe":
        monkeypatch.setattr(import_module("praisonai.recipe.bridge"), "execute_resolved_recipe",
                            lambda resolved, agent=target: agent.start("task"))
        wrapper = RecipeExecutorAgent if schedule.kind == "sync" else AsyncRecipeExecutorAgent
        target = wrapper(SimpleNamespace(name="r"))
    scheduler = schedule(target)
    assert len(world.paid) == 1
    assert (scheduler._failure_count, scheduler._success_count) == (1, 0)


def test_a_run_that_timed_out_before_any_tool_is_run_again(schedule, world):
    """And the first run, whose model answers late, starts no tool any more."""
    world.first_request_hangs = True
    scheduler = schedule(world.agent())
    assert world.requests == 2
    assert (scheduler._failure_count, scheduler._success_count) == (0, 1)
    assert world.paid == []


@pytest.mark.parametrize("restart_safe, idempotent, runs", [(None, None, 1), (True, None, 3), (False, True, 1)])
def test_a_run_that_failed_after_a_tool_needs_the_mark_to_run_again(
    schedule, world, restart_safe, idempotent, runs
):
    class Failing(Agent):
        async def astart(self, *args, **kwargs):
            await super().astart(*args, **kwargs)
            raise RuntimeError("the answer was unusable")

    world.tool_hangs = False
    if restart_safe is not None:
        world.pay.restart_safe = restart_safe
    if idempotent is not None:
        world.pay.idempotent = idempotent
    scheduler = schedule(world.agent(Failing), timeout=None)
    assert len(world.paid) == runs
    assert scheduler._failure_count == 1


def test_a_recipe_with_a_restart_safe_tool_can_retry(schedule, world, monkeypatch):
    world.tool_hangs = False
    world.pay.restart_safe = True
    agent = world.agent()

    def fail_after_tool(_resolved):
        agent.start("task")
        raise RuntimeError("the result could not be rendered")

    monkeypatch.setattr(import_module("praisonai.recipe.bridge"), "execute_resolved_recipe", fail_after_tool)
    wrapper = RecipeExecutorAgent if schedule.kind == "sync" else AsyncRecipeExecutorAgent
    scheduler = schedule(wrapper(SimpleNamespace(name="r")), timeout=None)
    assert len(world.paid) == 3
    assert scheduler._failure_count == 1


@pytest.mark.parametrize("mark, runs", [(None, 1), (False, 1), (True, 3)])
def test_a_wrapper_does_not_hide_the_tools_of_a_task(schedule, world, monkeypatch, mark, runs):
    def look():
        """Look."""
        return "seen"

    look.restart_safe = True
    world.tool_hangs = False
    if mark is not None:
        world.pay.restart_safe = mark
    agent = world.agent()
    agent.tools = [look]

    def fail_after_team(_resolved):
        AgentTeam(agents=[agent], output="silent", tasks=[
            Task(description="t", expected_output="o", agent=agent, tools=[world.pay])]).start()
        raise RuntimeError("the result could not be rendered")

    monkeypatch.setattr(import_module("praisonai.recipe.bridge"), "execute_resolved_recipe", fail_after_team)
    wrapper = RecipeExecutorAgent if schedule.kind == "sync" else AsyncRecipeExecutorAgent
    scheduler = schedule(wrapper(SimpleNamespace(name="r")), timeout=None)
    assert len(world.paid) == runs
    assert scheduler._failure_count == 1


@pytest.mark.parametrize("reason, output, failed", [
    ("error", "", True), ("timeout", "Task timed out", True), ("interrupted", "Task interrupted: user", True),
    ("cancelled", "Task cancelled", True), ("max_iterations", "Max iterations reached", True),
    ("budget_exhausted", "a partial result", False), ("budget_paused", "a partial result", False),
    ("budget_exhausted", "", True),
])
def test_scheduled_autonomy_result_uses_its_terminal_reason(schedule, world, reason, output, failed):
    from praisonaiagents.agent.autonomy import AutonomyResult

    class ReportingAgent(Agent):
        async def astart(self, *args, **kwargs):
            await super().astart(*args, **kwargs)
            return AutonomyResult(
                success=False, output=output, completion_reason=reason,
                error="the model failed" if reason == "error" else None,
            )

    world.tool_hangs = False
    scheduler = schedule(world.agent(ReportingAgent), timeout=None)

    assert world.paid == [1]
    assert (scheduler._failure_count, scheduler._success_count) == (
        (1, 0) if failed else (0, 1)
    )


@pytest.mark.parametrize("scheduler_class", [AgentScheduler, AsyncAgentScheduler])
def test_a_real_run_at_its_iteration_limit_has_no_answer(world, scheduler_class):
    agent = Agent(name="a", instructions="hi", output="silent", llm="gpt-4o-mini", tools=[world.pay],
                  autonomy={"mode": "iterative", "max_iterations": 1, "completion_promise": "DONE"})
    world.tool_hangs, delivered, failures = False, [], []
    scheduler = scheduler_class(agent, "task", on_success=delivered.append, on_failure=failures.append)
    ran = scheduler._execute_with_retry(3)
    if scheduler_class is AsyncAgentScheduler:
        asyncio.run(ran)
    assert (world.paid, delivered, len(failures)) == ([1], [], 1)
    assert "max_iterations" in str(failures[0])


def test_overlapping_runs_keep_their_own_record_of_tools(schedule, world):
    """As after stop() and start() during a run: the second run used no tool, the first did."""
    world.tool_hangs, calls = False, []

    class Overlapped(Agent):
        def start(self, prompt, **kwargs):
            calls.append(1)
            if len(calls) % 2 == 0:
                return "nothing to pay"
            super().start(prompt, **kwargs)
            other = threading.Thread(target=other_run)
            other.start()
            other.join()
            raise RuntimeError("the result could not be sent")

        async def astart(self, prompt, **kwargs):
            calls.append(1)
            if len(calls) % 2 == 0:
                return "nothing to pay"
            await super().astart(prompt, **kwargs)
            await scheduler._execute_with_retry(1)
            raise RuntimeError("the result could not be sent")

    agent = world.agent(Overlapped)
    if schedule.kind == "sync":
        scheduler = AgentScheduler(agent, "task")
        scheduler._executor = SimpleNamespace(execute=agent.start)
        scheduler._stop_event = SimpleNamespace(wait=lambda seconds: False)
        other_run = partial(scheduler._execute_with_retry, 1)
        scheduler._execute_with_retry(3)
    else:
        scheduler = AsyncAgentScheduler(agent, "task")
        scheduler._sleep_or_stop = AsyncMock(return_value=False)
        asyncio.run(scheduler._execute_with_retry(3))
    assert len(world.paid) == 1
    assert (scheduler._failure_count, scheduler._success_count) == (1, 1)


def _failing_team(w, *tasks):
    """A team whose ``start()`` and ``astart()`` lose their result after the last task."""
    team = AgentTeam(agents=[w.agent()], output="silent", tasks=list(tasks))
    team.agents[0].tools = []
    real = {"start": team.start, "astart": team.astart}

    def start(*args, **kwargs):
        real["start"](*args, **kwargs)
        raise RuntimeError("no network")

    async def astart(*args, **kwargs):
        await real["astart"](*args, **kwargs)
        raise RuntimeError("no network")

    team.start, team.astart = start, astart
    return team


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("mark, runs", [(None, 1), (False, 1), (True, 3)])
def test_a_handler_that_started_counts_as_a_tool(schedule, world, mark, runs, is_async):
    handled = []

    def book(context):
        handled.append(1)
        return "booked"

    async def abook(context):
        return book(context)

    handler = abook if is_async else book
    if mark is not None:
        handler.restart_safe = mark
    scheduler = schedule(_failing_team(world, Task(name="book", description="b", handler=handler)), timeout=None)
    assert len(handled) == runs
    assert scheduler._failure_count == 1


def test_a_handler_that_did_not_start_does_not_stop_the_next_attempt(schedule, world):
    handled, tried = [], []
    team = _failing_team(
        world, Task(name="book", description="b", handler=handled.append, should_run=lambda context: tried.append(1)))
    schedule(team, timeout=None)
    assert (len(tried), handled) == (3, [])


def test_an_abandoned_run_starts_no_handler(world):
    """Its thread is still at the first handler when the time runs out. It must not go on to the next."""
    handled = []

    def look(context):
        world.over.set()
        world.release.wait(10)
        return "seen"

    team = AgentTeam(agents=[world.agent()], output="silent", tasks=[
        Task(name="look", description="l", handler=look),
        Task(name="book", description="b", handler=handled.append)])
    scheduler = _run_sync(world, team, TIMEOUT)  # waits for the thread
    assert not handled
    assert (scheduler._failure_count, scheduler._success_count) == (1, 0)


def test_a_structured_answer_with_a_success_field_is_an_answer(schedule):
    """Its field tells about the subject of the answer, not about the run."""
    class Report(BaseModel):
        success: bool
        service: str

    class Checker:
        def start(self, prompt):
            return Report(success=False, service="mail")

    delivered = []
    scheduler = schedule(Checker(), timeout=None, on_success=delivered.append)
    assert (scheduler._failure_count, scheduler._success_count) == (0, 1)
    assert delivered == [Report(success=False, service="mail")]


def test_a_failed_model_request_is_a_failed_run(schedule, world):
    """The agent returns None then. It used no tool, so the run is tried again."""
    world.status = 401
    scheduler = schedule(world.agent(), timeout=None)
    assert (scheduler._failure_count, scheduler._success_count) == (1, 0)
    assert world.requests >= 3


@pytest.mark.parametrize("other_status", [200, 403])
def test_a_failed_run_reports_its_own_error_although_another_run_overlaps(schedule, world, other_status):
    """The other run starts before this one is judged. It resets or replaces the agent's last error."""
    class Overlapped(Agent):
        async def astart(self, prompt, **kwargs):
            world.status = 401
            result = await super().astart(prompt, **kwargs)
            world.status, world.tool_hangs = other_status, False
            other = threading.Thread(target=lambda: asyncio.run(Agent.astart(self, "another task")))
            other.start()
            other.join()
            assert "401" not in str(self._last_error)
            return result

    failures = []
    scheduler = schedule(world.agent(Overlapped), timeout=None, on_failure=failures.append)
    assert (scheduler._failure_count, scheduler._success_count) == (1, 0)
    assert "401" in str(failures[0])


CUT_CALLS = pytest.mark.parametrize("model, stream", [
    ("gpt-4o-mini", False), ("gpt-4o-mini", True), ("openai/gpt-3.5-turbo", False), ("openai/gpt-3.5-turbo", True)])


def _agent_on(model, stream):
    if "/" in model:
        pytest.importorskip("litellm")
    return Agent(name="a", instructions="hi", llm=model, output=OutputConfig(stream=stream, verbose=False))


@CUT_CALLS
def test_a_model_call_cut_by_the_timeout_counts_toward_the_budget(schedule, world, model, stream):
    """The provider bills it. The next run does not wait for it."""
    agent = _agent_on(model, stream)

    def until_the_first_is_counted():
        end = time.monotonic() + 10
        while not agent.total_cost and time.monotonic() < end:
            time.sleep(0.01)

    world.on_second_request = until_the_first_is_counted
    scheduler = schedule(agent)
    assert (world.requests, scheduler._success_count) == (2, 1)
    assert agent.cost_summary["llm_calls"] == 2
    assert scheduler._total_cost == pytest.approx(agent.total_cost)


@CUT_CALLS
def test_a_model_call_cut_by_the_timeout_is_not_sent_again(schedule, world, model, stream):
    """The provider asks for a retry after the run was given up."""
    third = threading.Event()

    def wait_for_a_third():
        end = time.monotonic() + 1
        while world.requests < 3 and time.monotonic() < end:
            time.sleep(0.01)
        if world.requests > 2:
            third.set()

    world.status, world.on_second_request = 503, wait_for_a_third
    scheduler = schedule(_agent_on(model, stream))
    assert scheduler._success_count == 1
    assert not third.is_set()
