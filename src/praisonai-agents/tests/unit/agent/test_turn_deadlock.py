"""Agents that can call each other must not wait for each other for ever.

Each turn holds its agent's turn lock while its tools run. When A's turn called
B while B's turn called A, both waited for ever. The call that would close such
a cycle now raises, but only if every wait in it is certain: a call that would
have finished on its own, sooner or later, must never be refused.
"""

import asyncio
import contextvars
import functools
import gc
import pickle
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from praisonaiagents import Agent, AgentTeam, handoff
from praisonaiagents.agent import turn_lock
from praisonaiagents.agent.turn_lock import serial_aturn, serial_stream_turn, serial_turn
from praisonaiagents.background.runner import BackgroundRunner
from praisonaiagents.config.feature_configs import ToolConfig
from praisonaiagents.hooks.middleware import _invoke_observer
from praisonaiagents.model_harness import ScriptedModel
from praisonaiagents.tools.call_executor import _run_with_timeout
from praisonaiagents.utils.async_bridge import (
    run_coroutine_from_any_context,
    run_coroutine_on_thread_loop,
    spawn_background,
)

LIMIT = 10  # seconds; reached only when something is stuck
REFUSED = "waiting for this one"


class Bot:
    """The three kinds of turn, without a model. ``work`` runs inside the turn."""

    def __init__(self, name):
        self.name = name

    @serial_turn
    def chat(self, work=None):
        return work() if work else self.name

    @serial_stream_turn
    def stream(self, *steps):
        for step in steps:
            yield step() if step else self.name

    @serial_aturn
    async def achat(self, work=None):
        return await work() if work else self.name


def _start(*calls):
    """Run each call on its own thread; return a function that joins them."""
    results = [None] * len(calls)

    def run(i, call):
        try:
            results[i] = call()
        except Exception as e:
            results[i] = e

    threads = [threading.Thread(target=run, args=c, daemon=True) for c in enumerate(calls)]
    for t in threads:
        t.start()

    def join():
        deadline = time.monotonic() + LIMIT
        for t in threads:
            t.join(max(0, deadline - time.monotonic()))
        assert not any(t.is_alive() for t in threads), "turns are waiting for each other"
        return results

    return join


def _run_async(main):
    """asyncio.run with a time limit that the turns cannot see, so they count as unlimited."""

    async def limited():
        task, ended = asyncio.ensure_future(main()), asyncio.Event()
        task.add_done_callback(lambda _: ended.set())
        asyncio.get_running_loop().call_later(LIMIT, ended.set)
        await ended.wait()
        assert task.done(), "turns are waiting for each other"
        return task.result()

    return asyncio.run(limited())


async def _settle():
    """Let every other task run until it waits for something."""
    for _ in range(20):
        await asyncio.sleep(0)


def _pause():
    """Let other threads reach the lock they need; too short only weakens a test."""
    time.sleep(0.05)


def _until_waits(waiter, agent):
    """Wait until the turn that runs on ``waiter`` waits for ``agent``."""
    end = time.monotonic() + LIMIT
    while turn_lock._owners[waiter._turn_lock].wants is not agent._turn_lock:
        assert time.monotonic() < end
        time.sleep(0.001)


def _refusals(results):
    return [r for r in results if REFUSED in str(r)]


@pytest.fixture(autouse=True)
def _nothing_left_behind(monkeypatch, tmp_path):
    """An own, empty wait graph per test, which must be empty again at the end."""
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))  # no settings of the developer
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(turn_lock, "_owners", type(turn_lock._owners)(), raising=False)
    yield
    gc.collect()
    deadline = time.monotonic() + LIMIT
    while turn_lock._owners and time.monotonic() < deadline:
        time.sleep(0.01)  # a call that was given up may still be ending on its thread
    assert not turn_lock._owners


# --- real agents, default settings ------------------------------------------


def _ring(size, make_tool, **kwargs):
    """Agents in a ring; on "top" each one calls the next through a tool."""

    def script(req):
        if req.last_user_message == "top" and not req.tool_results:
            return ScriptedModel.tool_call("ask_other", {"message": "nested"})
        return f"re: {req.last_user_message}"

    agents = []
    for i in range(size):
        agents.append(Agent(
            name=f"agent{i}", instructions="bot", llm=ScriptedModel([script] * 3),
            tools=[make_tool(agents, (i + 1) % size)], **kwargs,
        ))
    return agents


def _tool_results(agents):
    # Later requests repeat the results of earlier ones: count each once per agent.
    return [r for a in agents for r in {str(r) for q in a.llm_instance.requests for r in q.tool_results}]


def _sync_ring(size, **kwargs):
    all_busy = threading.Barrier(size)

    def make_tool(agents, other):
        def ask_other(message: str) -> str:
            """Ask the other agent."""
            all_busy.wait(LIMIT)
            return str(agents[other].chat(message))

        return ask_other

    return _ring(size, make_tool, **kwargs)


async def _chat_in_a_loop(agent):
    return agent.chat("top")


@pytest.mark.parametrize("size", [2, 3])
@pytest.mark.parametrize("ask", [
    lambda agent: agent.chat("top"),
    lambda agent: "".join(map(str, agent.start("top", stream=True))),
    lambda agent: asyncio.run(_chat_in_a_loop(agent)),
], ids=["chat", "stream", "chat-inside-a-running-loop"])
def test_agents_calling_each_other_from_threads_all_answer(ask, size):
    agents = _sync_ring(size)
    results = _start(*(lambda agent=agent: ask(agent) for agent in agents))()
    assert all("re: top" in str(r) for r in results), results
    assert len(_refusals(_tool_results(agents))) == 1  # one call was refused, the others ran


@pytest.mark.parametrize("size", [2, 3])
def test_agents_calling_each_other_under_gather_all_answer(size):
    async def main():
        busy, all_busy = [], asyncio.Event()

        def make_tool(agents, other):
            async def ask_other(message: str) -> str:
                """Ask the other agent."""
                busy.append(other)
                if len(busy) == size:
                    all_busy.set()
                await all_busy.wait()
                return str(await agents[other].achat(message))

            return ask_other

        agents = _ring(size, make_tool)
        assert await asyncio.gather(*(a.achat("top") for a in agents)) == ["re: top"] * size
        assert len(_refusals(_tool_results(agents))) == 1

    _run_async(main)


def test_a_cycle_is_found_after_another_gather_child_failed():
    a, b = Bot("a"), Bot("b")

    async def main():
        failed, outcomes = asyncio.Event(), []

        async def ask(other):
            await failed.wait()
            await asyncio.sleep(0)
            try:
                outcomes.append(await other.achat())
            except turn_lock.AgentTurnDeadlockError as e:
                outcomes.append(e)

        async def fail():
            await asyncio.sleep(0)
            raise ValueError("sibling")

        turns = [asyncio.ensure_future(x.achat(lambda y=y: ask(y))) for x, y in ((a, b), (b, a))]
        with pytest.raises(ValueError):
            await asyncio.gather(*turns, fail())
        failed.set()  # the other two go on without a time limit
        await asyncio.wait(turns)
        assert len(_refusals(outcomes)) == 1

    _run_async(main)


def test_the_default_model_client_marks_the_thread_of_a_sync_tool():
    """OpenAIClient drives chat() on an event loop and runs its sync tools in worker threads."""
    from praisonaiagents.llm.openai_client import OpenAIClient
    from openai.types.chat import ChatCompletion

    a, b, both_busy, outcomes = Bot("a"), Bot("b"), threading.Barrier(2), []

    def reply(reason, **message):
        choice = {"index": 0, "finish_reason": reason, "message": {"role": "assistant", "content": None, **message}}
        return ChatCompletion.model_validate(
            {"id": "x", "object": "chat.completion", "created": 1, "model": "m", "choices": [choice]}
        )

    def model_turn(other):
        def execute_tool(name, arguments, tool_call_id=None):
            both_busy.wait(LIMIT)
            try:
                outcomes.append(other.chat())
            except turn_lock.AgentTurnDeadlockError as e:
                outcomes.append(e)

        call = {"id": "1", "type": "function", "function": {"name": "tool", "arguments": "{}"}}
        replies = [reply("tool_calls", tool_calls=[call]), reply("stop", content="ok")]

        async def create(**_):
            return replies.pop(0)

        client = OpenAIClient(api_key="x")
        client.acreate_completion = create
        schema = {"name": "tool", "parameters": {"type": "object", "properties": {}}}
        client.chat_completion_with_tools(
            [{"role": "user", "content": "hi"}], model="gpt-4o-mini", stream=False, verbose=False,
            tools=[{"type": "function", "function": schema}], execute_tool_fn=execute_tool,
        )

    _start(lambda: a.chat(lambda: model_turn(b)), lambda: b.chat(lambda: model_turn(a)))()
    assert len(outcomes) == 2 and len(_refusals(outcomes)) == 1, outcomes


@pytest.mark.parametrize("timeout, refused", [(0, 1), (0.3, 0)])
def test_mutual_handoffs_are_refused_only_without_a_deadline(timeout, refused):
    """A handoff has a deadline by default (300 s), so the cycle ends by itself."""
    both_busy = threading.Barrier(2)

    def make_tool(agents, other):
        def ask_other(message: str) -> str:
            """Hand off."""
            both_busy.wait(LIMIT)
            edge = handoff(agents[other], timeout_seconds=timeout)
            return str(edge.to_tool_function(agents[1 - other])(message=message))

        return ask_other

    agents = _ring(2, make_tool)
    results = _start(*(lambda a=a: a.chat("top") for a in agents))()
    assert results == ["re: top"] * 2
    assert len(_refusals(_tool_results(agents))) == refused


# --- cycles -----------------------------------------------------------------


def _call(bot, mode, work=None):
    """Take a turn of ``bot`` from sync code."""
    if mode == "stream":
        return list(bot.stream(work))[0]
    return bot.chat(work)


@pytest.mark.parametrize("size", [2, 3, 5])
@pytest.mark.parametrize("mode", ["sync", "stream"])
def test_a_ring_of_agents_refuses_exactly_one_call(mode, size):
    bots = [Bot(f"bot{i}") for i in range(size)]
    all_busy = threading.Barrier(size)

    def turn(i):
        def work():
            all_busy.wait(LIMIT)
            return _call(bots[(i + 1) % size], mode)

        return lambda: _call(bots[i], mode, work)

    results = _start(*map(turn, range(size)))()
    errors = [r for r in results if isinstance(r, turn_lock.AgentTurnDeadlockError)]
    assert len(errors) == 1, results
    assert "'bot" in str(errors[0])  # names the busy agent


@pytest.mark.parametrize("mode", ["sync", "stream"])
def test_a_cycle_through_a_nested_turn_is_refused(mode):
    """a's turn runs c's turn, which calls b; b's turn calls a."""
    a, b, c, both_busy = Bot("a"), Bot("b"), Bot("c"), threading.Barrier(2)

    def then_call(bot):
        both_busy.wait(LIMIT)
        return _call(bot, mode)

    results = _start(
        lambda: _call(a, mode, lambda: _call(c, mode, lambda: then_call(b))),
        lambda: _call(b, mode, lambda: then_call(a)),
    )()
    assert len(_refusals(results)) == 1, results


BRIDGES = pytest.mark.parametrize("bridge", [run_coroutine_from_any_context, run_coroutine_on_thread_loop])


@BRIDGES
def test_a_cycle_through_the_async_bridge_without_a_timeout_is_refused(bridge):
    a, b, both_busy = Bot("a"), Bot("b"), threading.Barrier(2)

    def call(other):
        async def work():
            both_busy.wait(LIMIT)
            return other.chat()

        return lambda: bridge(work(), None)

    results = _start(lambda: a.chat(call(b)), lambda: b.chat(call(a)))()
    assert len(_refusals(results)) == 1, results


@BRIDGES
def test_a_bridged_wait_with_a_timeout_never_closes_a_cycle(bridge):
    a, b, both_busy = Bot("a"), Bot("b"), threading.Barrier(2)

    async def call_b():
        await asyncio.sleep(0)
        return await asyncio.wrap_future(_left.pop())

    def give_up_on_b():
        """A thread that a's turn waits for, but only until the bridge times out."""
        both_busy.wait(LIMIT)
        _left.append(pool.submit(contextvars.copy_context().run, b.chat))
        with pytest.raises((TimeoutError, asyncio.TimeoutError)):
            bridge(call_b(), 0.2)
        return "a went on"

    def b_calls_a():
        both_busy.wait(LIMIT)
        _pause()
        return a.chat()

    with ThreadPoolExecutor(1) as pool:
        assert _start(lambda: a.chat(give_up_on_b), lambda: b.chat(b_calls_a))() == ["a went on", "a"]


# --- no false alarms: every call here finishes without a refusal -------------


@pytest.mark.parametrize("mode", ["sync", "stream"])
def test_a_chain_queued_behind_a_busy_agent_waits_and_finishes(mode):
    a, b, c = Bot("a"), Bot("b"), Bot("c")
    release, busy = threading.Event(), threading.Event()

    def hold():
        busy.set()
        assert release.wait(LIMIT)
        return "held"

    holder = _start(lambda: _call(c, mode, hold))
    assert busy.wait(LIMIT)
    waiting = _start(
        lambda: _call(a, mode, lambda: _call(b, mode, lambda: _call(c, mode))),  # a -> b -> c
        lambda: _call(b, mode, lambda: _call(c, mode)),
        lambda: _call(a, mode),
        lambda: _call(c, mode),
    )
    _pause()
    release.set()
    assert holder() == ["held"]
    assert waiting() == ["c", "c", "a", "c"]


def test_an_async_chain_queued_behind_a_busy_agent_waits_and_finishes():
    async def main():
        a, b, c = Bot("a"), Bot("b"), Bot("c")
        release = asyncio.Event()

        async def b_calls_c():
            return await b.achat(c.achat)

        holder = asyncio.create_task(c.achat(release.wait))
        await asyncio.sleep(0)
        waiting = asyncio.gather(a.achat(b_calls_c), b.achat(c.achat), a.achat(), c.achat())
        await _settle()
        release.set()
        await holder
        assert await waiting == ["c", "c", "a", "c"]

    _run_async(main)


def test_an_agent_reached_again_by_its_own_turn_does_not_wait():
    a, b = Bot("a"), Bot("b")
    assert a.chat(lambda: b.chat(lambda: list(a.stream(a.chat)))) == ["a"]

    async def main():
        async def b_calls_a():
            return await b.achat(a.achat)

        return await a.achat(b_calls_a)

    assert _run_async(main) == "a"


@pytest.mark.parametrize("finish", ["resume", "close"])
def test_a_paused_stream_finished_by_another_thread_is_no_cycle(finish):
    """The thread that began a's stream waits for b, and b waits for a. Not a
    cycle: a third thread still holds the stream and ends it."""
    a, b = Bot("a"), Bot("b")
    stream, b_busy = a.stream(None, None), threading.Event()

    def b_calls_a():
        b_busy.set()
        return a.chat()

    def begin_then_call_b():
        next(stream)
        b_turn = _start(lambda: b.chat(b_calls_a))
        assert b_busy.wait(LIMIT)
        return b.chat(), b_turn()

    starter = _start(begin_then_call_b)
    assert b_busy.wait(LIMIT)
    _pause()
    _start(stream.close if finish == "close" else lambda: list(stream))()
    assert starter() == [("b", ["a"])]


def _raw_thread(work):
    threading.Thread(target=contextvars.copy_context().run, args=(work,), daemon=True).start()


def _background_job(work):
    BackgroundRunner().submit_sync(work)


def _same_pool_thread(work):
    """The worker that ran the tool runs work left behind by it, in a copied context."""
    with ThreadPoolExecutor(1) as pool:
        run = contextvars.copy_context().run
        pool.submit(run, turn_lock.awaited(lambda: _left.append(contextvars.copy_context().run))).result()
        pool.shutdown = lambda *_, **__: None  # do not wait for the work below
        pool.submit(_left.pop(), work)


_left = []


@pytest.mark.parametrize("start_work", [_raw_thread, _background_job, _same_pool_thread])
@pytest.mark.parametrize("work_first", [True, False], ids=["work-waits-first", "work-waits-last"])
def test_work_nobody_waits_for_does_not_block_the_turn_that_started_it(start_work, work_first):
    """a's turn starts work that needs busy b and goes on; b's turn calls a. All finish."""
    a, b = Bot("a"), Bot("b")
    b_busy, started, b_calls, done = (threading.Event() for _ in range(4))

    def b_calls_a():
        b_busy.set()
        assert not work_first or started.wait(LIMIT)
        b_calls.set()
        return a.chat()

    def start_then_go_on():
        assert b_busy.wait(LIMIT)
        assert work_first or b_calls.wait(LIMIT)
        _pause()
        start_work(lambda: b.chat() and done.set())
        _pause()
        started.set()
        _pause()
        return "a went on"

    assert _start(lambda: a.chat(start_then_go_on), lambda: b.chat(b_calls_a))() == ["a went on", "a"]
    assert done.wait(LIMIT)


def test_a_cycle_inside_background_jobs_is_still_refused():
    """The jobs do not block the submitting turn, but they do block each other."""
    owner, bots, runner = Bot("owner"), [Bot("a"), Bot("b"), Bot("c")], BackgroundRunner()
    all_busy = threading.Barrier(3)

    def calls(other):
        def work():
            all_busy.wait(LIMIT)
            return other.chat()

        return work

    def submit_all():
        return [runner.submit_sync(bot.chat, args=(calls(bots[(i + 1) % 3]),)) for i, bot in enumerate(bots)]

    jobs = _start(lambda: owner.chat(submit_all))()[0]
    deadline = time.monotonic() + LIMIT
    while not all(job.is_completed for job in jobs) and time.monotonic() < deadline:
        time.sleep(0.005)
    assert len(_refusals(job.error for job in jobs)) == 1, jobs


def _handoff_worker(call, timeout):
    target = Agent(name="target", instructions="bot", llm=ScriptedModel(["x"]))
    return handoff(target, timeout_seconds=timeout)._run_with_limits(target, call, None)


def _tool_agent(call, timeout):
    async def ask() -> str:
        """Ask."""
        return await call()

    def ask_sync() -> str:
        """Ask."""
        return call()

    ask_sync.__name__ = "ask"
    return Agent(
        name="caller", instructions="bot", llm=ScriptedModel(["x"]),
        tools=[ask if asyncio.iscoroutinefunction(call) else ask_sync], tool_config=ToolConfig(timeout=timeout),
    )


def _tool_worker(call, timeout):
    return _tool_agent(call, timeout).execute_tool("ask", {})


def _async_tool_worker(call, timeout):
    return asyncio.run(_tool_agent(call, timeout).execute_tool_async("ask", {}))


@pytest.mark.parametrize("give_up_first", [True, False], ids=["after-the-timeout", "before-the-timeout"])
@pytest.mark.parametrize("run_worker", [_run_with_timeout, _handoff_worker, _tool_worker, _async_tool_worker])
def test_a_call_with_a_timeout_never_closes_a_cycle(run_worker, give_up_first):
    """a's call to busy c times out and a goes on; c's turn calls a. Both finish."""
    a, c = Bot("a"), Bot("c")
    c_busy, timed_out, worker_done = threading.Event(), threading.Event(), threading.Event()

    def c_calls_a():
        c_busy.set()
        assert not give_up_first or timed_out.wait(LIMIT)
        return a.chat()

    def call_c():
        try:
            return c.chat()
        finally:
            worker_done.set()

    def give_up_on_c():
        assert c_busy.wait(LIMIT)
        try:
            run_worker(call_c, 0.2)
        except Exception as e:
            assert "timed out" in str(e), e
        timed_out.set()
        _pause()
        return "a went on"

    # An asyncio.run() around a's timed-out worker joins it, so there a cannot go on first.
    if run_worker is _async_tool_worker:
        loop = asyncio.new_event_loop()
        agent = _tool_agent(call_c, 0.2)

        def run_worker(call, timeout):
            return loop.run_until_complete(agent.execute_tool_async("ask", {}))

    assert _start(lambda: a.chat(give_up_on_c), lambda: c.chat(c_calls_a))() == ["a went on", "a"]
    assert worker_done.wait(LIMIT)  # the abandoned worker ends too


async def _wait_for(call):
    await asyncio.wait_for(call(), 0.1)


async def _asyncio_timeout(call):
    if not hasattr(asyncio, "timeout"):
        pytest.skip("asyncio.timeout needs Python 3.11")
    async with asyncio.timeout(0.1):
        await call()


async def _anyio_timeout(call):
    anyio = pytest.importorskip("anyio")
    with anyio.fail_after(0.1):
        await call()


async def _agent_tool_timeout(call):
    result = await _tool_agent(call, 0.1).execute_tool_async("ask", {})
    assert "timed out" in str(result)
    raise asyncio.TimeoutError


@pytest.mark.parametrize("timed", [_wait_for, _asyncio_timeout, _anyio_timeout, _agent_tool_timeout])
@pytest.mark.parametrize("a_first", [True, False], ids=["timed-wait-first", "timed-wait-last"])
def test_an_async_timeout_in_the_same_task_never_closes_a_cycle(timed, a_first):
    async def main():
        a, b, a_waits, b_waits = Bot("a"), Bot("b"), asyncio.Event(), asyncio.Event()

        async def call_b():
            a_waits.set()
            return await b.achat()

        async def give_up_on_b():
            await (asyncio.sleep(0) if a_first else b_waits.wait())
            with pytest.raises((TimeoutError, asyncio.TimeoutError)):
                await timed(call_b)
            return "a went on"

        async def b_calls_a():
            await (a_waits.wait() if a_first else asyncio.sleep(0))
            b_waits.set()
            return await a.achat()

        assert await asyncio.gather(a.achat(give_up_on_b), b.achat(b_calls_a)) == ["a went on", "a"]

    _run_async(main)


async def _limit_wait_for(turn):
    return await asyncio.wait_for(turn(), 0.2)


async def _limit_wait_for_task(turn):
    return await asyncio.wait_for(asyncio.create_task(turn()), 0.2)


async def _limit_wait_then_cancel(turn):
    """What agent.astart(timeout=) does."""
    task = asyncio.ensure_future(turn())
    done, _ = await asyncio.wait({task}, timeout=0.2)
    if not done:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        raise asyncio.TimeoutError
    return task.result()


async def _limit_call_later(turn):
    asyncio.get_running_loop().call_later(0.2, asyncio.current_task().cancel)
    try:
        return await turn()
    except asyncio.CancelledError:
        raise asyncio.TimeoutError


async def _limit_around_gather(turn):
    async def both():
        return await asyncio.gather(turn(), asyncio.sleep(0))

    return await asyncio.wait_for(both(), 0.2)


async def _limit_around_task_group(turn):
    if not hasattr(asyncio, "TaskGroup"):
        pytest.skip("asyncio.TaskGroup needs Python 3.11")

    async def group():
        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(turn())

    await asyncio.wait_for(group(), 0.2)


@pytest.mark.parametrize("limited", [
    _limit_wait_for, _limit_wait_for_task, _limit_wait_then_cancel,
    _limit_call_later, _limit_around_gather, _limit_around_task_group,
])
@pytest.mark.parametrize("a_first", [True, False], ids=["limited-turn-waits-first", "limited-turn-waits-last"])
def test_a_time_limit_around_the_whole_turn_never_closes_a_cycle(limited, a_first):
    """a's turn runs out of time, so b gets its answer: refusing either call would be wrong."""
    async def main():
        a, b, a_busy, b_busy = Bot("a"), Bot("b"), asyncio.Event(), asyncio.Event()

        async def a_calls_b():
            a_busy.set()
            await b_busy.wait()
            await asyncio.sleep(0 if a_first else 0.02)
            return await b.achat()

        async def b_calls_a():
            b_busy.set()
            await a_busy.wait()
            await asyncio.sleep(0.02 if a_first else 0)
            return await a.achat()

        async def a_turn():
            with pytest.raises((TimeoutError, asyncio.TimeoutError)):
                await limited(lambda: a.achat(a_calls_b))

        assert await asyncio.gather(a_turn(), b.achat(b_calls_a)) == [None, "a"]

    _run_async(main)


async def _bare_task(b):
    _left.append(asyncio.create_task(b.achat()))


async def _spawned_sub_agent(b):
    b.astart = lambda task: b.achat()
    await AgentTeam(agents=[_tool_agent(None, None)]).aspawn_sub_agent(b, "task")


async def _bus_subscriber(b):
    spawn_background(b.achat())


async def _step_observer(b):
    _invoke_observer(lambda _: b.achat(), None)


async def _async_background_job(b):
    await BackgroundRunner().submit(b.achat)


@pytest.mark.parametrize(
    "start_task", [_bare_task, _spawned_sub_agent, _bus_subscriber, _step_observer, _async_background_job],
)
def test_a_task_nobody_awaits_does_not_block_the_turn_that_started_it(start_task):
    async def main():
        a, b, task_waits = Bot("a"), Bot("b"), asyncio.Event()

        async def b_calls_a():
            await task_waits.wait()
            return await a.achat()

        async def start_then_go_on():
            await asyncio.sleep(0)  # b's turn begins
            await start_task(b)
            await _settle()
            task_waits.set()
            await _settle()
            return "a went on"

        assert await asyncio.gather(a.achat(start_then_go_on), b.achat(b_calls_a)) == ["a went on", "a"]
        await _settle()

    _run_async(main)
    _left.clear()


# --- clean-up ---------------------------------------------------------------


def test_the_agent_is_usable_after_refused_failed_cancelled_and_dropped_turns():
    a, b = Bot("a"), Bot("b")

    with pytest.raises(ZeroDivisionError):
        a.chat(lambda: b.chat(lambda: 1 / 0))

    stream = a.stream(b.chat, None)
    assert next(stream) == "b"
    del stream  # never finished
    gc.collect()

    async def main():
        """A caught cancellation leaves no wait behind that a later call could trip over."""
        waiting, go_on = asyncio.Event(), asyncio.Event()

        async def give_up_on_b():
            waiting.set()
            try:
                await b.achat()
            except asyncio.CancelledError:
                go_on.set()
                await _settle()
            return "a went on"

        async def b_calls_a():
            await go_on.wait()
            return await a.achat()

        b_turn = asyncio.create_task(b.achat(b_calls_a))
        await asyncio.sleep(0)
        a_turn = asyncio.create_task(a.achat(give_up_on_b))
        await waiting.wait()
        await _settle()
        a_turn.cancel()
        assert await asyncio.gather(a_turn, b_turn) == ["a went on", "a"]

    _run_async(main)
    assert _start(lambda: a.chat(b.chat), lambda: b.chat())() == ["b", "b"]


def test_a_stream_collected_while_the_graph_is_locked_cannot_deadlock(monkeypatch):
    """A collection can start anywhere, also while this or another thread holds the guard."""
    a, b, held, release = Bot("a"), Bot("b"), threading.Event(), threading.Event()

    def dropped():
        try:
            yield
        finally:
            a.chat(b.chat)

    def hold_guard():
        with turn_lock._graph_guard:
            held.set()
            release.wait(3 * LIMIT)

    def collect():
        generator = dropped()
        next(generator)
        del generator
        return "collected"

    with turn_lock._graph_guard:
        assert collect() == "collected"  # same thread
    holder = _start(hold_guard)
    assert held.wait(LIMIT)
    try:
        assert _start(collect)() == ["collected"]  # another thread, while the guard stays held
    finally:
        release.set()
        holder()


def test_the_error_follows_the_sdk_conventions():
    from praisonaiagents.errors import PraisonAIError

    error = turn_lock.AgentTurnDeadlockError("boom")
    assert isinstance(error, RuntimeError) and isinstance(error, PraisonAIError)
    assert not error.is_retryable  # it cannot succeed until the caller's own turn ends
    assert str(pickle.loads(pickle.dumps(error))) == "boom"


@pytest.mark.parametrize("kind", ["partial", "nested_partial", "args"])
def test_a_deadline_held_by_another_callable_counts_as_a_time_limit(kind):
    class Cancel:
        def __init__(self, task):
            self.args = (task,)

        def __call__(self):
            self.args[0].cancel()

    async def main():
        task, loop = asyncio.current_task(), asyncio.get_running_loop()
        call = {
            "partial": functools.partial(task.cancel, "deadline"),
            "nested_partial": functools.partial(functools.partial(task.cancel), "deadline"),
            "args": Cancel(task),
        }[kind]
        assert not turn_lock._has_time_limit(task, loop._scheduled)
        timer = loop.call_later(10, call)
        try:
            assert turn_lock._has_time_limit(task, loop._scheduled)
        finally:
            timer.cancel()
        assert not turn_lock._has_time_limit(task, loop._scheduled)  # a cancelled timer is no limit

    asyncio.run(main())


@pytest.mark.parametrize("how", ["asked_for", "due_now"])
def test_a_cancel_that_is_on_its_way_never_closes_a_cycle(how):
    """The cancel ends a's wait for b, so refusing the call would hide it."""
    async def main():
        a, b, a_busy = Bot("a"), Bot("b"), asyncio.Event()

        async def a_calls_b():
            a_busy.set()
            await _settle()  # b waits for a
            cancel = asyncio.current_task().cancel
            cancel() if how == "asked_for" else asyncio.get_running_loop().call_soon(cancel)
            return await b.achat()

        async def b_calls_a():
            await a_busy.wait()
            return await a.achat()

        a_turn, b_turn = asyncio.create_task(a.achat(a_calls_b)), asyncio.create_task(b.achat(b_calls_a))
        results = await asyncio.gather(a_turn, b_turn, return_exceptions=True)
        assert isinstance(results[0], asyncio.CancelledError) and results[1] == "a"

    _run_async(main)


@pytest.mark.parametrize("yields", range(4))
def test_a_limit_that_is_running_out_never_closes_a_cycle(yields):
    """astart(timeout=) uses asyncio.wait: its timer fires before the turn is cancelled."""
    async def main():
        a, b, a_busy, a_calls = Bot("a"), Bot("b"), asyncio.Event(), asyncio.Event()

        async def a_calls_b():
            a_busy.set()
            await _settle()
            time.sleep(0.25)  # sync work that crosses the limit of 0.2 s
            for _ in range(yields):
                await asyncio.sleep(0)
            a_calls.set()
            return await b.achat()

        async def b_calls_a():
            await a_busy.wait()
            await a_calls.wait()
            return await a.achat()

        b_turn = asyncio.create_task(b.achat(b_calls_a))
        with pytest.raises(asyncio.TimeoutError):
            await _limit_wait_then_cancel(lambda: a.achat(a_calls_b))
        a_calls.set()  # a may have been cancelled before it called b
        assert await b_turn == "a"

    _run_async(main)


def test_an_agent_is_free_again_once_its_abandoned_turn_is_collected():
    async def main():
        a = Bot("a")

        async def never_ends():
            await asyncio.get_running_loop().create_future()

        asyncio.create_task(a.achat(never_ends))  # nobody holds the task or the future
        await _settle()
        gc.collect()
        assert await a.achat() == "a"

    _run_async(main)


def test_a_finished_sibling_in_the_same_gather_does_not_hide_a_cycle():
    async def main():
        a, b, both = Bot("a"), Bot("b"), asyncio.Event()

        async def a_calls_b():
            await both.wait()
            return await b.achat()  # the sibling's done callback is still queued

        async def b_calls_a():
            await asyncio.sleep(0)
            await both.wait()
            await _settle()
            return await a.achat()

        async def sibling():
            await _settle()
            both.set()

        with pytest.raises(turn_lock.AgentTurnDeadlockError):
            await asyncio.wait_for(asyncio.gather(sibling(), a.achat(a_calls_b), b.achat(b_calls_a)), None)

    _run_async(main)


def test_a_timer_holding_an_object_that_raises_does_not_break_nested_turns():
    class Hostile:
        def __getattr__(self, name):
            raise RuntimeError(name)

    async def main():
        outer, inner, hostile = Bot("outer"), Bot("inner"), Hostile()
        timer = asyncio.get_running_loop().call_later(10, lambda: hostile)
        try:
            assert await outer.achat(inner.achat) == "inner"
        finally:
            timer.cancel()

    asyncio.run(main())


def test_the_wait_is_over_before_the_lock_is_free():
    """Otherwise the next holder of the lock could be refused a call to the waiter."""
    seen = []

    class Lock:
        def __enter__(self):
            pass

        def __exit__(self, *_):
            seen.append(outer_turn[0].wants)

    outer, inner, outer_turn = Bot("outer"), Bot("inner"), []
    object.__setattr__(inner, "_turn_lock", Lock())

    def call():
        outer_turn.append(turn_lock._turn.get())
        return inner.chat()

    outer.chat(call)
    assert seen == [None]


def test_an_unrelated_callable_timer_does_not_break_nested_turns():
    class Callback:
        args = None

        def __call__(self):
            pass

    async def main():
        outer, inner = Bot("outer"), Bot("inner")
        timer = asyncio.get_running_loop().call_later(10, Callback())
        try:
            assert await outer.achat(inner.achat) == "inner"
        finally:
            timer.cancel()

    asyncio.run(main())


def test_a_worker_that_a_stream_step_left_behind_is_not_a_wait_of_the_stream():
    """The wait for the worker was interrupted, so the stream can go on and end while b waits for it."""
    a, b, b_busy, b_calls = Bot("a"), Bot("b"), threading.Event(), threading.Event()
    left = []

    def leave_a_worker():
        work = turn_lock.awaited(b.chat)
        context = contextvars.copy_context()
        left.append(_start(lambda: context.run(work)))
        return "left"

    def b_calls_a():
        b_busy.set()
        assert b_calls.wait(LIMIT)
        return a.chat()

    b_turn = _start(lambda: b.chat(b_calls_a))
    assert b_busy.wait(LIMIT)
    stream = a.stream(leave_a_worker, None)
    assert next(stream) == "left"
    _pause()  # the worker waits for b
    b_calls.set()
    _pause()  # b waits for a
    assert list(stream) == ["a"]
    assert b_turn() == ["a"]
    assert left[0]() == ["b"]


def test_a_stream_is_one_turn_and_looks_for_a_cycle_only_inside_another(monkeypatch):
    """Both cost more than the rest of a chunk, so they must not run for every one."""
    a, b, calls = Bot("a"), Bot("b"), []
    for name in ("_Turn", "_blocked_turn"):
        original = getattr(turn_lock, name)
        monkeypatch.setattr(turn_lock, name, lambda *args, name=name, f=original: calls.append(name) or f(*args))
    assert len(list(a.stream(*[None] * 10))) == 10
    assert calls == ["_Turn", "_blocked_turn"]
    calls.clear()
    b.chat(lambda: list(a.stream(None, None)))
    assert calls.count("_blocked_turn") > 3  # for b, for a, and for each step of a


@pytest.mark.parametrize("ends", ["after the stream", "inside a later step"])
def test_a_worker_that_starts_after_its_stream_step_is_not_a_wait_of_the_stream(ends):
    """The step ended before a busy pool started its worker, so the stream does not wait for it."""
    a, b = Bot("a"), Bot("b")
    b_busy, b_calls, started, end = (threading.Event() for _ in range(4))
    left = []

    def worker():
        started.set()
        assert end.wait(LIMIT)

    def leave_a_worker():
        left.append((contextvars.copy_context(), turn_lock.awaited(b.chat if ends == "after the stream" else worker)))
        return "left"

    def b_calls_a():
        b_busy.set()
        assert b_calls.wait(LIMIT)
        return a.chat()

    def refused():
        end.set()
        done()
        b_calls.set()
        _until_waits(b, a)  # so a must not wait for b
        with pytest.raises(turn_lock.AgentTurnDeadlockError):
            b.chat()
        return "refused"

    b_turn = _start(lambda: b.chat(b_calls_a))
    assert b_busy.wait(LIMIT)
    stream = a.stream(leave_a_worker, None if ends == "after the stream" else refused)
    # In its own context: the stream may end on another thread.
    assert contextvars.copy_context().run(next, stream) == "left"
    context, work = left[0]
    done = _start(lambda: context.run(work))
    if ends == "after the stream":
        _pause()  # the worker waits for b
        b_calls.set()
        _pause()  # b waits for a
        assert list(stream) == ["a"]
        assert done() == ["b"]
    else:
        assert started.wait(LIMIT)
        rest = _start(lambda: list(stream))  # on a thread: it hung here
        assert rest() == [["refused"]]
    assert b_turn() == ["a"]


def test_a_stream_whose_cleanup_raises_frees_its_agent():
    class Broken(Bot):
        @turn_lock.serial_stream_turn
        def stream(self):
            try:
                yield 1
            finally:
                raise ValueError("cleanup")

    a = Broken("a")
    stream = a.stream()
    next(stream)
    with pytest.raises(ValueError, match="cleanup"):
        stream.close()
    assert not turn_lock._held.get().get(id(a))
    assert _start(a.chat)() == ["a"]


def test_a_stream_that_ends_on_another_thread_leaves_no_mark_where_it_began():
    """The first thread then ran a turn of the same agent without its lock."""
    a, inside, end, log = Bot("a"), threading.Event(), threading.Event(), []
    lock, waits = turn_lock._thread_lock(a), threading.Event()

    class Watched:
        acquire, release, __exit__ = lock.acquire, lock.release, lock.__exit__

        def __enter__(self):
            if lock.locked():
                waits.set()
            return lock.__enter__()

    a._turn_lock = Watched()
    stream = a.stream(None, None)
    began_in = contextvars.copy_context()
    began_in.run(next, stream)
    _start(lambda: list(stream))()  # ends in another context

    def busy():
        inside.set()
        assert end.wait(LIMIT)
        log.append("other ends")

    other = _start(lambda: a.chat(busy))
    assert inside.wait(LIMIT)
    second = _start(lambda: began_in.run(a.chat, lambda: log.append("second begins")))
    assert waits.wait(LIMIT)  # the second turn waits for its lock
    end.set()
    other(), second()
    assert log == ["other ends", "second begins"]


def test_a_stream_closed_inside_another_turn_is_a_wait_of_that_turn():
    """Its cleanup calls c, c waits for b, and b waits for the cleanup: refuse, do not hang."""
    a, b, c = Bot("a"), Bot("b"), Bot("c")
    c_busy, c_calls = threading.Event(), threading.Event()

    class Cleans(Bot):
        @turn_lock.serial_stream_turn
        def stream(self):
            try:
                yield 1
            finally:
                c_calls.set()
                _until_waits(c, b)
                with pytest.raises(turn_lock.AgentTurnDeadlockError):
                    c.chat()

    def c_calls_b():
        c_busy.set()
        assert c_calls.wait(LIMIT)
        return b.chat()

    stream = Cleans("a").stream()
    next(stream)
    c_turn = _start(lambda: c.chat(c_calls_b))
    assert c_busy.wait(LIMIT)
    _start(lambda: b.chat(stream.close))()
    assert c_turn() == ["b"]


def test_a_streams_cleanup_can_call_its_own_agent_in_another_context():
    class Cleans(Bot):
        @turn_lock.serial_stream_turn
        def stream(self):
            try:
                yield 1
            finally:
                said.append(self.chat())

    said, stream = [], Cleans("a").stream()
    contextvars.copy_context().run(next, stream)
    stream.close()
    assert said == ["a"]


def test_closing_an_older_stream_keeps_the_mark_of_the_running_turn():
    """The turn then waited for itself at its next nested call."""
    a = Bot("a")
    stream = a.stream(None, None)
    contextvars.copy_context().run(next, stream)

    async def tool():
        stream.close()
        return await a.achat()

    assert _run_async(lambda: a.achat(tool)) == "a"


def test_a_stream_closed_as_a_turn_starts_to_wait_leaves_that_wait_known():
    """The garbage collector can close it there."""
    a, b, old = Bot("a"), Bot("b"), Bot("old")
    stream = old.stream(None, None)
    next(stream)

    def waits_for_b():
        with turn_lock._waiting(b, turn_lock._thread_lock(b)) as turn:
            stream.close()
            return turn.wants is b._turn_lock

    assert a.chat(waits_for_b)


def test_timer_with_unhashable_task_attr_does_not_raise():
    """A timer callback object whose _task attribute is unhashable must not raise TypeError."""
    class Holder:
        _task = {}

        def __call__(self):
            pass

    async def main():
        loop, task = asyncio.get_running_loop(), asyncio.current_task()
        outer, inner = Bot("outer"), Bot("inner")
        timer = loop.call_later(10, Holder())
        try:
            assert not turn_lock._has_time_limit(task, loop._scheduled)
            assert await outer.achat(inner.achat) == "inner"
        finally:
            timer.cancel()

    asyncio.run(main())


def test_bound_method_timer_capturing_task_in_closure_counts_as_time_limit():
    """A bound method timer whose closure captures ``task`` must be detected by _has_time_limit."""
    async def main():
        loop, task = asyncio.get_running_loop(), asyncio.current_task()

        class Canceller:
            def cancel_later(self):
                task.cancel()

        assert not turn_lock._has_time_limit(task, loop._scheduled)
        timer = loop.call_later(10, Canceller().cancel_later)
        try:
            assert turn_lock._has_time_limit(task, loop._scheduled)
        finally:
            timer.cancel()
        assert not turn_lock._has_time_limit(task, loop._scheduled)

    asyncio.run(main())


def test_caught_timeout_abandoned_sync_worker_does_not_corrupt_turn_or_raise_deadlock():
    """A timed-out awaited() worker left behind after catching TimeoutError must not hijack turn.place or trigger false deadlock."""
    a, b = Bot("a"), Bot("b")
    b_busy, worker_started, timed_out, worker_at_b, worker_done = (threading.Event() for _ in range(5))
    place_ok, worker_outcome = [], []

    def worker():
        worker_started.set()
        try:
            assert timed_out.wait(LIMIT)
            _until_waits(b, a)
            worker_at_b.set()
            worker_outcome.append(b.chat())
        except Exception as e:
            worker_outcome.append(e)
        finally:
            worker_done.set()

    def b_calls_a():
        b_busy.set()
        assert timed_out.wait(LIMIT)
        return a.chat()

    def a_runs_timed_worker():
        assert b_busy.wait(LIMIT)

        async def coro():
            loop = asyncio.get_running_loop()

            async def run_in_thread():
                return await loop.run_in_executor(
                    pool, contextvars.copy_context().run, turn_lock.awaited(worker),
                )

            with pytest.raises((TimeoutError, asyncio.TimeoutError)):
                await asyncio.wait_for(run_in_thread(), timeout=0.05)
            assert worker_started.wait(LIMIT)
            place_ok.append(turn_lock._turn.get().place is asyncio.current_task())
            timed_out.set()
            assert worker_at_b.wait(LIMIT)
            await asyncio.sleep(0.05)
            place_ok.append(turn_lock._turn.get().place is asyncio.current_task())
            return "a went on"

        return run_coroutine_from_any_context(coro(), None)

    with ThreadPoolExecutor(1) as pool:
        assert _start(lambda: a.chat(a_runs_timed_worker), lambda: b.chat(b_calls_a))() == ["a went on", "a"]
        assert worker_done.wait(LIMIT)
    assert place_ok == [True, True]
    assert worker_outcome == ["b"]


def test_has_time_limit_detects_matching_timer_among_many_unrelated_timers():
    async def main():
        loop, task = asyncio.get_running_loop(), asyncio.current_task()
        unrelated = [loop.call_later(60, lambda x=i: x) for i in range(1000)]
        try:
            assert not turn_lock._has_time_limit(task, loop._scheduled)
            target = loop.call_later(60, task.cancel)
            try:
                assert turn_lock._has_time_limit(task, loop._scheduled)
            finally:
                target.cancel()
        finally:
            for tm in unrelated:
                tm.cancel()

    asyncio.run(main())
