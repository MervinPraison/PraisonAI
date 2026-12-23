"""Sync tools of async agents run on the loop's own tool pool, not asyncio's
default executor (cpu + 4 threads shared with every ``asyncio.to_thread``)."""
import asyncio
import contextvars
import gc
import multiprocessing
import os
import threading
import time

import pytest

from praisonaiagents import Agent
from praisonaiagents.agent import tool_execution
from praisonaiagents.hooks import HookRegistry


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    """No developer configuration in, no files in the checkout out."""
    from praisonaiagents import paths
    from praisonaiagents.config.loader import clear_config_cache

    for name in [n for n in os.environ if n.startswith("PRAISONAI_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.chdir(tmp_path)
    paths._clear_cache()
    clear_config_cache()
    yield
    monkeypatch.undo()
    paths._clear_cache()
    clear_config_cache()


def _agent(name, tool):
    return Agent(name=name, instructions="x", tools=[tool], llm="gpt-4o-mini", hooks=HookRegistry())


async def _one_worker_default_executor():
    """Make starvation of the default executor certain on any machine."""
    from concurrent.futures import ThreadPoolExecutor
    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(1))


def test_many_agents_run_sync_tools_at_once_and_leave_to_thread_free():
    count = 40
    together = threading.Barrier(count + 1)

    def wait_for_all(n: int = 0) -> str:
        """Returns only when every call is running at the same time."""
        together.wait(20)
        return "ok"

    async def main():
        await _one_worker_default_executor()
        calls = [asyncio.create_task(_agent(f"a{i}", wait_for_all).execute_tool_async("wait_for_all", {}))
                 for i in range(count)]
        while together.n_waiting < count:
            await asyncio.sleep(0.01)
        # Every tool is blocked, yet unrelated to_thread work still runs.
        assert await asyncio.wait_for(asyncio.to_thread(lambda: 42), 5) == 42
        together.wait(20)
        return await asyncio.gather(*calls)

    assert asyncio.run(asyncio.wait_for(main(), 30)) == ["ok"] * count


def test_hooked_tools_that_run_hooked_tools_do_not_deadlock(monkeypatch):
    """Every outer chain waits for an inner one: they must not share a pool."""
    from praisonaiagents.hooks import before_tool

    monkeypatch.setattr(tool_execution, "_LOOP_TOOL_POOL_MAX_WORKERS", 2)

    @before_tool
    def passthrough(request):
        return request

    def agent(name, tool):
        return Agent(name=name, instructions="x", tools=[tool], llm="gpt-4o-mini", hooks=[passthrough])

    def quick() -> str:
        """quick"""
        return "ok"

    inner = agent("inner", quick)

    async def middle() -> str:
        """middle"""
        return await inner.execute_tool_async("quick", {})

    mid = agent("mid", middle)

    async def outer() -> str:
        """outer"""
        return await mid.execute_tool_async("middle", {})

    async def main():
        calls = [asyncio.create_task(agent(f"o{i}", outer).execute_tool_async("outer", {})) for i in range(6)]
        _, stuck = await asyncio.wait(calls, timeout=10)
        for call in stuck:
            call.cancel()
        assert not stuck, f"{len(stuck)} of {len(calls)} nested hooked calls never finished"
        return [call.result() for call in calls]

    # the loop guard may append a note: the inner agents are called six times
    assert [str(r)[:2] for r in asyncio.run(main())] == ["ok"] * 6


def test_tool_hooks_do_not_deadlock_when_the_default_executor_is_small():
    """A hook chain holds a thread while its tool runs, and the tool's policy
    check needs the default executor: they must not share one."""
    from praisonaiagents.hooks import before_tool

    @before_tool
    def passthrough(request):
        return request

    def quick(n: int = 0) -> str:
        """quick"""
        return "ok"

    async def main():
        await _one_worker_default_executor()
        agents = [Agent(name=f"h{i}", instructions="x", tools=[quick], llm="gpt-4o-mini", hooks=[passthrough])
                  for i in range(12)]
        calls = [asyncio.create_task(a.execute_tool_async("quick", {})) for a in agents]
        _, stuck = await asyncio.wait(calls, timeout=10)
        for call in stuck:
            call.cancel()
        assert not stuck, f"{len(stuck)} of {len(calls)} hooked calls never finished"
        return [call.result() for call in calls]

    assert asyncio.run(main()) == ["ok"] * 12


def test_threads_are_bounded_and_extra_calls_wait_instead_of_failing(monkeypatch):
    monkeypatch.setattr(tool_execution, "_LOOP_TOOL_POOL_MAX_WORKERS", 4)
    names = set()

    def slow(n: int = 0) -> str:
        """slow"""
        names.add(threading.current_thread().name)
        time.sleep(0.01)
        return "ok"

    async def main():
        return await asyncio.gather(
            *(_agent(f"a{i}", slow).execute_tool_async("slow", {}) for i in range(30)))

    assert asyncio.run(main()) == ["ok"] * 30
    assert 1 <= len(names) <= 4


def test_a_tool_can_run_a_sub_agent_when_the_pool_is_full(monkeypatch):
    monkeypatch.setattr(tool_execution, "_LOOP_TOOL_POOL_MAX_WORKERS", 1)

    def inner(n: int = 0) -> str:
        """inner"""
        return "inner"

    def outer(n: int = 0) -> str:
        """outer"""
        return asyncio.run(asyncio.wait_for(_agent("in", inner).execute_tool_async("inner", {}), 10))

    assert asyncio.run(_agent("out", outer).execute_tool_async("outer", {})) == "inner"


def test_context_variables_reach_the_tool():
    var = contextvars.ContextVar("var", default="unset")

    def read(n: int = 0) -> str:
        """read"""
        return var.get()

    async def main():
        var.set("mine")
        return await _agent("c", read).execute_tool_async("read", {})

    assert asyncio.run(main()) == "mine"


def test_cancelling_drops_a_queued_call(monkeypatch):
    monkeypatch.setattr(tool_execution, "_LOOP_TOOL_POOL_MAX_WORKERS", 1)
    release, started, ran = threading.Event(), threading.Event(), []

    def hold(n: int = 0) -> str:
        """hold"""
        started.set()
        release.wait(20)
        return "held"

    def queued(n: int = 0) -> str:
        """queued"""
        ran.append(1)
        return "ran"

    async def main():
        first = asyncio.create_task(_agent("h", hold).execute_tool_async("hold", {}))
        while not started.is_set():
            await asyncio.sleep(0.01)
        second = asyncio.create_task(_agent("q", queued).execute_tool_async("queued", {}))
        # The only worker is busy, so a submitted call must show up in the queue.
        pool = tool_execution._loop_tool_pool()
        deadline = time.monotonic() + 20
        while pool._work_queue.qsize() == 0:
            assert time.monotonic() < deadline, "the second call was never queued"
            await asyncio.sleep(0.01)
        second.cancel()
        with pytest.raises(asyncio.CancelledError):
            await second
        release.set()
        # One worker takes work in order: once this no-op is done, the
        # cancelled call has had its turn.
        await asyncio.get_running_loop().run_in_executor(pool, lambda: None)
        return await first

    try:
        assert asyncio.run(main()) == "held"
    finally:
        release.set()
    assert ran == []


def _threads_gone(threads, timeout=20):
    deadline = time.monotonic() + timeout
    for thread in threads:
        thread.join(max(0, deadline - time.monotonic()))
    return not any(thread.is_alive() for thread in threads)


def _recorder(threads, then=lambda: None):
    def quick(n: int = 0) -> str:
        """quick"""
        threads.add(threading.current_thread())
        then()
        return "ok"
    return quick


@pytest.fixture
def no_gc():
    """Clean-up must not depend on the garbage collector."""
    gc.collect()
    gc.disable()
    yield
    gc.enable()


def test_closing_a_loop_frees_its_threads_and_no_other_loops(no_gc):
    closed_threads, live_threads = set(), set()
    closed, live = asyncio.new_event_loop(), asyncio.new_event_loop()
    try:
        live_agent = _agent("live", _recorder(live_threads))
        assert closed.run_until_complete(
            _agent("closed", _recorder(closed_threads)).execute_tool_async("quick", {})) == "ok"
        assert live.run_until_complete(live_agent.execute_tool_async("quick", {"n": 1})) == "ok"
        assert all(t.is_alive() for t in closed_threads)

        closed.close()  # still referenced, and no other pool is made or looked up
        assert _threads_gone(closed_threads)
        assert all(t.is_alive() for t in live_threads)
        assert live.run_until_complete(live_agent.execute_tool_async("quick", {"n": 2})) == "ok"
    finally:
        closed.close()
        live.close()
    assert _threads_gone(live_threads)


def test_closing_a_loop_frees_the_hook_threads_too(no_gc):
    from praisonaiagents.hooks import before_tool
    threads = set()

    @before_tool
    def note(request):
        threads.add(threading.current_thread())
        return request

    loop = asyncio.new_event_loop()
    try:
        agent = Agent(name="h", instructions="x", tools=[_recorder(threads)], llm="gpt-4o-mini", hooks=[note])
        assert loop.run_until_complete(agent.execute_tool_async("quick", {})) == "ok"
    finally:
        loop.close()
    assert {t.name.rsplit("_", 1)[0] for t in threads} == {"praisonai-tool", "praisonai-hook"}
    assert _threads_gone(threads)


def test_a_tool_still_running_when_its_loop_closes_finishes():
    threads, started, release, finished = set(), threading.Event(), threading.Event(), threading.Event()

    def hold():
        started.set()
        release.wait(20)
        finished.set()

    loop = asyncio.new_event_loop()
    try:
        async def start():
            task = asyncio.create_task(_agent("s", _recorder(threads, hold)).execute_tool_async("quick", {}))
            while not started.is_set():
                await asyncio.sleep(0.01)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        loop.run_until_complete(asyncio.wait_for(start(), 20))
        loop.close()
        assert not finished.is_set()
        release.set()
        assert finished.wait(20)
        assert _threads_gone(threads)
    finally:
        release.set()
        loop.close()


def test_an_open_loop_keeps_its_pool_after_the_daily_timer_fires(monkeypatch):
    """The timer that watches for the close renews itself."""
    async def main():
        loop, real, calls = asyncio.get_running_loop(), asyncio.get_running_loop().call_later, []

        def soon(delay, callback, *args, **kwargs):
            if callback is tool_execution._hold_while_open:
                calls.append(delay)
                delay = 0.001
            return real(delay, callback, *args, **kwargs)

        monkeypatch.setattr(loop, "call_later", soon)
        pool = tool_execution._loop_tool_pool()
        while len(calls) < 4:
            await asyncio.sleep(0.001)
        gc.collect()
        assert tool_execution._loop_tool_pool() is pool
        assert await loop.run_in_executor(pool, lambda: 42) == 42

    asyncio.run(asyncio.wait_for(main(), 20))


def test_repeated_loops_do_not_pile_up_threads(no_gc):
    threads = set()
    agent = _agent("r", _recorder(threads))
    for n in range(15):
        # startswith: the loop guard adds a warning after the third call.
        assert asyncio.run(agent.execute_tool_async("quick", {"n": n})).startswith("ok")
    assert len(threads) == 15
    assert _threads_gone(threads)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_a_forked_child_gets_a_working_pool():
    def quick(n: int = 0) -> str:
        """quick"""
        return "ok"

    agent = _agent("f", quick)
    ctx = multiprocessing.get_context("fork")
    results = ctx.SimpleQueue()

    async def main():
        assert await agent.execute_tool_async("quick", {"n": 1}) == "ok"
        # Fork while the parent has a pool and may hold its lock.
        with tool_execution._loop_tool_pools_lock:
            child = ctx.Process(
                target=lambda: results.put(asyncio.run(agent.execute_tool_async("quick", {"n": 2}))))
            child.start()
        child.join(20)
        if child.is_alive():
            child.kill()
        return child.exitcode

    assert asyncio.run(main()) == 0
    assert results.get() == "ok"
