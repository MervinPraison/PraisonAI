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
        await asyncio.sleep(0.3)
        second.cancel()
        with pytest.raises(asyncio.CancelledError):
            await second
        release.set()
        return await first

    try:
        assert asyncio.run(main()) == "held"
    finally:
        release.set()
    assert ran == []


def _tool_threads():
    return [t for t in threading.enumerate() if t.name.startswith("praisonai-tool")]


def test_repeated_loops_do_not_pile_up_threads():
    def quick(n: int = 0) -> str:
        """quick"""
        return "ok"

    agent = _agent("r", quick)
    gc.collect()
    before = len(_tool_threads())
    gc.disable()  # the clean-up must not depend on the garbage collector
    try:
        for _ in range(15):
            assert asyncio.run(agent.execute_tool_async("quick", {"n": _})).startswith("ok")
        deadline = time.monotonic() + 5
        while len(_tool_threads()) > before + 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(_tool_threads()) <= before + 2
    finally:
        gc.enable()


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
