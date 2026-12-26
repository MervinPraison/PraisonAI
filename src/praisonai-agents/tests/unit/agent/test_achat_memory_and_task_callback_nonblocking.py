"""Regression tests for non-blocking memory reads in achat() and Task.execute_callback()."""

import asyncio
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from praisonaiagents import Agent, Task
from praisonaiagents.main import TaskOutput


async def _run_with_loop_monitor(coro):
    """Run ``coro`` alongside a 10 ms ticker and return (result, max_tick_gap_s)."""
    stop = asyncio.Event()
    max_gap = 0.0

    async def monitor():
        nonlocal max_gap
        last = time.perf_counter()
        while not stop.is_set():
            await asyncio.sleep(0.01)
            now = time.perf_counter()
            gap = now - last
            if gap > max_gap:
                max_gap = gap
            last = now

    monitor_task = asyncio.create_task(monitor())
    try:
        result = await coro
    finally:
        stop.set()
        await monitor_task
    return result, max_gap


class _SlowMemory:
    def __init__(self, delay: float = 0.15):
        self.delay = delay
        self.threads = {}

    def get_context(self, query=None):
        self.threads["get_context"] = threading.get_ident()
        time.sleep(self.delay)
        return "remembered fact"

    def store_long_term(self, *args, **kwargs):
        pass

    def build_context_for_task(self, task_descr, max_items=5, **kwargs):
        self.threads["build_context_for_task"] = threading.get_ident()
        time.sleep(self.delay)
        return "remembered fact"

    def calculate_quality_metrics(self, raw, expected_output, llm=None):
        self.threads["calculate_quality_metrics"] = threading.get_ident()
        time.sleep(self.delay)
        return {"accuracy": 0.9}

    def finalize_task_output(self, **kwargs):
        self.threads["finalize_task_output"] = threading.get_ident()
        time.sleep(self.delay)

    def store_quality(self, **kwargs):
        self.threads["store_quality"] = threading.get_ident()
        time.sleep(self.delay)

    def build_cache_optimized_context(self, task_descr, max_items=5, include_cache_boundary=False):
        self.threads["build_cache_optimized_context"] = threading.get_ident()
        time.sleep(self.delay)
        return {"stable_prefix": "cached context"}


@pytest.mark.asyncio
@pytest.mark.parametrize("custom_backend", [False, True])
async def test_achat_with_memory_does_not_block_event_loop(monkeypatch, tmp_path, custom_backend):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(Agent, "_default_model", "gpt-4o-mini")
    monkeypatch.setattr(Agent, "_default_model_checked", True)

    agent = Agent(name="mem-agent", instructions="Answer concisely.", output="silent")
    agent._using_custom_llm = custom_backend
    memory = _SlowMemory(delay=0.15)
    agent._memory_instance = memory
    monkeypatch.setattr(agent, "_model_supports_prompt_caching", lambda: False)

    if custom_backend:
        complete = AsyncMock(return_value="Done.")
        monkeypatch.setattr(agent, "_custom_llm_get_response_async", complete)
    else:
        complete = AsyncMock(
            return_value=SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="Done.", reasoning_content=None))]
            )
        )
        monkeypatch.setattr(agent, "_achat_completion_with_retry", complete)

    loop_thread = threading.get_ident()
    reply, max_gap = await _run_with_loop_monitor(agent.achat("hello", stream=False))

    assert reply == "Done."
    assert "get_context" in memory.threads
    assert memory.threads["get_context"] != loop_thread
    assert max_gap < 0.08


@pytest.mark.asyncio
@pytest.mark.parametrize("custom_backend", [False, True])
async def test_achat_without_memory_runs_inline(monkeypatch, tmp_path, custom_backend):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(Agent, "_default_model", "gpt-4o-mini")
    monkeypatch.setattr(Agent, "_default_model_checked", True)

    agent = Agent(name="plain-agent", instructions="Answer concisely.", output="silent")
    agent._using_custom_llm = custom_backend
    agent._memory_instance = None

    observed_threads = []
    orig_build = agent._build_system_prompt

    def tracked_build(*args, **kwargs):
        observed_threads.append(threading.get_ident())
        return orig_build(*args, **kwargs)

    monkeypatch.setattr(agent, "_build_system_prompt", tracked_build)

    if custom_backend:
        complete = AsyncMock(return_value="Done.")
        monkeypatch.setattr(agent, "_custom_llm_get_response_async", complete)
    else:
        complete = AsyncMock(
            return_value=SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="Done.", reasoning_content=None))]
            )
        )
        monkeypatch.setattr(agent, "_achat_completion_with_retry", complete)

    loop_thread = threading.get_ident()
    assert await agent.achat("hello", stream=False) == "Done."
    assert observed_threads and all(tid == loop_thread for tid in observed_threads)


@pytest.mark.asyncio
async def test_task_execute_callback_quality_check_does_not_block_event_loop(monkeypatch):
    memory = _SlowMemory(delay=0.05)
    task = Task(
        description="Summarise report",
        expected_output="Short summary",
        quality_check=True,
        next_tasks=["follow-up"],
    )
    task.memory = memory
    monkeypatch.setattr(task, "_verify_memory_ready", lambda: True)
    output = TaskOutput(description=task.description, raw="Summary text", agent="Agent")

    loop_thread = threading.get_ident()
    _, max_gap = await _run_with_loop_monitor(task.execute_callback(output))

    expected_methods = {
        "calculate_quality_metrics",
        "finalize_task_output",
        "store_quality",
        "build_cache_optimized_context",
    }
    assert expected_methods.issubset(memory.threads.keys())
    for name in expected_methods:
        assert memory.threads[name] != loop_thread, f"{name} ran on event loop thread"
    assert max_gap < 0.08


@pytest.mark.asyncio
async def test_task_execute_callback_sync_callback_does_not_block_event_loop():
    seen = []

    def slow_sync_callback(task_output):
        seen.append((threading.get_ident(), task_output.raw))
        time.sleep(0.15)

    task = Task(
        description="Run sync callback",
        expected_output="Done",
        callback=slow_sync_callback,
    )
    output = TaskOutput(description=task.description, raw="Result", agent="Agent")

    loop_thread = threading.get_ident()
    _, max_gap = await _run_with_loop_monitor(task.execute_callback(output))

    assert len(seen) == 1
    assert seen[0][0] != loop_thread
    assert seen[0][1] == "Result"
    assert max_gap < 0.08


@pytest.mark.asyncio
async def test_task_execute_callback_async_callback_runs_on_event_loop():
    seen = []

    async def async_callback(task_output):
        seen.append((threading.get_ident(), task_output.raw))
        await asyncio.sleep(0)

    task = Task(
        description="Run async callback",
        expected_output="Done",
        callback=async_callback,
    )
    output = TaskOutput(description=task.description, raw="AsyncResult", agent="Agent")

    loop_thread = threading.get_ident()
    await task.execute_callback(output)

    assert len(seen) == 1
    assert seen[0][0] == loop_thread
    assert seen[0][1] == "AsyncResult"
