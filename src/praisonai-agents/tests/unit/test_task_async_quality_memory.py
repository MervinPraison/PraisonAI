"""Thread-affinity regressions for quality evaluation and Task callbacks."""

import asyncio
import json
import threading
from types import SimpleNamespace

import pytest

from praisonaiagents import Task
from praisonaiagents.main import TaskOutput
from praisonaiagents.memory.memory import Memory


def _task_output():
    return TaskOutput(raw="answer", description="task", agent="tester")


@pytest.mark.asyncio
async def test_sync_callback_can_return_task_from_callers_loop():
    loop = asyncio.get_running_loop()
    expected_thread = threading.get_ident()
    received = []

    async def record(output, metadata):
        received.append((output, metadata["task_id"]))

    def callback(output, metadata):
        assert asyncio.get_running_loop() is loop
        assert threading.get_ident() == expected_thread
        return loop.create_task(record(output, metadata))

    task = Task(name="test", description="task", expected_output="answer", callback=callback)
    output = _task_output()
    await task.execute_callback(output)

    assert output.callback_error is None
    assert received == [(output, task.id)]


class _ThreadRecordingMemory:
    memory_adapter = object()

    def __init__(self):
        self.calls = []

    def store_long_term(self, **kwargs):
        pass

    def calculate_quality_metrics(self, output, expected_output, llm=None):
        self.calls.append(("calculate", threading.get_ident()))
        return {"accuracy": 0.9}

    def finalize_task_output(self, **kwargs):
        self.calls.append(("finalize", threading.get_ident()))

    def store_quality(self, **kwargs):
        self.calls.append(("store", threading.get_ident()))

    def build_cache_optimized_context(self, **kwargs):
        self.calls.append(("context", threading.get_ident()))
        return {"stable_prefix": "remembered"}


@pytest.mark.asyncio
async def test_custom_quality_memory_runs_on_callers_thread():
    expected_thread = threading.get_ident()
    memory = _ThreadRecordingMemory()
    task = Task(description="task", expected_output="answer", memory=memory, quality_check=True)
    task.next_tasks = ["next"]
    output = _task_output()
    await task.execute_callback(output)

    assert output.non_fatal_errors is None
    assert memory.calls == [
        ("calculate", expected_thread),
        ("finalize", expected_thread),
        ("store", expected_thread),
        ("context", expected_thread),
    ]


@pytest.mark.asyncio
async def test_builtin_quality_llm_request_runs_in_worker(monkeypatch):
    from praisonaiagents.llm import openai_client

    expected_thread = threading.get_ident()
    evaluation_threads = []
    quality = {"completeness": 0.9, "relevance": 0.9, "clarity": 0.9, "accuracy": 0.9}

    def completion(**kwargs):
        evaluation_threads.append(threading.get_ident())
        message = SimpleNamespace(content=json.dumps(quality))
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    monkeypatch.setattr(
        openai_client,
        "get_openai_client",
        lambda **kw: SimpleNamespace(create_completion=completion),
    )
    memory = _ThreadRecordingMemory()
    evaluator = object.__new__(Memory)
    evaluator.cfg = {}
    evaluator.memory_adapter = memory.memory_adapter
    evaluator.store_long_term = memory.store_long_term
    evaluator.finalize_task_output = memory.finalize_task_output
    evaluator.store_quality = memory.store_quality
    task = Task(description="task", expected_output="answer", memory=evaluator, quality_check=True)
    output = _task_output()
    await task.execute_callback(output)

    assert output.non_fatal_errors is None
    assert len(evaluation_threads) == 1
    assert evaluation_threads[0] != expected_thread
    assert memory.calls == [("finalize", expected_thread), ("store", expected_thread)]
