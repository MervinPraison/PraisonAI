import pytest


@pytest.mark.asyncio
async def test_execute_callback_skips_memory_error_when_quality_check_disabled():
    from praisonaiagents.task.task import Task
    from praisonaiagents.main import TaskOutput

    task = Task(description="Test task", quality_check=False)
    output = TaskOutput(description="Test", raw="ok", agent="tester")

    await task.execute_callback(output)

    assert task.non_fatal_errors == []
    assert output.non_fatal_errors is None


@pytest.mark.asyncio
async def test_execute_callback_exposes_callback_error_on_task_output():
    from praisonaiagents.task.task import Task
    from praisonaiagents.main import TaskOutput

    async def failing_callback(_output):
        raise RuntimeError("boom")

    task = Task(description="Test task", on_task_complete=failing_callback, quality_check=False)
    output = TaskOutput(description="Test", raw="ok", agent="tester")

    await task.execute_callback(output)

    assert output.callback_error == "boom"
    assert output.non_fatal_errors == ["callback: boom"]
    assert task.non_fatal_errors == ["callback: boom"]


@pytest.mark.asyncio
@pytest.mark.parametrize("raw", ["ok", ""])
async def test_execute_callback_stores_and_scores_only_an_answer_with_text(raw):
    """A guardrail may empty an answer: the callback still runs, memory gets nothing."""
    from unittest.mock import MagicMock
    from praisonaiagents.task.task import Task
    from praisonaiagents.main import TaskOutput

    seen = []
    task = Task(description="Test task", on_task_complete=seen.append, quality_check=True)
    task.memory = MagicMock()
    task.memory.calculate_quality_metrics.return_value = {"accuracy": 1.0}
    output = TaskOutput(description="Test", raw=raw, agent="tester")

    await task.execute_callback(output)

    assert seen == [output]
    assert task.non_fatal_errors == []
    assert task.memory.store_long_term.called == bool(raw)
    assert task.memory.calculate_quality_metrics.called == bool(raw)
    assert task.memory.store_quality.called == bool(raw)
