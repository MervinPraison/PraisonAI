"""A queued provider attempt has one streaming or non-streaming route."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

pytestmark = pytest.mark.asyncio


@pytest.fixture
def queue_worker(monkeypatch):
    import praisonaiagents
    from praisonai_code.cli.features import _approval_bridge
    from praisonai_code.cli.features.queue.worker import WorkerPool

    requests = SimpleNamespace(
        fail=AsyncMock(), complete=AsyncMock(), is_cancelled=Mock(return_value=False),
        clear_cancel_token=Mock(),
    )
    agent = SimpleNamespace(chat=Mock(return_value='another call'), stream=False)
    monkeypatch.setattr(praisonaiagents, 'Agent', lambda **kwargs: agent)
    monkeypatch.setattr(_approval_bridge, 'attach_file_permissions', lambda *args: None)
    return WorkerPool(requests, on_output=AsyncMock(), on_error=AsyncMock()), agent


@pytest.mark.parametrize('partial', [False, True])
async def test_failed_stream_is_reported_without_a_second_call(queue_worker, partial):
    from praisonai_code.cli.features.queue.models import QueuedRun

    worker, agent = queue_worker
    problem = RuntimeError('Synthetic stream failure')
    attempts = []

    async def stream(prompt):
        attempts.append(prompt)
        if partial:
            yield 'partial answer'
        raise problem

    agent.astream = stream
    run = QueuedRun(input_content='Hello')
    await worker._execute_run(run, worker_id=0)

    assert attempts == ['Hello']
    agent.chat.assert_not_called()
    worker.scheduler.complete.assert_not_awaited()
    worker.scheduler.fail.assert_awaited_once_with(run.run_id, str(problem))
    worker.on_error.assert_awaited_once_with(run.run_id, problem)
    if partial:
        worker.on_output.assert_awaited_once_with(run.run_id, 'partial answer')
    else:
        worker.on_output.assert_not_awaited()


async def test_unavailable_stream_uses_async_chat_once(queue_worker):
    from praisonai_code.cli.features.queue.models import QueuedRun

    worker, agent = queue_worker
    agent.astream = None
    agent.achat = AsyncMock(return_value='answer')
    run = QueuedRun(input_content='Hello')
    await worker._execute_run(run, worker_id=0)

    agent.achat.assert_awaited_once_with('Hello')
    agent.chat.assert_not_called()
    worker.scheduler.complete.assert_awaited_once_with(
        run.run_id, output='answer', metrics={'chunks': 1, 'output_length': 6},
    )
    worker.scheduler.fail.assert_not_awaited()


async def test_cancellation_suppresses_late_provider_failure(monkeypatch):
    import asyncio

    import praisonaiagents
    from praisonai_code.cli.features import _approval_bridge
    from praisonai_code.cli.features.queue.models import QueuedRun, RunState
    from praisonai_code.cli.features.queue.scheduler import QueueScheduler
    from praisonai_code.cli.features.queue.worker import WorkerPool

    started = asyncio.Event()
    release = asyncio.Event()

    async def provider(_prompt):
        started.set()
        if await release.wait():
            raise RuntimeError('Synthetic provider failure after cancellation')
        yield 'answer'

    monkeypatch.setattr(praisonaiagents, 'Agent', lambda **kwargs: SimpleNamespace(astream=provider))
    monkeypatch.setattr(_approval_bridge, 'attach_file_permissions', lambda *args: None)
    scheduler = QueueScheduler()
    run = QueuedRun(input_content='Hello')
    await scheduler.submit(run)
    assert await scheduler.next() is run
    worker = WorkerPool(scheduler, on_error=AsyncMock(), on_complete=AsyncMock(), on_output=AsyncMock())

    task = asyncio.create_task(worker._execute_run(run, worker_id=0))
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        assert await scheduler.cancel(run.run_id)
        assert scheduler.is_cancelled(run.run_id)
    finally:
        release.set()
        await asyncio.wait_for(task, timeout=2)

    assert run.state is RunState.CANCELLED
    worker.on_error.assert_not_awaited()
    worker.on_complete.assert_not_awaited()
    worker.on_output.assert_not_awaited()
    assert not scheduler.is_cancelled(run.run_id)


async def test_cancellation_before_execution_clears_worker_token(monkeypatch):
    import praisonaiagents
    from praisonai_code.cli.features import _approval_bridge
    from praisonai_code.cli.features.queue.models import QueuedRun, RunState
    from praisonai_code.cli.features.queue.scheduler import QueueScheduler
    from praisonai_code.cli.features.queue.worker import WorkerPool

    agent = SimpleNamespace(achat=AsyncMock())
    monkeypatch.setattr(praisonaiagents, 'Agent', lambda **kwargs: agent)
    monkeypatch.setattr(_approval_bridge, 'attach_file_permissions', lambda *args: None)
    scheduler = QueueScheduler()
    run = QueuedRun(input_content='Hello')
    await scheduler.submit(run)
    assert await scheduler.next() is run
    assert await scheduler.cancel(run.run_id)

    await WorkerPool(scheduler)._execute_run(run, worker_id=0)

    assert run.state is RunState.CANCELLED
    agent.achat.assert_not_awaited()
    assert not scheduler.is_cancelled(run.run_id)


async def test_a_retry_keeps_the_earlier_messages():
    from praisonai_code.cli.features.queue.models import QueuedRun, RunState
    from praisonai_code.cli.features.queue.scheduler import QueueScheduler

    scheduler = QueueScheduler()
    history = [{'role': 'user', 'content': 'I am Ann'}]
    run = QueuedRun(input_content='Who am I?', chat_history=history)
    run.state = RunState.FAILED
    scheduler._all_runs[run.run_id] = run
    new_id = await scheduler.retry(run.run_id)
    assert scheduler._all_runs[new_id].chat_history == history


async def test_a_failed_run_does_not_store_a_key(queue_worker):
    from praisonai_code.cli.features.queue.models import QueuedRun

    worker, agent = queue_worker
    key = 'sk-proj-' + 'a1B2' * 10
    agent.astream = None
    agent.achat = AsyncMock(side_effect=RuntimeError(f'Incorrect API key provided: {key}'))
    await worker._execute_run(QueuedRun(input_content='Hello'), worker_id=0)
    assert key not in worker.scheduler.fail.await_args.args[1]
