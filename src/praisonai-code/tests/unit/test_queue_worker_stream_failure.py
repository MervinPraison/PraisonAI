"""A queued provider attempt has one streaming or non-streaming route."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest


@pytest.fixture
def queue_worker(monkeypatch):
    import praisonaiagents
    from praisonai_code.cli.features import _approval_bridge
    from praisonai_code.cli.features.queue.worker import WorkerPool

    requests = SimpleNamespace(
        fail=AsyncMock(), complete=AsyncMock(), is_cancelled=Mock(return_value=False),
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
