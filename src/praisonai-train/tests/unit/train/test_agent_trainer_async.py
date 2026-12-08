"""AgentTrainer.run_async must not block the caller's event loop.

It used to be ``return self.run()`` inside an ``async def``: the whole training
session (agent calls, LLM grading, storage) ran on the loop's thread, so every
other task on that loop -- a server's requests, a heartbeat -- stalled until it
finished.
"""

import asyncio
import threading
from unittest.mock import Mock

import pytest

from praisonai_train.train.agents.orchestrator import AgentTrainer


def _trainer(tmp_path):
    return AgentTrainer(agent=Mock(), storage_dir=tmp_path, verbose=False)


def test_other_tasks_run_while_training(tmp_path, monkeypatch):
    trainer = _trainer(tmp_path)
    release = threading.Event()
    sentinel = object()

    def blocking_run():
        # Bounded so a regression fails the test instead of hanging it.
        assert release.wait(5), "the loop never got control back"
        return sentinel

    monkeypatch.setattr(trainer, "run", blocking_run)

    async def main():
        training = asyncio.ensure_future(trainer.run_async())
        # If run_async blocks the loop, this coroutine cannot run until
        # blocking_run times out, and the assertion inside it fails.
        await asyncio.sleep(0)
        await asyncio.sleep(0.01)
        release.set()
        return await training

    assert asyncio.run(main()) is sentinel


def test_the_result_and_errors_of_run_come_through(tmp_path, monkeypatch):
    trainer = _trainer(tmp_path)
    monkeypatch.setattr(trainer, "run", Mock(side_effect=RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="boom"):
        asyncio.run(trainer.run_async())


def test_human_mode_is_still_refused(tmp_path):
    trainer = AgentTrainer(agent=Mock(), storage_dir=tmp_path, verbose=False,
                           human_mode=True)
    with pytest.raises(ValueError, match="Human mode"):
        asyncio.run(trainer.run_async())
