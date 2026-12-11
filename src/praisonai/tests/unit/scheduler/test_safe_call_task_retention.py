"""safe_call() must keep fire-and-forget callback tasks alive until done."""

import asyncio
import gc
import logging

from praisonai.scheduler import shared
from praisonai.scheduler.shared import safe_call


def test_async_callback_task_is_strongly_referenced_until_done():
    done = []

    async def callback(value):
        await asyncio.sleep(0.01)
        done.append(value)

    async def main():
        safe_call(callback, "ok")
        assert len(shared._PENDING_CALLBACK_TASKS) == 1
        gc.collect()
        for _ in range(100):
            if done and not shared._PENDING_CALLBACK_TASKS:
                break
            await asyncio.sleep(0.01)

    asyncio.run(main())
    assert done == ["ok"]
    assert not shared._PENDING_CALLBACK_TASKS


class _ListHandler(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.ERROR)
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def test_async_callback_error_is_logged_and_released():
    async def callback():
        await asyncio.sleep(0)
        raise ValueError("boom")

    async def main():
        safe_call(callback)
        for _ in range(100):
            if not shared._PENDING_CALLBACK_TASKS:
                break
            await asyncio.sleep(0.01)

    log = logging.getLogger("praisonai.scheduler.shared")
    handler = _ListHandler()
    log.addHandler(handler)
    try:
        asyncio.run(main())
    finally:
        log.removeHandler(handler)
    assert not shared._PENDING_CALLBACK_TASKS
    assert any("boom" in m for m in handler.messages)
