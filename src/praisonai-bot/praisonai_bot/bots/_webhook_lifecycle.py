"""Bounded drain and shutdown helpers for aiohttp webhook servers."""

from __future__ import annotations

import asyncio
import time
from typing import Any, Optional, Set

# Bound aiohttp's AppRunner.cleanup() instead of waiting 60s on stuck requests.
WEBHOOK_SHUTDOWN_TIMEOUT: float = 2.0
_TASK_CANCEL_WAIT: float = 2.0


def _running_turns(session_mgr: Any) -> int:
    fn = getattr(session_mgr, "running_turns", None)
    if not callable(fn) or asyncio.iscoroutinefunction(fn):
        return 0
    val = fn()
    return val if isinstance(val, int) else 0


async def cancel_tasks(
    tasks: Set[asyncio.Task[Any]], *, timeout: float = _TASK_CANCEL_WAIT
) -> None:
    """Cancel tracked tasks and wait briefly for them to unwind."""
    pending = [t for t in list(tasks) if not t.done()]
    if not pending:
        return
    for task in pending:
        task.cancel()
    try:
        await asyncio.wait_for(
            asyncio.gather(*pending, return_exceptions=True),
            timeout=timeout,
        )
    except asyncio.TimeoutError:
        pass
    tasks.difference_update(t for t in pending if t.done())


async def drain_tasks(
    tasks: Set[asyncio.Task[Any]],
    *,
    session_mgr: Any = None,
    timeout: float,
) -> int:
    """Wait up to ``timeout`` for tracked tasks and session turns; cancel stragglers."""
    deadline = time.monotonic() + max(0.0, timeout)
    if session_mgr is not None and hasattr(session_mgr, "_draining"):
        session_mgr._draining = True
    while (remaining := deadline - time.monotonic()) > 0:
        active = [t for t in tasks if not t.done()]
        if not active and not _running_turns(session_mgr):
            return 0
        if active:
            await asyncio.wait(active, timeout=min(0.1, remaining))
        else:
            await asyncio.sleep(min(0.1, remaining))

    active = [t for t in list(tasks) if not t.done()]
    abandoned = max(len(active), _running_turns(session_mgr))
    if active:
        await cancel_tasks(tasks)
        await asyncio.sleep(0)
    return abandoned


async def stop_aiohttp_server(
    site: Any,
    runner: Any,
    *,
    tasks: Optional[Set[asyncio.Task[Any]]] = None,
) -> None:
    """Stop listening, cancel in-flight tasks, then clean up the aiohttp runner."""
    if site is not None:
        await site.stop()
    if tasks:
        await cancel_tasks(tasks)
        # Let cancelled HTTP handlers flush their 503 responses before cleanup.
        await asyncio.sleep(0)
    if runner is not None:
        await runner.cleanup()
