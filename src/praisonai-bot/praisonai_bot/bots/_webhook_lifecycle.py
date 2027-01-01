"""Bounded drain and shutdown helpers for aiohttp webhook servers."""

from __future__ import annotations

import asyncio
import inspect
import logging
import time
from typing import Any, Callable, Optional, Set

logger = logging.getLogger(__name__)

# Bound aiohttp's AppRunner.cleanup() instead of waiting 60s on stuck requests.
WEBHOOK_SHUTDOWN_TIMEOUT: float = 2.0
_TASK_CANCEL_WAIT: float = 2.0


def _supports_shutdown_timeout(runner_cls: Any) -> bool:
    """Return True iff ``runner_cls`` (or a base class) declares ``shutdown_timeout``."""
    mro = getattr(runner_cls, "__mro__", None)
    if mro:
        for cls in mro:
            if cls is object:
                continue
            init = cls.__dict__.get("__init__")
            if init is None:
                continue
            try:
                if "shutdown_timeout" in inspect.signature(init).parameters:
                    return True
            except (TypeError, ValueError):
                continue
        return False
    try:
        return "shutdown_timeout" in inspect.signature(runner_cls).parameters
    except (TypeError, ValueError):
        return False


def make_app_runner(
    app: Any, *, shutdown_timeout: float = WEBHOOK_SHUTDOWN_TIMEOUT
) -> Any:
    """Construct ``aiohttp.web.AppRunner`` with ``shutdown_timeout`` when supported.

    ``aiohttp`` 3.8.x forwards unknown runner kwargs to ``RequestHandler`` and
    crashes on incoming connections; only pass ``shutdown_timeout`` on versions
    whose runner explicitly accepts it.
    """
    from aiohttp import web

    if _supports_shutdown_timeout(web.AppRunner):
        return web.AppRunner(app, shutdown_timeout=shutdown_timeout)
    return web.AppRunner(app)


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
    done, _ = await asyncio.wait(pending, timeout=timeout)
    for task in done:
        if not task.cancelled():
            task.exception()
    tasks.difference_update(done)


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
    cleanup_timeout: float = WEBHOOK_SHUTDOWN_TIMEOUT + 1.0,
    on_site_stopped: Optional[Callable[[], None]] = None,
) -> None:
    """Stop listening, cancel in-flight tasks, then run bounded runner cleanup."""
    try:
        if site is not None:
            await site.stop()
            if on_site_stopped is not None:
                on_site_stopped()
    finally:
        if tasks:
            await cancel_tasks(tasks)
            # Let cancelled HTTP handlers flush their 503 responses before cleanup.
            await asyncio.sleep(0)
    if runner is not None:
        try:
            await asyncio.wait_for(runner.cleanup(), timeout=cleanup_timeout)
        except asyncio.TimeoutError:
            logger.warning(
                "Timed out after %.1fs cleaning up aiohttp webhook runner",
                cleanup_timeout,
            )
