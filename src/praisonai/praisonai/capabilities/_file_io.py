"""File acquisition for async capability calls."""

import asyncio
from typing import BinaryIO, Callable


def _close_abandoned_file(task: asyncio.Task[BinaryIO]) -> None:
    if not task.cancelled() and task.exception() is None:
        task.result().close()


async def open_binary_file(path: str, opener: Callable[..., BinaryIO]) -> BinaryIO:
    """Open off the event loop and close the result if its caller is cancelled."""
    task = asyncio.create_task(asyncio.to_thread(opener, path, "rb"))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        task.add_done_callback(_close_abandoned_file)
        raise
