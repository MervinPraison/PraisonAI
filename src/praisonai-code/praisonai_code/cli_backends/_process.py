"""End a CLI together with everything it has started."""

import asyncio
import atexit
import contextlib
import weakref

from praisonaiagents.utils.process import end_async_process, ends_with_program, kill_tree

# Started CLIs. Each has a session of its own, so Ctrl-C in the terminal does not reach it.
running: "weakref.WeakSet" = weakref.WeakSet()


@atexit.register
def _end_running() -> None:
    """The thread that waits for a CLI may be a daemon, which cannot end it at exit."""
    for process in list(running):
        if process.returncode is None:
            kill_tree(process)


async def start_process(*args, **kwargs):
    """``asyncio.create_subprocess_exec``; a cancellation during the start leaves nothing running.

    Expects ``start_new_session=True``.
    """
    starting = asyncio.ensure_future(asyncio.create_subprocess_exec(*args, **kwargs))
    try:
        return await asyncio.shield(starting)
    except asyncio.CancelledError:
        # Cancelled itself, the start would end the command but not what it has started.
        while not starting.done():
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.wait([starting])
        if not starting.cancelled() and starting.exception() is None:
            await end_async_process(starting.result())
        raise


async def communicate(process, input=None, *, timeout):
    """``process.communicate()``; after a timeout or a cancellation nothing is left running."""
    running.add(process)
    try:
        with ends_with_program(process):
            return await asyncio.wait_for(process.communicate(input), timeout)
    except BaseException:
        await end_async_process(process)
        raise
