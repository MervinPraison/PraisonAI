"""End a command together with everything it has started.

``subprocess`` and ``asyncio`` stop only the command itself. Its children go on
running, and a child that holds the pipes can keep the caller waiting. The
functions here expect a command started with ``start_new_session=True``.
"""

import asyncio
import os
import signal
import subprocess
import threading
from typing import Tuple

from ._logging import get_logger

logger = get_logger(__name__)


def kill_tree(process) -> None:
    """Kill a command and its children, without waiting for them."""
    if os.name == "nt":  # no process groups
        from .tools.shell_tools import ShellTools
        try:
            ShellTools._kill_process_tree(process)
        except Exception as e:  # must not replace the timeout or the cancellation
            logger.warning("Could not end all processes of process %s: %s", process.pid, e)
        return
    try:
        if process.returncode is not None:
            # Collected, so another process may have its id by now. That cannot
            # be while members of its group are left.
            try:
                os.getpgid(process.pid)
                return
            except ProcessLookupError:
                pass
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass  # nothing left that can be killed


def end_process(process: subprocess.Popen) -> Tuple[str, str]:
    """Kill a text-mode command and its children, and return the output it left.

    A child that has moved to a session of its own keeps running and may hold
    the pipes, so this waits at most one second for them.
    """
    kill_tree(process)
    try:
        return process.communicate(timeout=1)
    except subprocess.TimeoutExpired as exc:
        if os.name != "nt":  # there, a thread may still be reading them
            process.stdout.close()
            process.stderr.close()
        process.poll()  # leave no zombie
        # The partial output is bytes, in text mode too.
        return tuple((part or b"").decode(errors="replace") for part in (exc.output, exc.stderr))


def _close_process_pipes(process: asyncio.subprocess.Process) -> None:
    if process.stdin is not None and process.stdin.transport.get_write_buffer_size():
        process.stdin.transport.abort()  # close() would wait until a child reads the rest
    process._transport.close()


async def end_async_process(process: asyncio.subprocess.Process) -> None:
    """Kill an asyncio command and its children, and close its pipes."""
    windows = os.name == "nt"
    if windows:
        loop = asyncio.get_running_loop()
        pipes_closed = asyncio.Event()

        def close_windows_pipes():
            try:
                _close_process_pipes(process)
            finally:
                pipes_closed.set()

        def end_windows_tree():
            try:
                kill_tree(process)
            finally:
                # Closing the transport can terminate the leader. Leave it
                # open until Windows has attempted to clean up the tree.
                try:
                    loop.call_soon_threadsafe(close_windows_pipes)
                except RuntimeError:
                    if not loop.is_closed():
                        raise

        threading.Thread(target=end_windows_tree, name="end-process").start()
    else:
        kill_tree(process)
    cancelled = None
    try:
        # Not process.wait(): on Python 3.11 it returns only once every holder
        # of the pipes has closed them.
        for _ in range(500):
            if process.returncode is not None and (not windows or pipes_closed.is_set()):
                break
            try:
                await asyncio.sleep(0.01)
            except asyncio.CancelledError as exc:
                if not windows:
                    raise
                cancelled = exc  # the loop may close next, and the pipes need it
        else:
            logger.warning("Process %s cleanup did not finish", process.pid)
    finally:
        if not windows:
            _close_process_pipes(process)
    if cancelled is not None:
        raise cancelled


def run_command(args, *, timeout, **kwargs) -> subprocess.CompletedProcess:
    """``subprocess.run(capture_output=True, text=True)`` for a command with children.

    When it times out or is interrupted, the children are ended too. Output that
    is not text does not raise: the bytes in question are replaced.
    """
    process = subprocess.Popen(
        args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        errors="replace", start_new_session=True, **kwargs,
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except BaseException:
        # Even if the command itself has ended: a child may still hold the pipes.
        end_process(process)
        raise
    return subprocess.CompletedProcess(process.args, process.returncode, stdout, stderr)
