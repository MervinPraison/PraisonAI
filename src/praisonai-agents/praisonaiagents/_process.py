"""End a command together with everything it has started.

``subprocess`` and ``asyncio`` stop only the command itself. Its children go on
running, and a child that holds the pipes can keep the caller waiting. The
functions here expect a command started with ``start_new_session=True``.
"""

import asyncio
import contextlib
import os
import signal
import subprocess
import threading
from typing import Tuple

from ._logging import get_logger

logger = get_logger(__name__)

# $1 is the process group of a command. The shell runs in this program's process
# group, so Ctrl-C reaches it too. ``wait`` ends when this program reports the
# end of the command (a line) or is gone (end of file).
_GUARD = """
end() {
    trap '' INT
    kill -s INT -- "-$1"
    for _ in 1 2 3 4 5; do sleep 0.1; kill -s 0 -- "-$1" || exit; done
    kill -s KILL -- "-$1"
    exit
}
trap 'end "$1"' INT; trap '' HUP TERM QUIT
exec 3<&0
(read -r _ <&3) & wait $! && exit
end "$1"
"""
# SIGKILL to this program's whole group ends that shell too. This one is in a
# session of its own, and leaves the other a second to do it more gently.
_LAST_GUARD = 'read -r _ || { sleep 1; kill -s KILL -- "-$1"; }'


@contextlib.contextmanager
def ends_with_program(process):
    """End a command and its children on Ctrl-C, and when this program ends in any way.

    Its own session keeps the terminal's signals away from the command. This
    program cannot always pass them on: a thread does not see Ctrl-C, and SIGHUP
    ends the program at once. So a small shell does it, without a signal handler here.
    """
    if os.name == "nt":
        yield
        return
    guards = []
    try:
        try:
            for code, own_session in ((_GUARD, False), (_LAST_GUARD, True)):
                guards.append(subprocess.Popen(
                    ["/bin/sh", "-c", code, "sh", str(process.pid)], cwd="/", bufsize=0, start_new_session=own_session,
                    stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        except OSError as e:
            logger.warning("Process %s may outlive this program: %s", process.pid, e)
        yield
    except BaseException:
        kill_tree(process)
        raise
    finally:
        for guard in reversed(guards):  # Ctrl-C can keep the first one busy, not the last
            with guard, contextlib.suppress(OSError):
                guard.stdin.write(b"\n")


def kill_tree(process) -> None:
    """Kill a command and its children, without waiting for them."""
    if os.name == "nt":  # no process groups
        from .tools.shell_tools import ShellTools
        try:
            ShellTools._kill_process_tree(process)
        except Exception as e:  # must not replace the timeout or the cancellation
            logger.warning("Could not end all processes of process %s: %s", process.pid, e)
        with contextlib.suppress(OSError):
            process.kill()  # a child that may not be ended must not save the command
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

    When it times out or is interrupted, or this program ends, the children are ended
    too. Output that is not text does not raise: the bytes in question are replaced.
    """
    process = subprocess.Popen(
        args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        errors="replace", start_new_session=True, **kwargs,
    )
    try:
        with ends_with_program(process):
            stdout, stderr = process.communicate(timeout=timeout)
    except BaseException:
        # Even if the command itself has ended: a child may still hold the pipes.
        end_process(process)
        raise
    return subprocess.CompletedProcess(process.args, process.returncode, stdout, stderr)
