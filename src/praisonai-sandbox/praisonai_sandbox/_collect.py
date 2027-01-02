"""Run one child process and turn it into a SandboxResult."""

from __future__ import annotations

import asyncio
import time
import uuid
from typing import Any, Awaitable, Callable, Optional, Sequence

from praisonaiagents.sandbox import SandboxResult, SandboxStatus


async def _drain_and_wait(proc) -> None:
    """Wait for a killed process, reading what is left in its pipes."""
    # Drain first: before Python 3.12 wait() also waits for the pipes to close,
    # which never happens while unread output has paused them.
    pipes = (getattr(proc, "stdout", None), getattr(proc, "stderr", None))
    drain = asyncio.gather(*(pipe.read() for pipe in pipes if isinstance(pipe, asyncio.StreamReader)))
    try:
        await asyncio.wait_for(drain, 0.5)
    except asyncio.TimeoutError:  # a child that left the group still holds them open
        proc._transport.close()
    await proc.wait()


async def _kill_child(proc) -> None:
    """Kill the direct child and wait for it."""
    try:
        proc.kill()
    except ProcessLookupError:
        pass
    await _drain_and_wait(proc)


def _cut(data: bytes, limit: Optional[int]) -> bytes:
    """Cut *data* to *limit* bytes; no limit when it is None, 0 or negative."""
    if limit and limit > 0 and len(data) > limit:
        return data[:limit] + b"\n[OUTPUT TRUNCATED]"
    return data


async def run_and_collect(
    cmd: Sequence[str],
    timeout: float,
    what: str,
    *,
    execution_id: Optional[str] = None,
    max_output: Optional[int] = None,
    kill: Callable[[Any], Awaitable[None]] = _kill_child,
    **popen_kwargs: Any,
) -> SandboxResult:
    """Run *cmd* to its end, or stop it at the time limit; *what* names it in that error.

    *kill* ends the child and waits for it. It runs at the time limit and when the
    call is cancelled. The default ends only the direct child.
    """
    execution_id = execution_id or str(uuid.uuid4())
    started_at = time.time()
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            **popen_kwargs,
        )
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except asyncio.TimeoutError:
            await kill(proc)
            return SandboxResult(
                execution_id=execution_id,
                status=SandboxStatus.TIMEOUT,
                error=f"{what} timed out after {timeout}s",
                duration_seconds=timeout,
                started_at=started_at,
                completed_at=time.time(),
            )
        except asyncio.CancelledError:
            await kill(proc)
            raise
        stdout, stderr = _cut(stdout, max_output), _cut(stderr, max_output)
        completed_at = time.time()
        return SandboxResult(
            execution_id=execution_id,
            status=SandboxStatus.COMPLETED,
            exit_code=proc.returncode,
            stdout=stdout.decode("utf-8", errors="replace"),
            stderr=stderr.decode("utf-8", errors="replace"),
            duration_seconds=completed_at - started_at,
            started_at=started_at,
            completed_at=completed_at,
        )
    except Exception as exc:
        return SandboxResult(
            execution_id=execution_id,
            status=SandboxStatus.FAILED,
            error=str(exc),
            duration_seconds=time.time() - started_at,
            started_at=started_at,
            completed_at=time.time(),
        )
