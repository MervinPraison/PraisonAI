"""Public tunnel for the gateway via a user-installed program (#8519).

Starts ``cloudflared`` or ``ngrok`` (whichever the operator asked for and
already has installed) pointing at the loopback gateway port and reports
the public address the program prints. No new dependency and no shell:
the program is exec'd directly with stderr merged into stdout.
"""

import asyncio
import logging
import re
import shutil
from typing import Optional

from .auth import GatewayStartupError

logger = logging.getLogger(__name__)

PROVIDERS = ("cloudflared", "ngrok")

_PATTERNS = {
    # cloudflared prints its own api.trycloudflare.com endpoint too; only
    # the random quick-tunnel host is the public address.
    "cloudflared": re.compile(r"https://(?!api\.)[a-z0-9-]+\.trycloudflare\.com"),
    "ngrok": re.compile(r"url=(https://\S+)"),
}


def _argv(provider: str, program: str, port: int, host: str = "127.0.0.1"):
    # IPv6 literals need brackets in a URL (bind ::1 must not forward to
    # 127.0.0.1, where nothing is listening).
    local = f"http://[{host}]:{port}" if ":" in host else f"http://{host}:{port}"
    if provider == "cloudflared":
        return [program, "tunnel", "--no-autoupdate", "--url", local]
    return [program, "http", local, "--log", "stdout", "--log-format", "logfmt"]


async def _await_settled(task: "asyncio.Task"):
    """Await ``task`` to completion even if the caller is cancelled.

    Cancellation of the caller must not abandon a child process halfway
    through startup or termination, so keep waiting (shielded) until the
    task settles; the caller re-raises its own cancellation afterwards.
    """
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            if not task.done():
                continue
            if task.cancelled() or task.exception() is not None:
                raise
            # The task completed successfully before this cancellation
            # was delivered: return its result so the caller can take
            # ownership (e.g. terminate a just-spawned process) before
            # re-raising its own cancellation.
            return task.result()
    return task.result()


class GatewayTunnel:
    """One tunnel subprocess; ``start()`` returns its public address."""

    def __init__(self, provider: str, port: int, host: str = "127.0.0.1"):
        if provider not in PROVIDERS:
            raise GatewayStartupError(
                f"Unknown tunnel provider {provider!r}; "
                f"use one of: {', '.join(PROVIDERS)}"
            )
        self.provider = provider
        self.port = port
        self.host = host
        self._process: Optional[asyncio.subprocess.Process] = None
        self._drain_task: Optional[asyncio.Task] = None
        self._start_task: Optional[asyncio.Task] = None
        self._close_task: Optional[asyncio.Task] = None

    async def start(self, timeout: float = 30.0) -> str:
        # Startup runs as its own task, registered before the first
        # await so a concurrent close() can serialize with it instead
        # of missing a half-spawned child. close() cancels and waits
        # for that task only — never the caller's whole task, whose
        # cleanup may itself join the in-flight close (a cyclic wait).
        startup = asyncio.create_task(self._start(timeout))
        self._start_task = startup
        self._close_task = None
        try:
            return await asyncio.shield(startup)
        except asyncio.CancelledError:
            # Caller cancelled, or close() cancelled startup: either
            # way startup must settle (terminating any spawned child)
            # before the cancellation propagates.
            startup.cancel()
            try:
                await _await_settled(startup)
            except Exception:
                pass  # startup failed/cancelled; already cleaned up
            else:
                # Startup succeeded as cancellation landed: the public
                # address is lost, so do not leave the tunnel running.
                await self.close()
            raise
        finally:
            if self._start_task is startup:
                self._start_task = None

    async def _start(self, timeout: float) -> str:
        program = shutil.which(self.provider)
        if program is None:
            raise GatewayStartupError(
                f"Tunnel program {self.provider!r} is not installed or not "
                f"on PATH; install {self.provider} first, then retry "
                f"--tunnel {self.provider}"
            )
        # Shield the spawn: if startup is cancelled while the child is
        # being created, still take ownership of it so it can be stopped
        # instead of leaking with no handle.
        spawn = asyncio.create_task(
            asyncio.create_subprocess_exec(
                *_argv(self.provider, program, self.port, self.host),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
        )
        try:
            self._process = await asyncio.shield(spawn)
        except asyncio.CancelledError:
            self._process = await _await_settled(spawn)
            await self._terminate_settled()
            raise
        pattern = _PATTERNS[self.provider]
        try:
            address = await asyncio.wait_for(
                self._read_until_address(pattern), timeout=timeout
            )
        except (asyncio.TimeoutError, TimeoutError):
            await self.close()
            raise GatewayStartupError(
                f"{self.provider} did not print a public address within "
                f"{timeout:g} seconds; tunnel stopped"
            ) from None
        except BaseException:
            # Spawned but failed or was cancelled: never leave the
            # process running behind a failed start. Termination itself
            # must settle even under cancellation.
            await self._terminate_settled()
            raise
        # Keep draining so a chatty tunnel program cannot fill the pipe
        # and block (or die) while the gateway is serving.
        self._drain_task = asyncio.create_task(self._drain())
        return address

    async def _read_until_address(self, pattern) -> str:
        assert self._process is not None and self._process.stdout is not None
        while True:
            line = await self._process.stdout.readline()
            if not line:
                raise GatewayStartupError(
                    f"{self.provider} exited before printing a public address"
                )
            match = pattern.search(line.decode(errors="replace"))
            if match:
                return match.group(1) if match.groups() else match.group(0)

    async def _drain(self) -> None:
        try:
            assert self._process is not None and self._process.stdout is not None
            while await self._process.stdout.readline():
                pass
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.debug("Tunnel output drain ended", exc_info=True)

    async def close(self) -> None:
        """End the tunnel process. Safe to call twice or concurrently.

        Serializes with an in-progress ``start()``: startup is cancelled
        and awaited first, so a child whose creation finishes after
        shutdown began is still stopped. The termination runs as its own
        task behind a shield, so cancelling the caller cannot abandon a
        live child — ownership (``_process``) is released only once the
        child has exited, and a later ``close()`` joins the same task.
        """
        if asyncio.current_task() is self._start_task:
            # Startup's own cleanup (e.g. address timeout): _close()
            # is waiting for this task, so joining _close_task would
            # deadlock. Terminate directly instead; _close() then
            # finds no process left to stop.
            await self._terminate_settled()
            return
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._close())
        await asyncio.shield(self._close_task)

    async def _close(self) -> None:
        # Wait for startup only, not the task that called start():
        # that caller's cleanup may join this close, and waiting for
        # the whole caller would deadlock both sides.
        start_task = self._start_task
        if start_task is not None and not start_task.done():
            start_task.cancel()
            try:
                await start_task
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.debug("Tunnel startup failed during close", exc_info=True)
        await self._terminate()

    async def _terminate_settled(self) -> None:
        """Terminate, waiting out caller cancellation until it settles."""
        await _await_settled(asyncio.create_task(self._terminate()))

    async def _terminate(self) -> None:
        """End the tunnel process, releasing ownership only after exit.

        Stdout keeps draining until the process is gone: a child that
        ignores SIGTERM and keeps writing would otherwise fill the pipe
        and block the post-kill wait.
        """
        process = self._process
        if process is None:
            return
        if self._drain_task is None and process.stdout is not None:
            # Startup-timeout cleanup runs before start() created the
            # drain task; provide one for the termination below.
            self._drain_task = asyncio.create_task(self._drain())
        try:
            if process.returncode is None:
                process.terminate()
                try:
                    await asyncio.wait_for(process.wait(), timeout=5.0)
                except (asyncio.TimeoutError, TimeoutError):
                    process.kill()
                    await process.wait()
        finally:
            self._process = None
            if self._drain_task is not None:
                self._drain_task.cancel()
                try:
                    await self._drain_task
                except asyncio.CancelledError:
                    pass
                self._drain_task = None
