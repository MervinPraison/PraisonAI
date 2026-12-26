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


def _argv(provider: str, program: str, port: int):
    local = f"http://127.0.0.1:{port}"
    if provider == "cloudflared":
        return [program, "tunnel", "--no-autoupdate", "--url", local]
    return [program, "http", local, "--log", "stdout", "--log-format", "logfmt"]


class GatewayTunnel:
    """One tunnel subprocess; ``start()`` returns its public address."""

    def __init__(self, provider: str, port: int):
        if provider not in PROVIDERS:
            raise GatewayStartupError(
                f"Unknown tunnel provider {provider!r}; "
                f"use one of: {', '.join(PROVIDERS)}"
            )
        self.provider = provider
        self.port = port
        self._process: Optional[asyncio.subprocess.Process] = None
        self._drain_task: Optional[asyncio.Task] = None

    async def start(self, timeout: float = 30.0) -> str:
        program = shutil.which(self.provider)
        if program is None:
            raise GatewayStartupError(
                f"Tunnel program {self.provider!r} is not installed or not "
                f"on PATH; install {self.provider} first, then retry "
                f"--tunnel {self.provider}"
            )
        self._process = await asyncio.create_subprocess_exec(
            *_argv(self.provider, program, self.port),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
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
        """End the tunnel process. Safe to call twice."""
        if self._drain_task is not None:
            self._drain_task.cancel()
            try:
                await self._drain_task
            except asyncio.CancelledError:
                pass
            self._drain_task = None
        process, self._process = self._process, None
        if process is None or process.returncode is not None:
            return
        process.terminate()
        try:
            await asyncio.wait_for(process.wait(), timeout=5.0)
        except (asyncio.TimeoutError, TimeoutError):
            process.kill()
            await process.wait()
