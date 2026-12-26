"""A public address for a local gateway, from a tunnel program the user installed."""

import asyncio
import contextlib
import ipaddress
import logging
import os
import re
import shutil
import signal
import threading
from typing import Any, Dict, Iterator, Optional

from praisonaiagents.gateway.config import GatewayConfig

from .auth import GatewayStartupError, WeakGatewaySecretError, assert_gateway_secret_strong

logger = logging.getLogger(__name__)

START_TIMEOUT = 30.0
STOP_TIMEOUT = 5.0

# provider -> (arguments, what its output shows once it has an address)
_PROGRAMS = {
    "cloudflared": (
        "tunnel --no-autoupdate --url {url}",
        re.compile(r"(https://(?!api\.)[a-z0-9-]+\.trycloudflare\.com)"),
    ),
    "ngrok": (
        "http {url} --log stdout --log-format logfmt",
        re.compile(r"url=(https://\S+)"),
    ),
}
PROVIDERS = tuple(_PROGRAMS)


def _find_program(provider: str) -> str:
    if provider not in _PROGRAMS:
        raise GatewayStartupError(f"Unknown tunnel '{provider}'. Expected: {', '.join(_PROGRAMS)}")
    program = shutil.which(provider)
    if program is None:
        raise GatewayStartupError(
            f"The tunnel program '{provider}' is not installed or not on the PATH. "
            "Install it, or start the gateway without a tunnel."
        )
    return program


def _program_env() -> Dict[str, str]:
    """The program's own settings, without the gateway's tokens and model keys."""
    from praisonaiagents.tools.shell_tools import build_subprocess_env

    network = {"HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
               "SSL_CERT_FILE", "SSL_CERT_DIR", "XDG_CONFIG_HOME"}
    return build_subprocess_env({
        name: value for name, value in os.environ.items()
        if name.startswith(("NGROK_", "TUNNEL_")) or name.upper() in network
    })


def _is_loopback_host(host: str) -> bool:
    if host in ("localhost",):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def tunnel_target_host(bind_host: str) -> str:
    """The local address the tunnel program should forward to.

    A wildcard bind listens on loopback too, in its own family: ``::``
    can be an IPv6-only listener, so it forwards to ``::1``, not
    ``127.0.0.1``. Any other accepted bind is forwarded to as bound, so
    ``127.0.0.2`` and ``::1`` listeners are reachable instead of a
    ``127.0.0.1`` address nothing listens on.
    """
    if bind_host == "::":
        return "::1"
    return "127.0.0.1" if bind_host in ("", "0.0.0.0", "*") else bind_host


def assert_tunnel_safe(provider: str, config: GatewayConfig) -> None:
    """Raise ``GatewayStartupError`` if ``config`` cannot be served through a tunnel.

    On a loopback bind, ``assert_external_bind_safe`` only warns about a weak
    token. With a tunnel, the token is all that protects the gateway.
    """
    _find_program(provider)
    try:
        assert_gateway_secret_strong((config.auth_token or "").strip())
    except WeakGatewaySecretError as exc:
        raise GatewayStartupError(str(exc)) from exc
    if config.ssl_cert or config.ssl_key:
        raise GatewayStartupError(
            "A tunnel cannot be used with ssl_cert/ssl_key: it connects to the gateway "
            "over local HTTP and serves HTTPS itself. Remove the tunnel, or both ssl settings."
        )
    if not (_is_loopback_host(config.bind_host or "")
            or config.bind_host in ("", "0.0.0.0", "::", "*")):
        raise GatewayStartupError(
            f"A tunnel forwards to a loopback address, where a gateway bound to "
            f"{config.bind_host} does not listen. Bind to 127.0.0.1."
        )


@contextlib.contextmanager
def stop_on_hangup(server: Any) -> Iterator[None]:
    """Let a closed terminal stop ``server`` in order, so that the program ends too.

    Leaves a handler (``SIGHUP`` reloads a config file) or ``nohup`` in place.
    """
    hangup = getattr(signal, "SIGHUP", None)
    if (
        hangup is None
        or threading.current_thread() is not threading.main_thread()
        or signal.getsignal(hangup) is not signal.SIG_DFL
    ):
        yield
        return
    signal.signal(hangup, lambda *_: setattr(server, "should_exit", True))
    try:
        yield
    finally:
        signal.signal(hangup, signal.SIG_DFL)


async def _await_settled(task: "asyncio.Task"):
    """Await ``task`` to completion even if the caller is cancelled.

    Cancellation must not abandon a child process halfway through startup
    or termination, so keep waiting (shielded) until the task settles;
    the caller re-raises its own cancellation afterwards. A task that
    completed successfully before the cancellation was delivered returns
    its result, so the caller can take ownership of it first.
    """
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            if not task.done():
                continue
            if task.cancelled() or task.exception() is not None:
                raise
            return task.result()
    return task.result()


class GatewayTunnel:
    """Runs ``cloudflared`` or ``ngrok`` for the gateway on a local port."""

    def __init__(self, provider: str, port: int, host: str = "127.0.0.1"):
        self.provider = provider
        self.port = port
        self.host = host
        self._process: Optional[asyncio.subprocess.Process] = None
        self._reader: Optional[asyncio.Task] = None
        self._start_task: Optional[asyncio.Task] = None
        self._close_task: Optional[asyncio.Task] = None
        self._closing = False

    async def start(self) -> str:
        """Start the program and return its public address.

        Startup runs as its own task, registered before the first await,
        so a concurrent ``close()`` can serialize with it instead of
        missing a half-spawned child. A second ``start()`` while one is
        running, or while a process is owned, is refused: it would
        overwrite the handles and leak the first child.
        """
        if (self._start_task is not None or self._process is not None
                or (self._close_task is not None and not self._close_task.done())):
            raise GatewayStartupError(
                "tunnel already started; create a new GatewayTunnel"
            )
        startup = asyncio.create_task(self._start())
        self._start_task = startup
        self._close_task = None
        self._closing = False
        try:
            return await asyncio.shield(startup)
        except asyncio.CancelledError:
            # Caller cancelled, or close() cancelled startup: either way
            # startup must settle (terminating any spawned child) before
            # the cancellation propagates.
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

    async def _start(self) -> str:
        program = _find_program(self.provider)
        template, pattern = _PROGRAMS[self.provider]
        # IPv6 literals need brackets in a URL.
        host = f"[{self.host}]" if ":" in self.host else self.host
        arguments = template.format(url=f"http://{host}:{self.port}")
        # Shield the spawn: if startup is cancelled while the child is
        # being created, still take ownership of it so it can be stopped
        # instead of leaking with no handle.
        spawn = asyncio.create_task(asyncio.create_subprocess_exec(
            program, *arguments.split(),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env=_program_env(),
            start_new_session=True,
        ))
        try:
            self._process = await asyncio.shield(spawn)
        except asyncio.CancelledError:
            self._process = await _await_settled(spawn)
            await self._terminate_settled()
            raise
        try:
            address = await asyncio.wait_for(
                self._read_address(self._process.stdout, pattern), START_TIMEOUT
            )
        except asyncio.TimeoutError:
            address = None
        except BaseException:
            await self._terminate_settled()
            raise
        if address is None:
            await self._terminate_settled()
            # Not its output: ngrok repeats a rejected authtoken there.
            raise GatewayStartupError(
                f"{self.provider} gave no public address (it ended, or took more than "
                f"{START_TIMEOUT:g} seconds). To see why, run: {self.provider} {arguments}"
            )
        self._reader = asyncio.create_task(self._drain(self._process.stdout))
        return address

    async def close(self) -> None:
        """End the program. Safe to call more than once, or concurrently.

        Serializes with an in-progress ``start()``: startup is cancelled
        and awaited first, so a child whose creation finishes after
        shutdown began is still stopped. Termination runs as its own
        task behind a shield, so cancelling the caller cannot abandon a
        live child — ownership is released only once the child has
        exited, and a later ``close()`` joins the same task.
        """
        if asyncio.current_task() is self._start_task:
            # Startup's own cleanup: _close() is waiting for this task,
            # so joining _close_task would deadlock. Terminate directly.
            await self._terminate_settled()
            return
        if self._close_task is None:
            self._closing = True
            self._close_task = asyncio.create_task(self._close())
        await asyncio.shield(self._close_task)

    async def _close(self) -> None:
        # Wait for startup only, not the task that called start(): that
        # caller's cleanup may join this close, and waiting for the
        # whole caller would deadlock both sides.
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
        """End the program, releasing ownership only after it exits.

        Stdout keeps draining until the process is gone: a child that
        ignores SIGTERM and keeps writing would otherwise fill the pipe
        and block the post-kill wait.
        """
        process = self._process
        if process is None:
            return
        self._closing = True
        if self._reader is None and process.stdout is not None:
            # Startup cleanup runs before start() created the reader.
            self._reader = asyncio.create_task(self._drain(process.stdout))
        try:
            for force in (False, True):
                if process.returncode is not None:
                    break
                self._signal(process, force)
                try:
                    await asyncio.wait_for(process.wait(), STOP_TIMEOUT)
                    break
                except asyncio.TimeoutError:
                    continue
        finally:
            self._process = None
            if self._reader is not None:
                self._reader.cancel()
                try:
                    await self._reader
                except asyncio.CancelledError:
                    pass
                self._reader = None

    @staticmethod
    def _signal(process: asyncio.subprocess.Process, force: bool) -> None:
        """Stop the program and its children: ``ngrok`` may be a script that runs the real one."""
        with contextlib.suppress(ProcessLookupError, PermissionError):
            if os.name == "posix":
                os.killpg(process.pid, signal.SIGKILL if force else signal.SIGTERM)
            else:
                process.kill()

    @staticmethod
    async def _read_address(output: asyncio.StreamReader, pattern: "re.Pattern[str]") -> Optional[str]:
        while line := await output.readline():
            if match := pattern.search(line.decode(errors="replace")):
                return match.group(1)
        return None

    async def _drain(self, output: asyncio.StreamReader) -> None:
        """Keep reading, or the program stops once the pipe is full."""
        while await output.read(65536):
            pass
        if not self._closing:
            logger.warning("%s has ended, so the public address no longer works", self.provider)
