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

from .auth import (
    GatewayStartupError,
    WeakGatewaySecretError,
    assert_gateway_secret_strong,
    check_operator_tokens,
)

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


def _target_host(bind_host: str) -> Optional[str]:
    """Where the program reaches a gateway bound to ``bind_host``, or ``None``."""
    if bind_host in ("", "0.0.0.0", "localhost"):
        return "127.0.0.1"
    if bind_host == "::":
        return "::1"  # an IPv6 wildcard may not accept IPv4
    try:
        return bind_host if ipaddress.ip_address(bind_host).is_loopback else None
    except ValueError:
        return None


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
    check_operator_tokens(config.auth_scopes, config.auth_token)
    if config.ssl_cert or config.ssl_key:
        raise GatewayStartupError(
            "A tunnel cannot be used with ssl_cert/ssl_key: it connects to the gateway "
            "over local HTTP and serves HTTPS itself. Remove the tunnel, or both ssl settings."
        )
    if _target_host(config.bind_host or "") is None:
        raise GatewayStartupError(
            f"A tunnel connects to a loopback address, where a gateway bound to "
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


class GatewayTunnel:
    """Runs ``cloudflared`` or ``ngrok`` for the gateway on a local port."""

    def __init__(self, provider: str, port: int, bind_host: str = "127.0.0.1"):
        self.provider = provider
        self.port = port
        self.host = _target_host(bind_host) or "127.0.0.1"
        self._process: Optional[asyncio.subprocess.Process] = None
        self._reader: Optional[asyncio.Task] = None

    async def start(self) -> str:
        """Start the program and return its public address."""
        program = _find_program(self.provider)
        template, pattern = _PROGRAMS[self.provider]
        host = f"[{self.host}]" if ":" in self.host else self.host
        arguments = template.format(url=f"http://{host}:{self.port}")
        self._process = await asyncio.create_subprocess_exec(
            program, *arguments.split(),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env=_program_env(),
            start_new_session=True,
        )
        try:
            address = await asyncio.wait_for(
                self._read_address(self._process.stdout, pattern), START_TIMEOUT
            )
        except asyncio.TimeoutError:
            address = None
        except BaseException:
            await self.close()
            raise
        if address is None:
            await self.close()
            # Not its output: ngrok repeats a rejected authtoken there.
            raise GatewayStartupError(
                f"{self.provider} gave no public address (it ended, or took more than "
                f"{START_TIMEOUT:g} seconds). To see why, run: {self.provider} {arguments}"
            )
        self._reader = asyncio.create_task(self._drain(self._process.stdout))
        return address

    async def close(self) -> None:
        """End the program. Safe to call more than once."""
        process, self._process = self._process, None
        reader, self._reader = self._reader, None
        if reader is not None:
            reader.cancel()
        if process is None:
            return
        for force in (False, True):
            if process.returncode is not None:
                return
            self._signal(process, force)
            try:
                await asyncio.wait_for(process.wait(), STOP_TIMEOUT)
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                if process.returncode is None:
                    self._signal(process, True)
                raise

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
        logger.warning("%s has ended, so the public address no longer works", self.provider)
