"""Isolated GUI desktop sandboxes for computer-use agents.

Provides two lightweight, lazy-import sandbox backends:

- :class:`DockerGuiSandbox` — Xvfb + Openbox + noVNC/WebRTC inside Docker.
- :class:`LumeVmSandbox` — macOS Apple Virtualization.framework CLI wrapper
  (``lume``) for isolated macOS and Linux VMs.

Security defaults:
- Both backends bind to ``127.0.0.1`` by default.
- Any non-loopback bind goes through the shared
  ``praisonaiagents.agent.launch_security.require_bind_token`` guard so an
  unauthenticated desktop stream is never exposed on the network.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import logging
import os
import re
import shlex
import shutil
import socket
import subprocess
import time
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

from praisonaiagents.agent.launch_security import require_bind_token
from praisonaiagents.sandbox import SandboxResult, SandboxStatus

logger = logging.getLogger(__name__)

_DISPLAY_RE = re.compile(r"^:\d{1,3}$")
_LUME_DISPLAY_RE = re.compile(r"^\d+x\d+$")
_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_HOSTNAME_RE = re.compile(
    r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)*$"
)
_MIN_GUI_PIDS = 128
_ENV_TOKEN_KEY = "PRAISONAI_GUI_SANDBOX_TOKEN"


def _has_control_or_whitespace(value: str) -> bool:
    return any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in value)


def _validate_port(name: str, port: int, *, allow_zero: bool = False) -> int:
    lo = 0 if allow_zero else 1
    if not isinstance(port, int) or isinstance(port, bool) or not (lo <= port <= 65535):
        raise ValueError(f"{name} must be an integer in {lo}..65535, got {port!r}")
    return port


def _allocate_free_loopback_port(
    bind_host: str = "127.0.0.1",
    *,
    exclude: Sequence[int] = (),
) -> int:
    """Ask the OS for an unused ephemeral TCP port on loopback."""
    excluded: Set[int] = set(exclude)
    use_v6 = ":" in bind_host and _is_loopback_host(bind_host)
    family = socket.AF_INET6 if use_v6 else socket.AF_INET
    addr = bind_host if _is_loopback_host(bind_host) else "127.0.0.1"
    for _ in range(16):
        with socket.socket(family, socket.SOCK_STREAM) as sock:
            sock.bind((addr, 0))
            port = int(sock.getsockname()[1])
        if port not in excluded and port > 0:
            return port
    raise RuntimeError("Unable to allocate a free loopback TCP port")


def _validate_lume_api_url(api_url: Optional[str]) -> Optional[str]:
    if api_url is None:
        return None
    cleaned = api_url.strip().rstrip("/")
    if not cleaned:
        return None
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"api_url must be a valid http(s) URL, got {api_url!r}")
    if not _is_loopback_host(parsed.hostname):
        raise ValueError(
            f"LumeVmSandbox refuses non-loopback api_url host {parsed.hostname!r}: "
            "bind `lume serve` to loopback (127.0.0.1, ::1, or localhost)."
        )
    return cleaned


def _validate_safe_name(label: str, value: str) -> str:
    if not isinstance(value, str) or not value or not _SAFE_NAME_RE.match(value):
        raise ValueError(
            f"{label} must match ^[A-Za-z0-9][A-Za-z0-9_.-]{{0,63}}$, got {value!r}"
        )
    return value


def _validate_image(value: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value.startswith("-")
        or _has_control_or_whitespace(value)
    ):
        raise ValueError(
            f"image must be non-empty, not start with '-', and contain no "
            f"whitespace or control characters, got {value!r}"
        )
    return value


def _validate_bind_host(value: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value.startswith("-")
        or _has_control_or_whitespace(value)
    ):
        raise ValueError(
            f"bind_host must be a valid host/IP not starting with '-', got {value!r}"
        )
    try:
        ipaddress.ip_address(value)
        return value
    except ValueError:
        pass
    if ":" in value or not _HOSTNAME_RE.match(value):
        raise ValueError(
            f"bind_host must be a valid IPv4/IPv6 address or hostname, got {value!r}"
        )
    return value


def _is_loopback_host(host: str) -> bool:
    if host in ("127.0.0.1", "::1", "localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _format_host_for_addr(host: str) -> str:
    return f"[{host}]" if ":" in host else host


def _validate_env(env: Dict[str, str]) -> None:
    if not isinstance(env, dict):
        raise ValueError(f"env must be a dict, got {type(env).__name__}")
    for key, value in env.items():
        if not isinstance(key, str) or not _ENV_KEY_RE.match(key):
            raise ValueError(
                f"env key must match ^[A-Za-z_][A-Za-z0-9_]*$, got {key!r}"
            )
        if not isinstance(value, str) or "\x00" in value:
            raise ValueError(f"env value for {key!r} must be a NUL-free string")


def _validate_lume_display(value: str) -> str:
    if not isinstance(value, str) or not _LUME_DISPLAY_RE.match(value):
        raise ValueError(f"display must match ^\\d+x\\d+$, got {value!r}")
    w_str, h_str = value.split("x", 1)
    if int(w_str) <= 0 or int(h_str) <= 0:
        raise ValueError(f"display dimensions must be positive, got {value!r}")
    return value


def _validate_shared_dirs(
    shared_dirs: Optional[Sequence[Tuple[str, str]]],
) -> Tuple[Tuple[str, str], ...]:
    validated: List[Tuple[str, str]] = []
    for entry in shared_dirs or ():
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            raise ValueError(
                f"shared_dirs entries must be (host_path, mode) pairs, got {entry!r}"
            )
        host_path, mode = entry
        if (
            not isinstance(host_path, str)
            or not host_path
            or host_path.startswith("-")
            or ":" in host_path
            or any(ord(ch) < 32 or ord(ch) == 127 for ch in host_path)
        ):
            raise ValueError(
                f"shared_dirs host_path must be non-empty, not start with '-', "
                f"and not contain ':' or control characters, got {host_path!r}"
            )
        if mode not in ("ro", "rw"):
            raise ValueError(f"shared_dirs mode must be 'ro' or 'rw', got {mode!r}")
        validated.append((host_path, mode))
    return tuple(validated)


@dataclass
class GuiDesktopConfig:
    """Configuration for an isolated Xvfb + Openbox + noVNC/WebRTC GUI sandbox."""

    image: str = "praisonai/desktop-sandbox:latest"
    display: str = ":99"
    width: int = 1280
    height: int = 800
    depth: int = 24
    bind_host: str = "127.0.0.1"
    vnc_port: int = 5900
    novnc_port: int = 6080
    webrtc_port: Optional[int] = None
    auth_token: Optional[str] = None
    window_manager: str = "openbox"
    memory_mb: int = 2048
    cpu_count: float = 2.0
    pids_limit: int = 256
    shm_size_mb: int = 512
    network_enabled: bool = False
    expose_vnc: bool = False
    env: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_image(self.image)
        _validate_bind_host(self.bind_host)
        if not _DISPLAY_RE.match(self.display):
            raise ValueError(f"display must look like ':99', got {self.display!r}")
        if self.width <= 0 or self.height <= 0 or self.depth not in (16, 24, 32):
            raise ValueError(
                f"Invalid display geometry: {self.width}x{self.height}x{self.depth}"
            )
        _validate_port("vnc_port", self.vnc_port, allow_zero=True)
        _validate_port("novnc_port", self.novnc_port, allow_zero=True)
        if self.webrtc_port is not None:
            _validate_port("webrtc_port", self.webrtc_port, allow_zero=True)
        if self.memory_mb < 256:
            raise ValueError(f"memory_mb must be >= 256, got {self.memory_mb!r}")
        if self.cpu_count <= 0:
            raise ValueError(f"cpu_count must be > 0, got {self.cpu_count!r}")
        if self.shm_size_mb < 64:
            raise ValueError(f"shm_size_mb must be >= 64, got {self.shm_size_mb!r}")
        _validate_env(self.env)

    @property
    def resolution(self) -> str:
        """Screen geometry formatted for ``Xvfb -screen 0`` (``WxHxD``)."""
        return f"{self.width}x{self.height}x{self.depth}"

    def resolve_bind_token(self, server: str = "DockerGuiSandbox") -> Optional[str]:
        """Enforce loopback-or-token bind policy via the shared launch guard."""
        token = self.auth_token or os.environ.get(_ENV_TOKEN_KEY)
        return require_bind_token(
            self.bind_host,
            token,
            server=server,
            hint=f"Pass auth_token or set {_ENV_TOKEN_KEY}",
        )


class DockerGuiSandbox:
    """Isolated Docker desktop container (Xvfb + Openbox + noVNC/WebRTC).

    All published ports bind to ``127.0.0.1`` by default. Binding a non-loopback
    interface requires an auth token validated by ``require_bind_token``.
    """

    def __init__(
        self,
        config: Optional[GuiDesktopConfig] = None,
        *,
        container_name: Optional[str] = None,
        docker_bin: str = "docker",
    ) -> None:
        base_cfg = config or GuiDesktopConfig()
        self.config = self._resolve_dynamic_ports(base_cfg)
        self._docker_bin = docker_bin
        self._container_name = (
            _validate_safe_name("container_name", container_name)
            if container_name
            else f"praisonai-gui-{uuid.uuid4().hex[:12]}"
        )
        self._container_id: Optional[str] = None
        self._is_running = False

    @staticmethod
    def _resolve_dynamic_ports(cfg: GuiDesktopConfig) -> GuiDesktopConfig:
        """Resolve any ``port=0`` entries to OS-assigned free loopback ports."""
        used: List[int] = [
            p
            for p in (cfg.vnc_port, cfg.novnc_port, cfg.webrtc_port)
            if p is not None and p > 0
        ]
        vnc_port = cfg.vnc_port
        novnc_port = cfg.novnc_port
        webrtc_port = cfg.webrtc_port

        changed = False
        if vnc_port == 0:
            vnc_port = _allocate_free_loopback_port(cfg.bind_host, exclude=used)
            used.append(vnc_port)
            changed = True
        if novnc_port == 0:
            novnc_port = _allocate_free_loopback_port(cfg.bind_host, exclude=used)
            used.append(novnc_port)
            changed = True
        if webrtc_port == 0:
            webrtc_port = _allocate_free_loopback_port(cfg.bind_host, exclude=used)
            used.append(webrtc_port)
            changed = True

        if not changed:
            return cfg
        return replace(
            cfg,
            vnc_port=vnc_port,
            novnc_port=novnc_port,
            webrtc_port=webrtc_port,
            env=dict(cfg.env),
        )

    @property
    def sandbox_type(self) -> str:
        return "docker-gui"

    @property
    def container_name(self) -> str:
        return self._container_name

    @property
    def novnc_url(self) -> str:
        host = _format_host_for_addr(self.config.bind_host)
        return f"http://{host}:{self.config.novnc_port}/vnc.html"

    @property
    def webrtc_url(self) -> Optional[str]:
        if self.config.webrtc_port is None:
            return None
        host = _format_host_for_addr(self.config.bind_host)
        return f"http://{host}:{self.config.webrtc_port}/"

    @property
    def is_available(self) -> bool:
        try:
            result = subprocess.run(
                [self._docker_bin, "version"],
                capture_output=True,
                timeout=5,
            )
            return result.returncode == 0
        except Exception as exc:
            logger.debug("DockerGuiSandbox availability check failed: %s", exc)
            return False

    def build_entrypoint_script(self, *, require_auth: Optional[bool] = None) -> str:
        """Build the container shell startup sequence for Xvfb, Openbox, and noVNC/WebRTC.

        Only permits ``-nopw`` when explicitly loopback-only (``127.0.0.1`` /
        ``::1`` / ``localhost``) AND no ``auth_token`` is configured. Otherwise
        configures ``x11vnc`` via a ``0600`` password file (``-rfbauth``) read
        from ``$PRAISONAI_GUI_AUTH_TOKEN`` and passes
        ``NEKO_MEMBER_PASSWORD="$PRAISONAI_GUI_AUTH_TOKEN"`` to ``neko``.
        """
        cfg = self.config
        display = shlex.quote(cfg.display)
        res = shlex.quote(cfg.resolution)
        wm = shlex.quote(cfg.window_manager)
        token_configured = bool(cfg.auth_token or os.environ.get(_ENV_TOKEN_KEY))
        loopback_only = _is_loopback_host(cfg.bind_host)
        use_auth = (
            (bool(require_auth) if require_auth is not None else False)
            or token_configured
            or not loopback_only
        )

        lines = [
            "set -euo pipefail",
            f"Xvfb {display} -screen 0 {res} -ac +extension GLX +render -noreset &",
            f"export DISPLAY={display}",
            f"{wm} &",
        ]
        if use_auth:
            lines.append(
                '(umask 077; x11vnc -storepasswd "$PRAISONAI_GUI_AUTH_TOKEN" /tmp/.vncpass '
                "&& chmod 600 /tmp/.vncpass) "
                f"&& x11vnc -display {display} -rfbport {cfg.vnc_port} "
                "-forever -shared -rfbauth /tmp/.vncpass &"
            )
        else:
            lines.append(
                f"x11vnc -display {display} -rfbport {cfg.vnc_port} "
                "-forever -shared -nopw &"
            )
        lines.append(
            f"websockify --web=/usr/share/novnc/ {cfg.novnc_port} "
            f"127.0.0.1:{cfg.vnc_port} &"
        )
        if cfg.webrtc_port is not None:
            if use_auth:
                lines.append(
                    'NEKO_MEMBER_PASSWORD="$PRAISONAI_GUI_AUTH_TOKEN" '
                    f"neko serve --bind 0.0.0.0:{cfg.webrtc_port} --display {display} &"
                )
            else:
                lines.append(
                    f"neko serve --bind 0.0.0.0:{cfg.webrtc_port} --display {display} &"
                )
        lines.append("wait -n")
        return "\n".join(lines)

    def build_run_command(
        self,
        *,
        detach: bool = True,
        extra_env: Optional[Dict[str, str]] = None,
    ) -> List[str]:
        """Build the ``docker run`` argument vector after enforcing the bind guard."""
        cfg = self.config
        _validate_image(cfg.image)
        _validate_bind_host(cfg.bind_host)
        _validate_env(cfg.env)
        if extra_env is not None:
            _validate_env(extra_env)

        token = cfg.resolve_bind_token(server="DockerGuiSandbox")
        host_addr = _format_host_for_addr(cfg.bind_host)

        cmd: List[str] = [self._docker_bin, "run"]
        if detach:
            cmd.append("-d")
        cmd.extend(
            [
                "--rm",
                "--name",
                self._container_name,
                "--label",
                "praisonai=gui-sandbox",
                "--memory",
                f"{cfg.memory_mb}m",
                "--cpus",
                str(cfg.cpu_count),
                "--shm-size",
                f"{cfg.shm_size_mb}m",
                "--pids-limit",
                str(max(cfg.pids_limit, _MIN_GUI_PIDS)),
                "--security-opt",
                "no-new-privileges:true",
            ]
        )

        # Port bindings — always explicitly scoped to bind_host (default 127.0.0.1).
        cmd.extend(["-p", f"{host_addr}:{cfg.novnc_port}:{cfg.novnc_port}"])
        if cfg.expose_vnc:
            cmd.extend(["-p", f"{host_addr}:{cfg.vnc_port}:{cfg.vnc_port}"])
        if cfg.webrtc_port is not None:
            cmd.extend(["-p", f"{host_addr}:{cfg.webrtc_port}:{cfg.webrtc_port}"])

        if not cfg.network_enabled:
            # Published loopback ports still require bridge networking; when
            # network_enabled=False we restrict outbound DNS and mark the container
            # for local-only use unless the user explicitly enables egress.
            cmd.extend(["--dns", "127.0.0.1"])

        merged_env: Dict[str, str] = {
            "DISPLAY": cfg.display,
            "SCREEN_WIDTH": str(cfg.width),
            "SCREEN_HEIGHT": str(cfg.height),
            "SCREEN_DEPTH": str(cfg.depth),
            "WINDOW_MANAGER": cfg.window_manager,
            "NOVNC_PORT": str(cfg.novnc_port),
            "VNC_PORT": str(cfg.vnc_port),
        }
        if cfg.webrtc_port is not None:
            merged_env["WEBRTC_PORT"] = str(cfg.webrtc_port)
        merged_env.update(cfg.env)
        if extra_env:
            merged_env.update(extra_env)
        if token:
            merged_env["PRAISONAI_GUI_AUTH_TOKEN"] = token

        for key, value in merged_env.items():
            cmd.extend(["-e", f"{key}={value}"])

        use_auth = bool(token) or not _is_loopback_host(cfg.bind_host)
        cmd.extend(
            [
                cfg.image,
                "sh",
                "-c",
                self.build_entrypoint_script(require_auth=use_auth),
            ]
        )
        return cmd

    async def start(self) -> str:
        """Start the isolated GUI desktop container and return its container id."""
        if self._is_running and self._container_id:
            return self._container_id

        docker_cmd = self.build_run_command(detach=True)
        proc = await asyncio.create_subprocess_exec(
            *docker_cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await proc.communicate()
        if proc.returncode != 0:
            err = stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"Failed to start DockerGuiSandbox: {err}")

        self._container_id = stdout.decode("utf-8", errors="replace").strip() or self._container_name
        self._is_running = True
        return self._container_id

    async def run_command(
        self,
        command: Union[str, Sequence[str]],
        *,
        timeout: float = 30.0,
        env: Optional[Dict[str, str]] = None,
    ) -> SandboxResult:
        """Execute a command inside the running GUI desktop container."""
        if not self._is_running:
            await self.start()

        execution_id = str(uuid.uuid4())
        started_at = time.time()
        target = self._container_id or self._container_name

        exec_cmd: List[str] = [
            self._docker_bin,
            "exec",
            "-e",
            f"DISPLAY={self.config.display}",
        ]
        if env:
            _validate_env(env)
            for key, value in env.items():
                exec_cmd.extend(["-e", f"{key}={value}"])
        exec_cmd.append(target)
        if isinstance(command, str):
            exec_cmd.extend(["sh", "-c", command])
        else:
            exec_cmd.extend(list(command))

        try:
            proc = await asyncio.create_subprocess_exec(
                *exec_cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
                return SandboxResult(
                    execution_id=execution_id,
                    status=SandboxStatus.TIMEOUT,
                    error=f"GUI sandbox command timed out after {timeout}s",
                    duration_seconds=timeout,
                    started_at=started_at,
                    completed_at=time.time(),
                )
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

    async def stop(self) -> None:
        """Stop and remove the running GUI container."""
        if not self._is_running and not self._container_id:
            return
        target = self._container_id or self._container_name
        try:
            proc = await asyncio.create_subprocess_exec(
                self._docker_bin,
                "rm",
                "-f",
                target,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            await proc.wait()
        finally:
            self._container_id = None
            self._is_running = False

    def get_status(self) -> Dict[str, Any]:
        return {
            "available": self.is_available,
            "type": self.sandbox_type,
            "running": self._is_running,
            "container_name": self._container_name,
            "container_id": self._container_id,
            "image": self.config.image,
            "display": self.config.display,
            "resolution": self.config.resolution,
            "bind_host": self.config.bind_host,
            "novnc_url": self.novnc_url,
            "webrtc_url": self.webrtc_url,
        }

    async def __aenter__(self) -> "DockerGuiSandbox":
        await self.start()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.stop()


class LumeVmSandbox:
    """macOS Apple Virtualization.framework VM sandbox backed by the ``lume`` CLI.

    Manages isolated macOS or Linux VMs on Apple Silicon without requiring
    Docker Desktop. Because ``lume run`` does not expose a native authenticated
    non-loopback bind flag, ``LumeVmSandbox`` enforces loopback-only binding.
    """

    def __init__(
        self,
        vm_name: str,
        *,
        os_type: str = "macos",
        image: str = "macos-sequoia-vanilla:latest",
        cpu: int = 4,
        memory_gb: int = 8,
        disk_size_gb: int = 50,
        display: str = "1280x800",
        bind_host: str = "127.0.0.1",
        vnc_port: int = 5900,
        auth_token: Optional[str] = None,
        headless: bool = True,
        shared_dirs: Optional[Sequence[Tuple[str, str]]] = None,
        lume_bin: str = "lume",
        api_url: Optional[str] = None,
    ) -> None:
        if os_type not in ("macos", "linux"):
            raise ValueError(f"os_type must be 'macos' or 'linux', got {os_type!r}")
        if (
            isinstance(cpu, bool)
            or isinstance(memory_gb, bool)
            or isinstance(disk_size_gb, bool)
            or cpu <= 0
            or memory_gb <= 0
            or disk_size_gb <= 0
        ):
            raise ValueError("cpu, memory_gb, and disk_size_gb must be positive integers")
        _validate_safe_name("vm_name", vm_name)
        _validate_image(image)
        _validate_lume_display(display)
        _validate_bind_host(bind_host)
        _validate_port("vnc_port", vnc_port, allow_zero=True)
        validated_shared = _validate_shared_dirs(shared_dirs)
        validated_api_url = _validate_lume_api_url(api_url)

        self.vm_name = vm_name
        self.os_type = os_type
        self.image = image
        self.cpu = cpu
        self.memory_gb = memory_gb
        self.disk_size_gb = disk_size_gb
        self.display = display
        self.bind_host = bind_host
        self.vnc_port = (
            _allocate_free_loopback_port(bind_host) if vnc_port == 0 else vnc_port
        )
        self.auth_token = auth_token
        self.headless = headless
        self.shared_dirs: Tuple[Tuple[str, str], ...] = validated_shared
        self._lume_bin = lume_bin
        self.api_url: Optional[str] = validated_api_url
        self._process: Optional[Any] = None
        self._is_running = False
        self._ensure_loopback_bind()

    @property
    def sandbox_type(self) -> str:
        return "lume-vm"

    @property
    def is_available(self) -> bool:
        if shutil.which(self._lume_bin) is None:
            return False
        try:
            result = subprocess.run(
                [self._lume_bin, "--version"],
                capture_output=True,
                timeout=5,
            )
            return result.returncode == 0
        except Exception as exc:
            logger.debug("LumeVmSandbox availability check failed: %s", exc)
            return False

    def _ensure_loopback_bind(self) -> None:
        _validate_bind_host(self.bind_host)
        if not _is_loopback_host(self.bind_host):
            raise ValueError(
                f"LumeVmSandbox refuses to bind non-loopback host {self.bind_host!r}: "
                "`lume run` does not expose a native authenticated non-loopback bind "
                "flag. Bind to loopback (127.0.0.1, ::1, or localhost) and expose "
                "via an authenticated SSH or reverse-proxy tunnel instead."
            )

    def build_pull_command(self) -> List[str]:
        """Build the ``lume pull`` command to clone a base VM image."""
        _validate_image(self.image)
        return [self._lume_bin, "pull", self.image, self.vm_name]

    def build_create_command(self) -> List[str]:
        """Build the ``lume create`` command for a fresh isolated VM."""
        _validate_lume_display(self.display)
        return [
            self._lume_bin,
            "create",
            self.vm_name,
            "--os",
            self.os_type,
            "--cpu",
            str(self.cpu),
            "--memory",
            f"{self.memory_gb}GB",
            "--disk-size",
            f"{self.disk_size_gb}GB",
            "--display",
            self.display,
        ]

    def build_run_command(self) -> List[str]:
        """Build the ``lume run`` command after enforcing loopback-only binding."""
        self._ensure_loopback_bind()
        validated_shared = _validate_shared_dirs(self.shared_dirs)
        cmd: List[str] = [
            self._lume_bin,
            "run",
            self.vm_name,
            "--vnc-port",
            str(self.vnc_port),
        ]
        if self.headless:
            cmd.append("--no-display")
        for host_path, mode in validated_shared:
            cmd.extend(["--shared-dir", f"{host_path}:{mode}"])
        return cmd

    def build_stop_command(self) -> List[str]:
        return [self._lume_bin, "stop", self.vm_name]

    def build_delete_command(self) -> List[str]:
        return [self._lume_bin, "delete", self.vm_name, "--force"]

    def build_clone_command(self, target_name: str) -> List[str]:
        _validate_safe_name("target_name", target_name)
        return [self._lume_bin, "clone", self.vm_name, target_name]

    def build_ssh_command(
        self,
        command: Union[str, Sequence[str]],
        *,
        user: Optional[str] = None,
    ) -> List[str]:
        target = self.vm_name
        if user is not None:
            _validate_safe_name("user", user)
            target = f"{user}@{self.vm_name}"
        if isinstance(command, str):
            remote_args = [command]
        else:
            remote_args = [shlex.join(list(command))]
        return [self._lume_bin, "ssh", target, "--", *remote_args]

    async def _run_lume(self, cmd: List[str]) -> Tuple[int, str, str]:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await proc.communicate()
        return (
            proc.returncode or 0,
            stdout.decode("utf-8", errors="replace").strip(),
            stderr.decode("utf-8", errors="replace").strip(),
        )

    async def _api_request(
        self,
        method: str,
        path: str,
        payload: Optional[Dict[str, Any]] = None,
        *,
        timeout: float = 30.0,
    ) -> Dict[str, Any]:
        """Send a loopback HTTP request to ``lume serve``."""
        if not self.api_url:
            raise RuntimeError("api_url is not configured")
        url = f"{self.api_url}{path}"
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if body is not None else {}

        def _do_req() -> Dict[str, Any]:
            req = urllib.request.Request(url, data=body, headers=headers, method=method)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace").strip()
                if not raw:
                    return {}
                try:
                    parsed = json.loads(raw)
                    return parsed if isinstance(parsed, dict) else {"result": parsed}
                except json.JSONDecodeError:
                    return {"raw": raw}

        return await asyncio.to_thread(_do_req)

    async def start(self) -> Dict[str, Any]:
        """Start the Lume VM without blocking on foreground ``lume run``.

        Uses ``lume serve`` HTTP API when ``api_url`` is configured; otherwise
        spawns ``lume run`` detached (``start_new_session=True``) and stores the
        handle in ``self._process`` for clean teardown on ``stop()``.
        """
        if self._is_running:
            return self.get_status()

        self._ensure_loopback_bind()
        if self.api_url:
            payload: Dict[str, Any] = {
                "noDisplay": self.headless,
                "vncPort": self.vnc_port,
            }
            if self.shared_dirs:
                payload["sharedDirectories"] = [
                    {"hostPath": hp, "readOnly": (mode == "ro")}
                    for hp, mode in self.shared_dirs
                ]
            await self._api_request("POST", f"/lume/vms/{self.vm_name}/run", payload)
            self._is_running = True
            return self.get_status()

        cmd = self.build_run_command()
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        # Never block on proc.communicate() while `lume run` is alive in the foreground.
        # Only inspect output if the process immediately exited with a non-zero status.
        if proc.returncode is not None and proc.returncode != 0:
            out_b, err_b = await proc.communicate()
            err = err_b.decode("utf-8", errors="replace").strip()
            out = out_b.decode("utf-8", errors="replace").strip()
            raise RuntimeError(
                f"Failed to start LumeVmSandbox {self.vm_name!r}: {err or out or f'rc={proc.returncode}'}"
            )
        self._process = proc
        self._is_running = True
        return self.get_status()

    async def stop(self) -> None:
        """Stop the Lume VM and terminate any detached ``lume run`` process."""
        if not self._is_running and self._process is None:
            return
        try:
            if self.api_url:
                await self._api_request("POST", f"/lume/vms/{self.vm_name}/stop", {})
            else:
                await self._run_lume(self.build_stop_command())
        finally:
            proc = self._process
            self._process = None
            if proc is not None and proc.returncode is None:
                try:
                    terminate = getattr(proc, "terminate", None)
                    if callable(terminate):
                        terminate()
                    else:
                        proc.kill()
                    await asyncio.wait_for(proc.wait(), timeout=3.0)
                except asyncio.TimeoutError:
                    proc.kill()
                    await proc.wait()
                except Exception as exc:
                    logger.debug("Cleanup of detached lume process failed: %s", exc)
            self._is_running = False

    async def clone(
        self,
        target_name: str,
        *,
        vnc_port: int = 0,
    ) -> "LumeVmSandbox":
        """Clone this VM into a new isolated ``LumeVmSandbox`` named ``target_name``."""
        _validate_safe_name("target_name", target_name)
        if self.api_url:
            await self._api_request(
                "POST",
                "/lume/vms/clone",
                {"name": self.vm_name, "newName": target_name},
            )
        else:
            rc, out, err = await self._run_lume(self.build_clone_command(target_name))
            if rc != 0:
                raise RuntimeError(
                    f"Failed to clone LumeVmSandbox {self.vm_name!r} -> {target_name!r}: {err or out}"
                )
        return LumeVmSandbox(
            target_name,
            os_type=self.os_type,
            image=self.image,
            cpu=self.cpu,
            memory_gb=self.memory_gb,
            disk_size_gb=self.disk_size_gb,
            display=self.display,
            bind_host=self.bind_host,
            vnc_port=vnc_port,
            auth_token=self.auth_token,
            headless=self.headless,
            shared_dirs=self.shared_dirs,
            lume_bin=self._lume_bin,
            api_url=self.api_url,
        )

    async def fork(self, target_name: Optional[str] = None) -> "LumeVmSandbox":
        """Fork this VM into a fresh clone (auto-naming when ``target_name`` is omitted)."""
        name = target_name or f"{self.vm_name[:48]}-fork-{uuid.uuid4().hex[:6]}"
        return await self.clone(name)

    async def run_command(
        self,
        command: Union[str, Sequence[str]],
        *,
        timeout: float = 30.0,
        user: Optional[str] = None,
    ) -> SandboxResult:
        """Execute a command inside the running Lume VM via ``lume ssh``."""
        if not self._is_running:
            await self.start()

        execution_id = str(uuid.uuid4())
        started_at = time.time()
        ssh_cmd = self.build_ssh_command(command, user=user)

        try:
            proc = await asyncio.create_subprocess_exec(
                *ssh_cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
                return SandboxResult(
                    execution_id=execution_id,
                    status=SandboxStatus.TIMEOUT,
                    error=f"Lume VM command timed out after {timeout}s",
                    duration_seconds=timeout,
                    started_at=started_at,
                    completed_at=time.time(),
                )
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

    async def delete(self) -> None:
        """Stop (if needed) and delete the Lume VM."""
        if self._is_running or self._process is not None:
            await self.stop()
        rc, out, err = await self._run_lume(self.build_delete_command())
        if rc != 0:
            raise RuntimeError(f"Failed to delete LumeVmSandbox {self.vm_name!r}: {err or out}")

    def get_status(self) -> Dict[str, Any]:
        return {
            "available": self.is_available,
            "type": self.sandbox_type,
            "vm_name": self.vm_name,
            "os_type": self.os_type,
            "image": self.image,
            "running": self._is_running,
            "pid": getattr(self._process, "pid", None),
            "cpu": self.cpu,
            "memory_gb": self.memory_gb,
            "disk_size_gb": self.disk_size_gb,
            "display": self.display,
            "bind_host": self.bind_host,
            "vnc_port": self.vnc_port,
            "headless": self.headless,
            "api_url": self.api_url,
        }

    async def __aenter__(self) -> "LumeVmSandbox":
        await self.start()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.stop()


__all__ = [
    "GuiDesktopConfig",
    "DockerGuiSandbox",
    "LumeVmSandbox",
]
