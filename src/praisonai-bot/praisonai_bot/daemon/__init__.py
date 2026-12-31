"""
Daemon service management for PraisonAI bots.

Provides OS-level service install/uninstall/status for always-on bots.
Supports systemd (Linux) and launchd (macOS).
"""

from __future__ import annotations

import logging
import os
import platform
import re
import subprocess
import sys
import tempfile
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

# Held back beyond the gateway's own shutdown budget so its self-exit watchdog
# fires before the supervisor's SIGKILL (Issue #5815).
_SUPERVISOR_EXIT_MARGIN_S = 10.0
# Floor matching the gateway's default shutdown grace (LoopWatchdogPolicy).
_DEFAULT_SHUTDOWN_GRACE_S = 5.0


# A line break would add directives, ``"`` would end a quoted argument, and
# ``%`` is a specifier in systemd units and a variable in cmd.exe scripts.
_UNSAFE_SERVICE_PATH = re.compile(r'[\x00-\x1f\x7f"%]')


def service_config_path(config_path: str) -> str:
    """Absolute config path, checked before it is written into a service file.

    systemd, launchd and the Windows startup script all embed this path in a
    generated text file; every generator goes through this helper.
    """
    abs_path = os.path.abspath(config_path)
    if _UNSAFE_SERVICE_PATH.search(abs_path):
        raise ValueError(f"Config path cannot be used in a service file: {abs_path!r}")
    return abs_path


def service_praisonai_home() -> Optional[str]:
    """Return validated ``PRAISONAI_HOME`` when set in the environment, else ``None``.

    Checked with the same unsafe-character guard as :func:`service_config_path`
    so systemd, launchd and Windows startup files can propagate it safely.
    """
    raw = os.environ.get("PRAISONAI_HOME", "").strip()
    if not raw:
        return None
    expanded = os.path.abspath(os.path.expanduser(raw))
    if _UNSAFE_SERVICE_PATH.search(expanded):
        raise ValueError(
            f"PRAISONAI_HOME cannot be used in a service file: {expanded!r}"
        )
    return expanded


# Interpreters under these paths are caches that ``uvx`` / ``pipx run`` delete.
_DISPOSABLE_PYTHON_MARKERS = ("/.cache/uv/", "/uv/cache/", "/pipx/.cache/")


def service_python() -> str:
    """Interpreter the service runs: the one running the installer.

    A ``python3`` on PATH may be a different interpreter without the package.
    """
    return sys.executable


def check_service_python(config_path: str) -> Optional[str]:
    """Return an error if the service interpreter would fail at boot, else None."""
    python = service_python()
    if not python:
        return "Cannot determine the Python interpreter for the service."
    locations = tuple(
        os.path.normcase(path).replace("\\", "/")
        for path in (os.path.abspath(python), os.path.realpath(python))
    )
    tmp_dirs = [tempfile.gettempdir()]
    if os.name != "nt":
        tmp_dirs.extend(("/tmp", "/var/tmp"))
    tmp_prefixes = tuple(
        os.path.normcase(path).replace("\\", "/").rstrip("/") + "/"
        for directory in tmp_dirs
        for path in (directory, os.path.realpath(directory))
    )
    if any(
        path.startswith(tmp_prefixes) or any(marker in path for marker in _DISPOSABLE_PYTHON_MARKERS)
        for path in locations
    ):
        return (
            f"Refusing to install a service that runs a temporary interpreter ({python}); "
            "it can be deleted after this session. Install praisonai-bot into a "
            "persistent environment (for example a virtualenv or `pipx install`) "
            "and run the install command from there."
        )
    if not os.path.isabs(python) or _UNSAFE_SERVICE_PATH.search(python):
        return f"Python interpreter path cannot be used in a service file: {python!r}"

    cwd = os.path.dirname(service_config_path(config_path))
    if not os.path.isdir(cwd):
        return f"The service working directory does not exist: {cwd!r}"

    # Validate the actual CLI entry point without starting the gateway or
    # depending on Python-specific exports from the installer's shell.
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    try:
        proc = subprocess.run(
            [python, "-E", "-m", "praisonai_bot", "gateway", "start", "--help"],
            env=env, cwd=cwd, capture_output=True, timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        return f"Cannot run the service interpreter {python}: {e}"
    if proc.returncode != 0:
        return (
            f"{python} cannot load the praisonai_bot gateway CLI without the shell's "
            f"Python settings. Install it with `{python} -m pip install praisonai-bot` "
            "and run the install command again."
        )
    return None


def stop_timeout_seconds(config_path: str) -> int:
    """Stop deadline (seconds) the service manager should allow the gateway.

    Sized from the same drain budget the gateway will use on shutdown — a
    channel drain and a session drain, each bounded by ``drain_timeout``, plus
    the shutdown grace and an exit margin — so ``systemctl restart`` / a
    redeploy never SIGKILLs the process mid-drain (Issue #5815). Unreadable
    config falls back to the production drain window.
    """
    import math

    from ..bots._reliability import _PRODUCTION_DRAIN_SECONDS, resolve_reliability

    gw: Dict[str, Any] = {}
    try:
        from ..bots._config_compose import load_composed_yaml

        doc = load_composed_yaml(config_path) or {}
        if isinstance(doc, dict) and isinstance(doc.get("gateway"), dict):
            gw = doc["gateway"]
        if "${" in repr(gw):
            # Resolve ``${VAR}`` the way the gateway will at start: after
            # loading ~/.praisonai/.env, so the deadline tracks the real drain.
            import os
            import re

            from ..cli.features.gateway import _load_praisonai_env_file

            _load_praisonai_env_file()

            def _resolve(obj: Any) -> Any:
                if isinstance(obj, str):
                    return re.sub(r"\$\{([^}]+)\}", lambda m: os.environ.get(m.group(1), ""), obj)
                if isinstance(obj, dict):
                    return {k: _resolve(v) for k, v in obj.items()}
                return obj

            gw = _resolve(gw)
    except Exception:  # advisory — never block install on config parse
        pass

    def _num(value: Any, default: Optional[float]) -> Optional[float]:
        try:
            value = float(value)
        except (TypeError, ValueError):
            return default
        return value if math.isfinite(value) and value >= 0 else default

    try:
        drain = resolve_reliability(
            gw.get("reliability"),
            # A supervised daemon is a deployment; treat an unset host as one.
            bind_host=gw.get("host") or "0.0.0.0",
            drain_timeout=_num(gw.get("drain_timeout"), None),
        ).drain_timeout or 0.0
    except ValueError:  # bad preset name — the gateway will refuse to start
        drain = _PRODUCTION_DRAIN_SECONDS
    watchdog = gw.get("watchdog") if isinstance(gw.get("watchdog"), dict) else {}
    grace = _num(watchdog.get("shutdown_grace"), _DEFAULT_SHUTDOWN_GRACE_S)
    return int(math.ceil(2 * drain + grace + _SUPERVISOR_EXIT_MARGIN_S))


def _detect_platform() -> str:
    """Detect the current OS platform."""
    system = platform.system().lower()
    if system == "linux":
        return "systemd"
    elif system == "darwin":
        return "launchd"
    elif system == "windows":
        return "windows"
    return "unknown"


def get_daemon_status() -> Dict[str, Any]:
    """Get daemon status for the current platform."""
    plat = _detect_platform()
    if plat == "systemd":
        from .systemd import get_status
        return get_status()
    elif plat == "launchd":
        from .launchd import get_status
        return get_status()
    elif plat == "windows":
        from .windows import get_status
        return get_status()
    return {"installed": False, "running": False, "platform": plat, "error": "Unsupported platform"}


def install_daemon(config_path: str = "bot.yaml", **kwargs: Any) -> Dict[str, Any]:
    """Install the bot as an OS daemon service."""
    try:
        service_config_path(config_path)
        service_praisonai_home()
    except ValueError as e:
        return {"ok": False, "error": str(e)}
    plat = _detect_platform()
    if plat == "systemd":
        from .systemd import install
        return install(config_path=config_path, **kwargs)
    elif plat == "launchd":
        from .launchd import install
        return install(config_path=config_path, **kwargs)
    elif plat == "windows":
        from .windows import install
        return install(config_path=config_path, **kwargs)
    return {"ok": False, "error": f"Unsupported platform: {plat}"}


def restart_daemon() -> Dict[str, Any]:
    """Restart the installed bot daemon service (graceful, daemon-aware).

    Returns ``ok: False`` when no service is installed for the platform so the
    caller can fall back to a direct drain + relaunch (Issue #3161).
    """
    plat = _detect_platform()
    if plat == "systemd":
        from .systemd import restart
        return restart()
    elif plat == "launchd":
        from .launchd import restart
        return restart()
    elif plat == "windows":
        from .windows import restart
        return restart()
    return {"ok": False, "error": f"Unsupported platform: {plat}"}


def uninstall_daemon() -> Dict[str, Any]:
    """Uninstall the bot daemon service."""
    plat = _detect_platform()
    if plat == "systemd":
        from .systemd import uninstall
        return uninstall()
    elif plat == "launchd":
        from .launchd import uninstall
        return uninstall()
    elif plat == "windows":
        from .windows import uninstall
        return uninstall()
    return {"ok": False, "error": f"Unsupported platform: {plat}"}
