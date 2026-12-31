"""
systemd service management for PraisonAI bots (Linux).

Generates and manages a systemd user service unit file.
"""

from __future__ import annotations

import logging
import os
import subprocess
from typing import Any, Dict

logger = logging.getLogger(__name__)

SERVICE_NAME = "praisonai-bot"
UNIT_FILE_NAME = f"{SERVICE_NAME}.service"

# Exit-code contract the gateway runtime speaks (see
# praisonaiagents.gateway.protocols): 75 (EX_TEMPFAIL) asks the supervisor to
# restart; 78 (EX_CONFIG) is a fatal config error meaning "do not restart".
GATEWAY_FATAL_CONFIG_EXIT_CODE = 78


def _user_unit_dir() -> str:
    """Get the systemd user unit directory."""
    return os.path.expanduser("~/.config/systemd/user")


def _unit_path() -> str:
    return os.path.join(_user_unit_dir(), UNIT_FILE_NAME)


def _generate_unit(config_path: str) -> str:
    """Generate a systemd unit file for the bot."""
    from . import service_config_path, service_praisonai_home, service_python
    python = service_python().replace("\\", "\\\\")
    abs_config = service_config_path(config_path)
    praisonai_home_env = service_praisonai_home()
    working_dir = os.path.dirname(abs_config) or os.getcwd()
    from . import stop_timeout_seconds
    stop_timeout = stop_timeout_seconds(abs_config)
    praisonai_home_line = ""
    if praisonai_home_env:
        escaped_home = praisonai_home_env.replace("\\", "\\\\")
        praisonai_home_line = f'\nEnvironment="PRAISONAI_HOME={escaped_home}"'

    return f"""[Unit]
Description=PraisonAI Bot Service
After=network.target
StartLimitIntervalSec=60
StartLimitBurst=5

[Service]
# The gateway sends READY=1 once serving and WATCHDOG=1 from its event loop,
# so systemd gates start on real readiness and restarts a wedged loop (#6123).
Type=notify
NotifyAccess=main
WatchdogSec=30
WorkingDirectory={working_dir}
ExecStart="{python}" -m praisonai_bot gateway start --config "{abs_config.replace(chr(92), chr(92) * 2)}"
Restart=on-failure
RestartSec=5
SuccessExitStatus=0
RestartPreventExitStatus={GATEWAY_FATAL_CONFIG_EXIT_CODE}
# Allow the configured graceful drain to finish before SIGKILL, and signal only
# the gateway first so it can drain its own children in order (#5815).
TimeoutStopSec={stop_timeout}
KillMode=mixed
Environment=PATH={os.environ.get('PATH', '/usr/bin')}{praisonai_home_line}

[Install]
WantedBy=default.target
"""


def install(config_path: str = "bot.yaml", **kwargs: Any) -> Dict[str, Any]:
    """Install the systemd user service."""
    from . import check_service_python
    error = check_service_python(config_path)
    if error:
        return {"ok": False, "error": error}
    unit_dir = _user_unit_dir()
    os.makedirs(unit_dir, exist_ok=True)

    unit_content = _generate_unit(config_path)
    unit_path = _unit_path()

    with open(unit_path, "w") as f:
        f.write(unit_content)

    # Reload systemd and enable the service
    try:
        subprocess.run(["systemctl", "--user", "daemon-reload"], check=True, capture_output=True)
        subprocess.run(["systemctl", "--user", "enable", SERVICE_NAME], check=True, capture_output=True)
        subprocess.run(["systemctl", "--user", "start", SERVICE_NAME], check=True, capture_output=True)
        # Enable lingering so the service runs without login
        user = os.environ.get("USER", "")
        if user:
            subprocess.run(["loginctl", "enable-linger", user], capture_output=True)
        return {"ok": True, "unit_path": unit_path, "message": f"Service installed and started: {unit_path}"}
    except subprocess.CalledProcessError as e:
        return {"ok": False, "error": f"systemctl error: {e.stderr.decode()[:300] if e.stderr else str(e)}"}
    except FileNotFoundError:
        return {"ok": False, "error": "systemctl not found. Is systemd available?"}


def uninstall() -> Dict[str, Any]:
    """Stop and remove the systemd user service."""
    unit_path = _unit_path()
    try:
        subprocess.run(["systemctl", "--user", "stop", SERVICE_NAME], capture_output=True)
        subprocess.run(["systemctl", "--user", "disable", SERVICE_NAME], capture_output=True)
        if os.path.exists(unit_path):
            os.remove(unit_path)
        subprocess.run(["systemctl", "--user", "daemon-reload"], capture_output=True)
        return {"ok": True, "message": "Service removed"}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def restart() -> Dict[str, Any]:
    """Restart the systemd user service (graceful; unit config drives drain)."""
    if not os.path.exists(_unit_path()):
        return {"ok": False, "error": "Service not installed"}
    try:
        subprocess.run(
            ["systemctl", "--user", "restart", SERVICE_NAME],
            check=True, capture_output=True,
        )
        return {"ok": True, "message": f"Service restarted: {SERVICE_NAME}"}
    except subprocess.CalledProcessError as e:
        return {"ok": False, "error": f"systemctl error: {e.stderr.decode()[:300] if e.stderr else str(e)}"}
    except FileNotFoundError:
        return {"ok": False, "error": "systemctl not found. Is systemd available?"}


def get_status() -> Dict[str, Any]:
    """Get the status of the systemd service."""
    unit_path = _unit_path()
    installed = os.path.exists(unit_path)

    if not installed:
        return {"installed": False, "running": False, "platform": "systemd"}

    try:
        result = subprocess.run(
            ["systemctl", "--user", "is-active", SERVICE_NAME],
            capture_output=True, text=True,
        )
        running = result.stdout.strip() == "active"
        return {"installed": True, "running": running, "platform": "systemd", "unit_path": unit_path}
    except Exception:
        return {"installed": True, "running": False, "platform": "systemd", "unit_path": unit_path}


def get_logs(lines: int = 50) -> str:
    """Get recent logs from the service."""
    try:
        result = subprocess.run(
            ["journalctl", "--user", "-u", SERVICE_NAME, "-n", str(lines), "--no-pager"],
            capture_output=True, text=True,
        )
        return result.stdout
    except Exception as e:
        return f"Error fetching logs: {e}"
