"""
launchd service management for PraisonAI bots (macOS).

Generates and manages a launchd plist for always-on bots.
"""

from __future__ import annotations

import logging
import os
import subprocess
from typing import Any, Dict

logger = logging.getLogger(__name__)

LABEL = "ai.praison.bot"
PLIST_NAME = f"{LABEL}.plist"


def _launch_agents_dir() -> str:
    return os.path.expanduser("~/Library/LaunchAgents")


def _plist_path() -> str:
    return os.path.join(_launch_agents_dir(), PLIST_NAME)


def _log_dir() -> str:
    from .._paths import resolve_home_path

    d = str(resolve_home_path("logs"))
    os.makedirs(d, exist_ok=True)
    return d


def _generate_plist(config_path: str) -> str:
    """Generate a launchd plist XML for the bot."""
    from xml.sax.saxutils import escape
    from . import service_config_path, service_praisonai_home, service_python
    python = service_python()
    abs_config = service_config_path(config_path)
    praisonai_home_env = service_praisonai_home()
    working_dir = escape(os.path.dirname(abs_config) or os.getcwd())
    log_dir = escape(_log_dir())
    python = escape(python)
    from . import stop_timeout_seconds
    stop_timeout = stop_timeout_seconds(abs_config)
    praisonai_home_entry = ""
    if praisonai_home_env:
        praisonai_home_entry = (
            "\n        <key>PRAISONAI_HOME</key>\n"
            f"        <string>{escape(praisonai_home_env)}</string>"
        )

    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>{LABEL}</string>
    <key>ProgramArguments</key>
    <array>
        <string>{python}</string>
        <string>-m</string>
        <string>praisonai_bot</string>
        <string>gateway</string>
        <string>start</string>
        <string>--config</string>
        <string>{escape(abs_config)}</string>
    </array>
    <key>WorkingDirectory</key>
    <string>{working_dir}</string>
    <key>RunAtLoad</key>
    <true/>
    <!--
      Only relaunch on failure/crash, never on a clean exit (0). launchd has no
      exit-code-specific stop like systemd's RestartPreventExitStatus, so the
      gateway's fatal-config exit (78, EX_CONFIG) is bounded instead by
      ThrottleInterval + the runtime's RestartLoopGuard rather than looping
      every few seconds.
    -->
    <key>KeepAlive</key>
    <dict>
        <key>SuccessfulExit</key>
        <false/>
        <key>Crashed</key>
        <true/>
    </dict>
    <key>ThrottleInterval</key>
    <integer>30</integer>
    <!-- Allow the configured graceful drain to finish before SIGKILL (#5815). -->
    <key>ExitTimeOut</key>
    <integer>{stop_timeout}</integer>
    <key>StandardOutPath</key>
    <string>{log_dir}/bot-stdout.log</string>
    <key>StandardErrorPath</key>
    <string>{log_dir}/bot-stderr.log</string>
    <key>EnvironmentVariables</key>
    <dict>
        <key>PATH</key>
        <string>{escape(os.environ.get('PATH', '/usr/bin:/usr/local/bin'))}</string>{praisonai_home_entry}
    </dict>
</dict>
</plist>
"""


def install(config_path: str = "bot.yaml", **kwargs: Any) -> Dict[str, Any]:
    """Install the launchd agent."""
    from . import check_service_python
    error = check_service_python(config_path)
    if error:
        return {"ok": False, "error": error}
    la_dir = _launch_agents_dir()
    os.makedirs(la_dir, exist_ok=True)

    plist_content = _generate_plist(config_path)
    plist_path = _plist_path()

    with open(plist_path, "w") as f:
        f.write(plist_content)

    try:
        subprocess.run(["launchctl", "load", plist_path], check=True, capture_output=True)
        return {"ok": True, "plist_path": plist_path, "message": f"Service installed and loaded: {plist_path}"}
    except subprocess.CalledProcessError as e:
        return {"ok": False, "error": f"launchctl error: {e.stderr.decode()[:300] if e.stderr else str(e)}"}


def uninstall() -> Dict[str, Any]:
    """Unload and remove the launchd agent."""
    plist_path = _plist_path()
    try:
        subprocess.run(["launchctl", "unload", plist_path], capture_output=True)
        if os.path.exists(plist_path):
            os.remove(plist_path)
        return {"ok": True, "message": "Service removed"}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def restart() -> Dict[str, Any]:
    """Restart the launchd agent via kickstart -k (graceful re-exec)."""
    plist_path = _plist_path()
    if not os.path.exists(plist_path):
        return {"ok": False, "error": "Service not installed"}
    uid = os.getuid()
    try:
        result = subprocess.run(
            ["launchctl", "kickstart", "-k", f"gui/{uid}/{LABEL}"],
            capture_output=True, text=True,
        )
        if result.returncode == 0:
            return {"ok": True, "message": f"Service restarted: {LABEL}"}
        # Fall back to unload/load for older launchd without kickstart.
        subprocess.run(["launchctl", "unload", plist_path], capture_output=True)
        subprocess.run(["launchctl", "load", plist_path], check=True, capture_output=True)
        return {"ok": True, "message": f"Service reloaded: {LABEL}"}
    except subprocess.CalledProcessError as e:
        return {"ok": False, "error": f"launchctl error: {e.stderr.decode()[:300] if e.stderr else str(e)}"}
    except FileNotFoundError:
        return {"ok": False, "error": "launchctl not found."}


def get_status() -> Dict[str, Any]:
    """Get the status of the launchd agent."""
    plist_path = _plist_path()
    installed = os.path.exists(plist_path)

    if not installed:
        return {"installed": False, "running": False, "platform": "launchd"}

    try:
        result = subprocess.run(
            ["launchctl", "list", LABEL],
            capture_output=True, text=True,
        )
        running = result.returncode == 0
        return {"installed": True, "running": running, "platform": "launchd", "plist_path": plist_path}
    except Exception:
        return {"installed": True, "running": False, "platform": "launchd", "plist_path": plist_path}


def get_logs(lines: int = 50) -> str:
    """Get recent logs from the service."""
    log_path = os.path.join(_log_dir(), "bot-stderr.log")
    if not os.path.exists(log_path):
        return "No log file found."
    try:
        with open(log_path) as f:
            all_lines = f.readlines()
            return "".join(all_lines[-lines:])
    except Exception as e:
        return f"Error reading logs: {e}"
