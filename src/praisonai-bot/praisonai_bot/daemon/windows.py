"""
Windows service management for PraisonAI bots.

Uses Scheduled Task for per-user on-login start.
Falls back to Startup folder shortcut if the user's account lacks privileges.
"""

from __future__ import annotations

import logging
import os
import subprocess
from typing import Any, Dict

logger = logging.getLogger(__name__)

TASK_NAME = "PraisonAIGateway"

# Fatal-config exit code (EX_CONFIG) the gateway runtime emits to signal
# "do not restart me" (see praisonaiagents.gateway.protocols). Matches
# GATEWAY_FATAL_CONFIG_EXIT_CODE.
GATEWAY_FATAL_CONFIG_EXIT_CODE = 78


def _python_executable() -> str:
    """Get the Python executable path."""
    from . import service_python
    return service_python()


def _startup_folder() -> str:
    """Get the Windows startup folder path.

    ``APPDATA`` is read from the environment directly rather than relying on
    ``os.path.expandvars``, which only expands ``%VAR%`` syntax on Windows.
    The expandvars form is kept as the fallback so behaviour on Windows with
    APPDATA set is unchanged.
    """
    appdata = os.environ.get("APPDATA")
    if appdata:
        return os.path.join(
            appdata, "Microsoft", "Windows", "Start Menu", "Programs", "Startup"
        )
    return os.path.expandvars(r"%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup")


def _startup_folder_is_usable(folder: str) -> bool:
    """True only when the ``%VAR%`` placeholders actually expanded.

    ``os.path.expandvars`` expands ``%VAR%`` only on Windows, and even there
    leaves the text untouched when the variable is unset. Writing to the
    unexpanded string creates a directory literally named ``%APPDATA%``
    relative to the current directory -- inside the repository when tests run
    there -- and that path is invalid on Windows, so committing it breaks
    checkout for everyone.
    """
    return "%" not in folder


def _startup_script_path() -> str:
    """Get the startup script path."""
    return os.path.join(_startup_folder(), f"{TASK_NAME}.cmd")


def _generate_startup_script(config_path: str) -> str:
    """Generate a startup script for the bot."""
    from . import service_config_path, service_praisonai_home
    python = _python_executable()
    abs_config = service_config_path(config_path)
    praisonai_home_env = service_praisonai_home()
    praisonai_home_line = (
        f'set "PRAISONAI_HOME={praisonai_home_env}"\n' if praisonai_home_env else ""
    )

    return f"""@echo off
REM PraisonAI Bot Startup Script
{praisonai_home_line}cd /d "{os.path.dirname(abs_config)}"
"{python}" -m praisonai_bot gateway start --config "{abs_config}"
REM Honour the gateway fatal-config exit code (78, EX_CONFIG): do NOT relaunch
REM on a fatally broken config, otherwise a bad edit crash-loops forever.
if "%ERRORLEVEL%"=="{GATEWAY_FATAL_CONFIG_EXIT_CODE}" (
    echo PraisonAI gateway stopped: fatal config error {GATEWAY_FATAL_CONFIG_EXIT_CODE}. Fix the config and re-start.
    exit /b 0
)
"""


def _create_scheduled_task(config_path: str) -> Dict[str, Any]:
    """Create a Windows Scheduled Task for the bot.

    The task points at the generated ``.cmd`` wrapper rather than an inline
    ``cmd /c "<python> ... & if %ERRORLEVEL% ..."`` string. Inlining forced a
    nested double-quote boundary (the python/config paths are themselves quoted
    by ``list2cmdline``) that ``schtasks``/``cmd.exe`` can misparse for common
    paths under ``C:\\Program Files`` — splitting the config path or failing to
    start. The wrapper script owns the fatal-config exit-78 translation with a
    single, well-formed quoting level and is reused for both install paths.
    """
    startup_folder = _startup_folder()
    if not _startup_folder_is_usable(startup_folder):
        # Guarded before the write: this path creates the wrapper script first
        # and only then calls schtasks, so off Windows it would leave a literal
        # "%APPDATA%\..." directory behind before failing.
        raise RuntimeError(
            "startup folder path still contains an unexpanded variable "
            f"({startup_folder!r}); refusing to create it."
        )
    os.makedirs(startup_folder, exist_ok=True)
    script_path = _startup_script_path()
    with open(script_path, "w") as f:
        f.write(_generate_startup_script(config_path))

    # /TR is a single quoted path to the wrapper — no nested quoting hazard.
    task_command = subprocess.list2cmdline([script_path])

    # Build schtasks command
    cmd = [
        "schtasks", "/Create",
        "/TN", TASK_NAME,
        "/SC", "ONLOGON",
        "/TR", task_command,
        "/RL", "LIMITED",
        "/F"  # Force overwrite if exists
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        logger.info(f"Scheduled task created: {result.stdout}")
        return {"ok": True, "message": f"Scheduled task '{TASK_NAME}' created successfully"}
    except subprocess.CalledProcessError as e:
        logger.error(f"Failed to create scheduled task: {e.stderr}")
        return {"ok": False, "error": f"schtasks failed: {e.stderr.strip()}"}
    except Exception as e:
        logger.error(f"Unexpected error creating scheduled task: {e}")
        return {"ok": False, "error": str(e)}


def _create_startup_folder_entry(config_path: str) -> Dict[str, Any]:
    """Create a startup folder entry as fallback."""
    try:
        startup_folder = _startup_folder()
        if not _startup_folder_is_usable(startup_folder):
            return {
                "ok": False,
                "error": (
                    "startup folder path still contains an unexpanded variable "
                    f"({startup_folder!r}); refusing to create it. This happens "
                    "off Windows, or when APPDATA is unset."
                ),
            }
        os.makedirs(startup_folder, exist_ok=True)
        
        script_content = _generate_startup_script(config_path)
        script_path = _startup_script_path()
        
        with open(script_path, "w") as f:
            f.write(script_content)
        
        logger.info(f"Startup script created: {script_path}")
        return {"ok": True, "message": f"Startup script created at {script_path}"}
    except Exception as e:
        logger.error(f"Failed to create startup script: {e}")
        return {"ok": False, "error": str(e)}


def install(config_path: str = "bot.yaml", **kwargs: Any) -> Dict[str, Any]:
    """Install the bot as a Windows service/startup item."""
    from . import check_service_python
    error = check_service_python(config_path)
    if error:
        return {"ok": False, "error": error}
    # Try Scheduled Task first (more robust)
    task_result = _create_scheduled_task(config_path)
    if task_result["ok"]:
        return task_result
    
    # Fall back to Startup folder
    logger.warning("Scheduled task creation failed, trying startup folder")
    startup_result = _create_startup_folder_entry(config_path)
    
    if startup_result["ok"]:
        startup_result["message"] += " (fallback method - starts on next login)"
        return startup_result
    
    # Both methods failed
    return {
        "ok": False,
        "error": f"Both methods failed. Task: {task_result['error']}. Startup: {startup_result['error']}"
    }


class _SkipStartupRemoval(Exception):
    """Internal: startup-script removal is not applicable here."""


def uninstall() -> Dict[str, Any]:
    """Uninstall the Windows service/startup item."""
    results = []
    success_count = 0
    
    # Try to remove scheduled task
    try:
        cmd = ["schtasks", "/Delete", "/TN", TASK_NAME, "/F"]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        results.append(f"Scheduled task removed: {result.stdout.strip()}")
        success_count += 1
    except subprocess.CalledProcessError as e:
        if "cannot find the file" in e.stderr.lower() or "does not exist" in e.stderr.lower():
            results.append("Scheduled task was not installed")
        else:
            results.append(f"Failed to remove scheduled task: {e.stderr.strip()}")
    except Exception as e:
        results.append(f"Error removing scheduled task: {str(e)}")
    
    # Try to remove startup script
    try:
        if not _startup_folder_is_usable(_startup_folder()):
            results.append(
                "Startup script location unresolved (unexpanded variable); skipped"
            )
            raise _SkipStartupRemoval
        script_path = _startup_script_path()
        if os.path.exists(script_path):
            os.remove(script_path)
            results.append(f"Startup script removed: {script_path}")
            success_count += 1
        else:
            results.append("Startup script was not installed")
    except Exception as e:
        results.append(f"Error removing startup script: {str(e)}")
    
    if success_count > 0:
        return {"ok": True, "message": "; ".join(results)}
    else:
        return {"ok": False, "error": "Nothing to uninstall or all operations failed: " + "; ".join(results)}


def get_status() -> Dict[str, Any]:
    """Get the status of the Windows service/startup item."""
    status = {
        "installed": False,
        "running": False,
        "platform": "windows",
        "methods": []
    }
    
    # Check scheduled task
    try:
        cmd = ["schtasks", "/Query", "/TN", TASK_NAME]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        if TASK_NAME in result.stdout:
            status["installed"] = True
            status["methods"].append("scheduled_task")
    except subprocess.CalledProcessError:
        # Task doesn't exist
        pass
    except Exception as e:
        status["error"] = f"Error checking scheduled task: {str(e)}"
    
    # Check startup script
    script_path = _startup_script_path()
    if os.path.exists(script_path):
        status["installed"] = True
        status["methods"].append("startup_script")
    
    # Check if bot process is running (simplified check)
    try:
        # Look for praisonai bot processes
        cmd = ["tasklist", "/FI", "IMAGENAME eq python.exe", "/FO", "CSV"]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        if "praisonai bot" in result.stdout or "praisonai.exe" in result.stdout:
            status["running"] = True
    except Exception:
        # Can't determine if running
        pass
    
    return status


def restart() -> Dict[str, Any]:
    """Restart the Windows scheduled task (end then run).

    The task is registered ``ONLOGON`` rather than as an always-running
    service, so a graceful in-process drain is driven by the gateway itself
    on stop. Returns ``ok: False`` when the task is not installed so the CLI
    can fall back to a direct drain + relaunch.
    """
    try:
        query = subprocess.run(
            ["schtasks", "/Query", "/TN", TASK_NAME],
            capture_output=True, text=True,
        )
        if query.returncode != 0 or TASK_NAME not in query.stdout:
            return {"ok": False, "error": "Scheduled task not installed"}
        # Stop the running task first. If /End fails while the old gateway is
        # still active, relaunching would collide on the PID lock / port or
        # start a duplicate channel consumer, so abort instead (#3161).
        end = subprocess.run(
            ["schtasks", "/End", "/TN", TASK_NAME], capture_output=True, text=True,
        )
        if end.returncode != 0:
            return {
                "ok": False,
                "error": f"schtasks /End failed: {end.stderr.strip()}",
            }
        result = subprocess.run(
            ["schtasks", "/Run", "/TN", TASK_NAME], capture_output=True, text=True,
        )
        if result.returncode == 0:
            return {"ok": True, "message": f"Scheduled task '{TASK_NAME}' restarted"}
        return {"ok": False, "error": f"schtasks failed: {result.stderr.strip()}"}
    except FileNotFoundError:
        return {"ok": False, "error": "schtasks not found."}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def get_logs(lines: int = 50) -> str:
    """Get logs for the Windows service (limited functionality)."""
    # Windows doesn't have a unified log system like systemd/launchd
    # This is a placeholder for future implementation
    return f"Log viewing not yet implemented for Windows. Check Event Viewer for system logs."
