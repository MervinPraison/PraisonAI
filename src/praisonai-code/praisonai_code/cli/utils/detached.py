"""Run best-effort Python work after the CLI has exited."""

import os
import subprocess
import sys
from typing import Optional

# ``python -c`` puts the working directory first on sys.path, where a user's
# own ``json.py`` would shadow the standard library.
_DROP_CWD = "import sys; sys.path[:1] == [''] and sys.path.pop(0); "


def spawn_detached_python(code: str, *args: str, cwd: Optional[str] = None) -> bool:
    """Start ``code`` in a detached Python process and return without waiting.

    ``sys`` is already imported for ``code``, and ``args`` arrive in
    ``sys.argv[1:]``. The process has no terminal, inherits the environment,
    and runs in ``cwd`` (default: the current directory). Returns ``False``
    when it could not start.
    """
    if not sys.executable or getattr(sys, "frozen", False):
        return False
    kwargs = {}
    if os.name == "posix":
        kwargs["start_new_session"] = True
    else:  # pragma: no cover - Windows-only detach flags
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(
            subprocess, "DETACHED_PROCESS", 0
        )
    env = dict(os.environ)
    if cwd and env.get("PYTHONPATH"):
        # Relative entries would point into ``cwd`` instead of this directory.
        env["PYTHONPATH"] = os.pathsep.join(
            os.path.abspath(entry)
            for entry in env["PYTHONPATH"].split(os.pathsep) if entry
        )
    try:
        subprocess.Popen(
            [sys.executable, "-c", _DROP_CWD + code, *args],
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            **kwargs,
        )
    except Exception:
        return False
    return True
