"""Run best-effort Python work after the CLI has exited."""

import os
import subprocess
import sys

# ``python -c`` puts the working directory first on sys.path, where a user's
# own ``json.py`` would shadow the standard library.
_DROP_CWD = "import sys; sys.path[:1] == [''] and sys.path.pop(0); "


def spawn_detached_python(code: str, *args: str) -> bool:
    """Start ``code`` in a detached Python process and return without waiting.

    ``sys`` is already imported for ``code``, and ``args`` arrive in
    ``sys.argv[1:]``. The process inherits the environment and working
    directory and has no terminal. Returns ``False`` when it could not start.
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
    try:
        subprocess.Popen(
            [sys.executable, "-c", _DROP_CWD + code, *args],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            **kwargs,
        )
    except Exception:
        return False
    return True
