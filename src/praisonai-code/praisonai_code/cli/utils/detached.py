"""Run best-effort Python work after the CLI has exited."""

import os
import subprocess
import sys
from typing import Optional

# ``python -c`` puts the working directory first on sys.path, where a user's
# own ``linecache.py`` would run during Python's start-up. 3.10 lacks ``-P``, but
# imports nothing from there before ``code`` replaces the path.
_SAFE_PATH = ["-P"] if sys.version_info >= (3, 11) else []


def spawn_detached_python(code: str, *args: str, cwd: Optional[str] = None) -> bool:
    """Start ``code`` in a detached Python process and return without waiting.

    ``sys`` is already imported for ``code``, and ``args`` arrive in
    ``sys.argv[1:]``. The process has no terminal, inherits the environment
    and this process's import path, and runs in ``cwd`` (default: the current directory). Returns ``False``
    when it could not start.
    """
    if not sys.executable or getattr(sys, "frozen", False):
        return False
    kwargs = {}
    if os.name == "posix":
        kwargs["start_new_session"] = True
    else:  # pragma: no cover - Windows-only detach flags
        # Not with DETACHED_PROCESS: Windows then ignores this flag, and a venv's
        # python.exe launcher would open a console window for the real Python.
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    env = dict(os.environ)
    # Otherwise litellm loads the first ``.env`` above ``cwd``, which the
    # caller never read and which can point its API key at another server.
    env["LITELLM_MODE"] = "PRODUCTION"
    try:
        # Zip apps and wrapper scripts add their packages to sys.path at run time,
        # and relative entries would point into ``cwd`` instead of this directory.
        path = [
            os.path.abspath(p) if os.path.exists(p) else p
            for p in sys.path if p and isinstance(p, str)
        ]
        subprocess.Popen(
            [
                sys.executable, *_SAFE_PATH, "-c",
                f"import sys; sys.path[:] = {path!r}; {code}", *args,
            ],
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
