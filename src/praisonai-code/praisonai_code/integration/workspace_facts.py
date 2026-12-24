"""Opt-in workspace facts for the ``run``, ``chat`` and ``code`` system prompt.

``--workspace-instructions`` adds the date, working directory and platform;
``--git-status`` also adds the Git branch and dirty state. Both are off by
default. The text travels on the existing ``--append-system-prompt`` channel,
so no Agent parameter, tool selection or execution branch depends on it.
"""

import os
import platform
import subprocess
from datetime import datetime
from html import escape
from typing import Optional

from praisonai_code.cli.utils.append_prompt import ENV_VAR

WORKSPACE_INSTRUCTIONS_ENV = "PRAISON_WORKSPACE_INSTRUCTIONS"
GIT_STATUS_ENV = "PRAISON_GIT_STATUS"

# ``git -C`` still honours these, and they would describe another repository.
_GIT_LOCATION_VARIABLES = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_COMMON_DIR",
    "GIT_INDEX_FILE",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_NAMESPACE",
)


def _env_opt_in(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _git_summary(cwd: str) -> Optional[str]:
    """``repo (branch main, 3 modified, 1 untracked)``, or None when unavailable."""
    env = {k: v for k, v in os.environ.items() if k not in _GIT_LOCATION_VARIABLES}
    try:
        completed = subprocess.run(
            ["git", "--no-optional-locks", "-c", "core.fsmonitor=false", "-C", cwd,
             "status", "--porcelain=v2", "--branch", "--untracked-files=all"],
            capture_output=True,
            text=True,
            errors="replace",  # branch names need not be valid UTF-8
            timeout=1.0,  # a slow mount must not hold up the prompt
            env=env,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None

    prefix = "# branch.head "
    branch = "branch unknown"
    modified = untracked = 0
    for line in completed.stdout.splitlines():
        if line.startswith(prefix):
            head = line[len(prefix):].strip()
            branch = "detached HEAD" if head == "(detached)" else f"branch {escape(head, quote=False)}"
        elif line.startswith(("1 ", "2 ", "u ")):
            modified += 1
        elif line.startswith("? "):
            untracked += 1
    parts = [branch]
    if modified:
        parts.append(f"{modified} modified")
    if untracked:
        parts.append(f"{untracked} untracked")
    return f"repo ({', '.join(parts)})"


def build_workspace_block(cwd: Optional[str] = None, *, include_git: bool = False) -> str:
    """Return the ``<workspace>`` block; git runs only when ``include_git`` is set."""
    workdir = os.path.abspath(cwd or os.getcwd())
    shown = escape(workdir.replace("\r", r"\r").replace("\n", r"\n"), quote=False)
    lines = [
        "<workspace>",
        f"Date: {datetime.now():%Y-%m-%d}",
        f"Working directory: {shown}",
    ]
    git = _git_summary(workdir) if include_git else None
    if git:
        lines.append(f"Git: {git}")
    lines.append(f"Platform: {platform.system() or 'unknown'} ({platform.machine() or 'unknown'})")
    lines.append("</workspace>")
    return "\n".join(lines)


def scope_workspace_prompt(
    ctx,
    prompt: Optional[str],
    workspace_instructions: bool = False,
    git_status: bool = False,
    *,
    cwd: Optional[str] = None,
) -> Optional[str]:
    """Append the block to ``prompt`` for the current Click invocation only.

    ``prompt`` is the resolved ``--append-system-prompt`` value. It is returned,
    and the environment left alone, when neither switch is on. Otherwise the
    previous environment value is restored when the command exits, on errors too.
    """
    # Embedded callers can invoke the callback without Click. They have no
    # cleanup hook and Typer's unresolved option defaults can be truthy.
    if ctx is None:
        return prompt
    include_git = bool(git_status) or _env_opt_in(GIT_STATUS_ENV)
    if not (include_git or workspace_instructions or _env_opt_in(WORKSPACE_INSTRUCTIONS_ENV)):
        return prompt

    previous = os.environ.get(ENV_VAR)

    def restore():
        if previous is None:
            os.environ.pop(ENV_VAR, None)
        else:
            os.environ[ENV_VAR] = previous

    ctx.call_on_close(restore)
    block = build_workspace_block(cwd, include_git=include_git)
    merged = f"{prompt}\n\n{block}" if prompt else block
    os.environ[ENV_VAR] = merged
    return merged
