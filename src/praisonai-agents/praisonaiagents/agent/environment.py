"""Environment grounding for the agent system prompt.

``rules=`` tells an agent what a project's written instructions say; nothing
tells it *when*, *where* or *on what* it is running. Without that, a model
guesses today's date from its training cut-off, resolves relative paths against
nothing, assumes the wrong branch and emits the wrong shell syntax — each of
which costs a discovery turn the runtime could have answered for free.

:func:`build_environment_block` builds the small, deterministic block that
fills the gap. Every input that varies between machines is a parameter, so the
tests pin the exact text and the caller only adds the block when the agent was
created with ``environment=True``.
"""

from __future__ import annotations

import os
import platform
import subprocess
from datetime import datetime

# A git lookup must never make a turn wait: a repository on a slow mount, or a
# PATH without git, answers "no repository" after this bound.
GIT_TIMEOUT_SECONDS = 1.0

# ``git -C`` still reads these from the environment, and they point git at a
# different repository than the one being reported. Dropped from the child env
# so the block describes the directory it names.
_GIT_LOCATION_VARIABLES = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_COMMON_DIR",
    "GIT_INDEX_FILE",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_NAMESPACE",
)


def _git_env() -> dict[str, str]:
    """The process environment without the variables that relocate the repository."""
    return {
        name: value
        for name, value in os.environ.items()
        if name not in _GIT_LOCATION_VARIABLES
    }


def _git_output(cwd: str, args: list[str]) -> str | None:
    """stdout of one ``git -C cwd`` call, or None when git is absent or says no."""
    try:
        completed = subprocess.run(
            ["git", "-C", cwd, *args],
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_SECONDS,
            check=False,
            env=_git_env(),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout


def _git_summary(cwd: str) -> str | None:
    """``repo (branch main, 3 modified, 1 untracked)``, or None outside a repository."""
    inside = _git_output(cwd, ["rev-parse", "--is-inside-work-tree"])
    if inside is None or inside.strip() != "true":
        return None

    branch = _git_output(cwd, ["branch", "--show-current"])
    status = _git_output(cwd, ["status", "--porcelain", "--untracked-files=all"])

    # A failed lookup is not an empty one: an empty branch is a detached HEAD,
    # and an empty status is a clean tree. Saying "clean" when git timed out
    # would ground the model in the opposite of the truth.
    if branch is None:
        parts = ["branch unknown"]
    elif branch.strip():
        parts = [f"branch {branch.strip()}"]
    else:
        parts = ["detached HEAD"]

    if status is None:
        parts.append("status unavailable")
    else:
        modified = 0
        untracked = 0
        for line in status.splitlines():
            if line.startswith("??"):
                untracked += 1
            elif line.strip():
                modified += 1
        if modified:
            parts.append(f"{modified} modified")
        if untracked:
            parts.append(f"{untracked} untracked")
    return "repo (" + ", ".join(parts) + ")"


def build_environment_block(
    *,
    cwd: str | None = None,
    now: datetime | None = None,
    system: str | None = None,
    machine: str | None = None,
    include_git: bool = True,
) -> str:
    """Return the ``<environment>`` block for the current turn.

    Args:
        cwd: Working directory to report (defaults to the process cwd).
        now: Clock to read the date from (defaults to ``datetime.now()``).
        system: OS name to report (defaults to ``platform.system()``).
        machine: Architecture to report (defaults to ``platform.machine()``).
        include_git: When False, skip the git lookup entirely.

    The date is local, without a time zone: the block states the calendar day
    the user is working in, which is what "today" means to them.
    """
    workdir = cwd or os.getcwd()
    lines = [
        "<environment>",
        f"Date: {(now or datetime.now()).strftime('%Y-%m-%d')}",
        f"Working directory: {workdir}",
    ]

    if include_git:
        git = _git_summary(workdir)
        if git:
            lines.append(f"Git: {git}")

    os_name = system or platform.system() or "unknown"
    arch = machine or platform.machine()
    lines.append(f"Platform: {os_name} ({arch})" if arch else f"Platform: {os_name}")
    lines.append("</environment>")
    return "\n".join(lines)
