"""Path validation for async jobs agent file references."""

from __future__ import annotations

import os
from typing import Optional

from praisonaiagents.tools.path_safety import resolve_inside


def validate_agent_file_path(agent_file: Optional[str]) -> Optional[str]:
    """Restrict agent_file to PRAISONAI_JOBS_AGENT_ROOT (default: the cwd).

    Safe by default: without an explicit root, callers can only reference
    files under the server's working directory. Operators who need a wider
    scope set PRAISONAI_JOBS_AGENT_ROOT explicitly.
    """
    if not agent_file:
        return agent_file

    root = os.environ.get("PRAISONAI_JOBS_AGENT_ROOT") or os.getcwd()
    root_resolved = os.path.realpath(os.path.abspath(root))

    error = ValueError(
        f"agent_file must be within PRAISONAI_JOBS_AGENT_ROOT ({root_resolved})"
    )
    # The job runner opens agent_file as written: relative to the cwd (not to
    # the root) and without expanding ~ or $VARS, both of which
    # resolve_inside does. Resolve that literal path first, following the
    # same symlinks the runner will, and refuse one that resolve_inside would
    # still rewrite, so the check never looks at a different file.
    literal = os.path.realpath(os.path.abspath(agent_file))
    if os.path.expanduser(os.path.expandvars(literal)) != literal:
        raise error
    try:
        resolve_inside(root_resolved, literal)
    except ValueError:
        raise error from None
    return agent_file
