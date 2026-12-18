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

    # The job runner opens agent_file relative to the cwd, not to the root,
    # so a relative path is made absolute against the cwd before the check.
    try:
        resolve_inside(root_resolved, os.path.abspath(agent_file))
    except ValueError:
        raise ValueError(
            f"agent_file must be within PRAISONAI_JOBS_AGENT_ROOT ({root_resolved})"
        ) from None
    return agent_file
