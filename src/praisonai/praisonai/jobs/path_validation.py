"""Path validation for async jobs agent file references."""

from __future__ import annotations

import os
from typing import Optional


def validate_agent_file_path(agent_file: Optional[str]) -> Optional[str]:
    """Restrict agent_file to PRAISONAI_JOBS_AGENT_ROOT (default: the cwd).

    Safe by default: without an explicit root, callers can only reference
    files under the server's working directory. Operators who need a wider
    scope set PRAISONAI_JOBS_AGENT_ROOT explicitly.
    """
    if not agent_file:
        return agent_file

    from praisonaiagents.tools.path_safety import resolve_inside

    root = os.environ.get("PRAISONAI_JOBS_AGENT_ROOT") or os.getcwd()
    root_resolved = os.path.realpath(os.path.abspath(root))
    literal = os.path.realpath(agent_file)
    error = ValueError(
        f"agent_file must be within PRAISONAI_JOBS_AGENT_ROOT ({root_resolved})"
    )

    # The executor opens agent_file literally, relative to the cwd (not the
    # root). Require the shared resolver to check the same path.
    try:
        checked = resolve_inside(root_resolved, literal)
    except ValueError:
        raise error from None
    if checked != literal:
        raise error
    return agent_file
