"""Path validation for async jobs agent file references."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional


def validate_agent_file_path(agent_file: Optional[str]) -> Optional[str]:
    """Restrict agent_file to PRAISONAI_JOBS_AGENT_ROOT (default: the cwd).

    Safe by default: without an explicit root, callers can only reference
    files under the server's working directory. Operators who need a wider
    scope set PRAISONAI_JOBS_AGENT_ROOT explicitly.
    """
    if not agent_file:
        return agent_file

    from praisonaiagents.tools import path_safety

    root = os.environ.get("PRAISONAI_JOBS_AGENT_ROOT") or os.getcwd()
    root_resolved = os.path.realpath(os.path.abspath(root))
    literal = os.path.realpath(agent_file)
    error = ValueError(
        f"agent_file must be within PRAISONAI_JOBS_AGENT_ROOT ({root_resolved})"
    )

    # The executor opens the filename literally relative to the cwd.
    resolve_literal = getattr(path_safety, "resolve_literal_inside", None)
    if resolve_literal is None:
        # Supported older Core versions expand variables. Only use that
        # helper when it will check precisely the canonical literal path.
        if os.path.expandvars(literal) != literal:
            if not Path(literal).is_relative_to(root_resolved):
                raise error
            return agent_file
        resolve_literal = path_safety.resolve_inside

    try:
        checked = resolve_literal(root_resolved, literal)
    except ValueError:
        raise error from None
    if checked != literal:
        raise error
    return agent_file
