"""Path validation for async jobs agent file references."""

from __future__ import annotations

import inspect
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

    root = os.environ.get("PRAISONAI_JOBS_AGENT_ROOT") or os.getcwd()

    from praisonaiagents.tools.path_safety import resolve_inside

    # The loader opens agent_file literally, relative to the cwd: judge
    # that exact pathname (expand=False, no normpath folding of "link/.."
    # before symlink resolution), not a root-relative reinterpretation.
    candidate = (
        agent_file if os.path.isabs(agent_file) else os.path.join(os.getcwd(), agent_file)
    )
    try:
        if "expand" in inspect.signature(resolve_inside).parameters:
            resolve_inside(root, candidate, expand=False)
        else:
            # SDK releases the wrapper still allows predate expand=False;
            # judge the literal pathname directly instead of crashing.
            resolved = os.path.realpath(candidate)
            root_resolved = os.path.realpath(os.path.abspath(root))
            if resolved != root_resolved and not resolved.startswith(
                root_resolved.rstrip(os.sep) + os.sep
            ):
                raise ValueError("agent_file escapes the jobs root")
    except ValueError:
        root_resolved = os.path.realpath(os.path.abspath(root))
        raise ValueError(
            f"agent_file must be within PRAISONAI_JOBS_AGENT_ROOT ({root_resolved})"
        ) from None
    return agent_file
