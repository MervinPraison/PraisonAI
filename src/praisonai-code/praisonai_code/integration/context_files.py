"""Alias of :mod:`praisonaiagents.memory.instruction_files`, kept for its import path."""
import sys as _sys

try:
    from praisonaiagents.memory import instruction_files as _impl
    # A thread that waits while another one imports this file gets this module
    # object, not the alias, so the public names must exist here too.
    from praisonaiagents.memory.instruction_files import (  # noqa: F401
        DEFAULT_CANDIDATES,
        PathContextAttacher,
        build_subtree_context_hook,
        file_tool_matcher,
        load_context_files,
        load_context_files_for_path,
        resolve_instruction_sources,
    )
except ImportError as exc:
    import logging

    # Some callers skip this module silently when it cannot be imported.
    _message = (
        "Instruction files (AGENTS.md, CLAUDE.md, --instructions) are not loaded: "
        "upgrade praisonaiagents to a release newer than 1.15.0"
    )
    logging.getLogger(__name__).warning(_message)
    raise ImportError(_message) from exc

_sys.modules[__name__] = _impl
