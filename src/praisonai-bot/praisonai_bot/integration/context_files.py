"""The bot's view of :mod:`praisonaiagents.memory.instruction_files`, kept for its import path.

The one difference: the user-global ``AGENTS.md`` is read from ``PRAISONAI_HOME``.
Every other name is read from, and replaced in, the core module.
"""
import sys as _sys
import types as _types
from pathlib import Path
from typing import List, Optional

try:
    from praisonaiagents.memory import instruction_files as _impl
except ImportError as exc:
    import logging

    # Some callers skip this module silently when it cannot be imported.
    _message = (
        "Instruction files (AGENTS.md, CLAUDE.md, --instructions) are not loaded: "
        "upgrade praisonaiagents to a release newer than 1.15.0"
    )
    logging.getLogger(__name__).warning(_message)
    raise ImportError(_message) from exc

__all__ = [
    "DEFAULT_CANDIDATES",
    "PathContextAttacher",
    "build_subtree_context_hook",
    "file_tool_matcher",
    "load_context_files",
    "load_context_files_for_path",
    "resolve_instruction_sources",
]


def load_context_files(
    paths: Optional[List[str]] = None,
    *,
    cwd: Optional[Path] = None,
    walk_up: bool = True,
) -> str:
    """The core ``load_context_files`` with the user folder of the bot."""
    from .._paths import resolve_home_path

    return _impl.load_context_files(paths, cwd=cwd, walk_up=walk_up, user_dir=resolve_home_path())


class _CoreNames(_types.ModuleType):
    """Reads, replaces and deletes the names this module does not define in the core module."""

    def __getattr__(self, name):
        return getattr(_impl, name)

    def __setattr__(self, name, value):
        if name in ("load_context_files", "__class__") or name.startswith("__"):
            super().__setattr__(name, value)
        else:
            setattr(_impl, name, value)

    def __delattr__(self, name):
        if name == "load_context_files" or name.startswith("__"):
            super().__delattr__(name)
        else:
            delattr(_impl, name)


_sys.modules[__name__].__class__ = _CoreNames
