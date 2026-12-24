"""Path containment helpers for tool and context safety."""

from __future__ import annotations

import contextlib
import os
import re
from contextvars import ContextVar
from typing import Callable, Iterable, List, Optional, Tuple

# Whether the agent's read rules allow one file. Set for the duration of a read
# tool call; ``None`` when no rules apply.
read_filter: ContextVar[Optional[Callable[[str], bool]]] = ContextVar("praisonai_read_filter", default=None)


@contextlib.contextmanager
def read_filter_scope(allowed: Optional[Callable[[str], bool]]):
    """Apply *allowed* to the files that searches find until the block ends."""
    token = read_filter.set(allowed)
    try:
        yield
    finally:
        read_filter.reset(token)


def may_read(path: str) -> bool:
    """Return whether a search may open *path*, a file it found by itself."""
    allowed = read_filter.get()
    return allowed is None or allowed(path)


def skip_globs(files: Iterable[str], root: str) -> Tuple[List[str], int]:
    """Return ``!`` globs for the *files* under *root* that :func:`may_read` refuses, and their number.

    For search programs that take gitignore-style globs relative to the current
    directory. A folder without any other of *files* gets one glob, which keeps
    the command line short. *files* is not consumed when no rules apply.
    """
    if read_filter.get() is None:
        return [], 0
    refused = []
    kept = {root, os.path.dirname(root)}  # folders that hold a readable file
    for file in files:
        if not may_read(file):
            refused.append(file)
            continue
        while (file := os.path.dirname(file)) not in kept:
            kept.add(file)

    def _top(path: str) -> str:
        while (parent := os.path.dirname(path)) not in kept:
            path = parent
        return os.path.relpath(path).replace(os.sep, "/")

    return ["!/" + re.sub(r"([\\*?\[\]{}! ])", r"\\\1", path)
            for path in dict.fromkeys(map(_top, refused))], len(refused)


def with_skipped_note(output: str, skipped: int, partial: bool = False) -> str:
    """Add a line to *output* that says how many files were left out, if any.

    Pass *partial* when the search ended before it had checked every file.
    """
    least = "at least " if partial else ""
    return f"{output}\n({least}{skipped} file(s) skipped by read rules)" if skipped else output

# Whether the agent's read rules allow one file. Set for the duration of a read
# tool call; ``None`` when no rules apply.
read_filter: ContextVar[Optional[Callable[[str], bool]]] = ContextVar("praisonai_read_filter", default=None)


@contextlib.contextmanager
def read_filter_scope(allowed: Optional[Callable[[str], bool]]):
    """Apply *allowed* to the files that searches find until the block ends."""
    token = read_filter.set(allowed)
    try:
        yield
    finally:
        read_filter.reset(token)


def may_read(path: str) -> bool:
    """Return whether a search may open *path*, a file it found by itself."""
    allowed = read_filter.get()
    return allowed is None or allowed(path)


def skip_globs(files: Iterable[str], root: str) -> Tuple[List[str], int]:
    """Return ``!`` globs for the *files* under *root* that :func:`may_read` refuses, and their number.

    For search programs that take gitignore-style globs relative to the current
    directory. A folder without any other of *files* gets one glob, which keeps
    the command line short. *files* is not consumed when no rules apply.
    """
    if read_filter.get() is None:
        return [], 0
    refused = []
    kept = {root, os.path.dirname(root)}  # folders that hold a readable file
    for file in files:
        if not may_read(file):
            refused.append(file)
            continue
        while (file := os.path.dirname(file)) not in kept:
            kept.add(file)

    def _top(path: str) -> str:
        while (parent := os.path.dirname(path)) not in kept:
            path = parent
        return os.path.relpath(path).replace(os.sep, "/")

    return ["!/" + re.sub(r"([\\*?\[\]{}! ])", r"\\\1", path)
            for path in dict.fromkeys(map(_top, refused))], len(refused)


def with_skipped_note(output: str, skipped: int, partial: bool = False) -> str:
    """Add a line to *output* that says how many files were left out, if any.

    Pass *partial* when the search ended before it had checked every file.
    """
    least = "at least " if partial else ""
    return f"{output}\n({least}{skipped} file(s) skipped by read rules)" if skipped else output


def resolve_path(path: str, root: Optional[str] = None, *, expand: bool = True) -> str:
    """Fully resolve *path* against *root* (real, absolute, ``..``-collapsed).

    Expands ``~`` and environment variables, joins relative paths onto the
    real path of *root* (defaulting to the current working directory) and
    resolves symlinks/``..``. This is the single shared resolver used by all
    workspace-containment checks so boundary logic can never silently diverge.

    ``expand=False`` checks the pathname exactly as written, for callers
    whose loader opens it literally (no ``~``/``$VAR`` expansion), so the
    file authorized is the file opened.
    """
    base = os.path.realpath(root or os.getcwd())
    expanded = os.path.expanduser(os.path.expandvars(path)) if expand else path
    candidate = (
        expanded if os.path.isabs(expanded) else os.path.join(base, expanded)
    )
    # realpath alone: normpath first would fold "link/.." lexically and
    # check a different file than the one the OS opens.
    return os.path.realpath(candidate)


def path_spellings(path: str, root: Optional[str] = None) -> List[List[str]]:
    """Return the equivalent spellings of the file(s) that *path* names.

    Each inner list holds the root-relative, ``./``, absolute and ``~`` forms of
    one file. A second list is present only when symlinks make *path* lead to a
    different file than the one it is written as.
    """
    base = os.path.abspath(root or os.getcwd())
    home = os.path.expanduser("~")

    def _forms(file: str, start: str) -> List[str]:
        try:
            rel = os.path.relpath(file, start)
            forms = [rel, os.path.join(".", rel), file]
        except ValueError:  # on another drive there is no relative form
            forms = [file]
        if file.startswith(home + os.sep):
            forms.append("~" + file[len(home):])
        # ``dir/*`` patterns also cover the directory itself.
        return forms + [f + os.sep for f in forms] if os.path.isdir(file) else forms

    written = _forms(os.path.abspath(os.path.join(base, os.path.expanduser(path))), base)
    real = _forms(resolve_path(path, base), os.path.realpath(base))
    if written[0] == real[0] and not real[0].startswith(".."):
        return [written + [f for f in real if f not in written]]
    return [written] if written == real else [written, real]


def resolve_within_root(
    path: str, root: Optional[str] = None, *, expand: bool = True
) -> Optional[str]:
    """Resolve *path* under *root*, returning ``None`` if it escapes the root."""
    base = os.path.realpath(root or os.getcwd())
    resolved = resolve_path(path, base, expand=expand)
    try:
        if os.path.commonpath([resolved, base]) != base:
            return None
    except ValueError:
        return None
    return resolved


def resolve_inside(root: Optional[str], path: str, *, expand: bool = True) -> str:
    """Resolve *path* under *root*, raising ``ValueError`` if it escapes.

    The raising form of :func:`resolve_within_root` for file tools: rejects
    absolute paths outside *root*, ``..``, ``~`` outside *root*, sibling
    directories that share *root*'s prefix and symlinks that leave *root*.
    ``expand=False`` judges the literal pathname (see :func:`resolve_path`).
    """
    resolved = resolve_within_root(
        os.fspath(path), os.fspath(root) if root else None, expand=expand
    )
    if resolved is None:
        raise ValueError(f"Path is outside the workspace: {path}")
    return resolved


def is_within_root(path: str, root: Optional[str] = None, *, expand: bool = True) -> bool:
    """Return ``True`` if *path* resolves to a location inside *root*.

    Expands ``~`` and environment variables, resolves symlinks/``..`` and
    compares against the real path of *root* (defaulting to the current
    working directory). Paths equal to the root itself are considered within.
    """
    return resolve_within_root(path, root, expand=expand) is not None
