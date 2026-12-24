"""``$include`` composition for gateway.yaml / bot.yaml (Issue #7831).

A config file may name other YAML files under a top-level ``$include`` key
(a string or a list). They are loaded first, in order, and deep-merged; the
including file is merged last, so later includes and the including file win.
Mappings merge key by key; lists and scalars are replaced.

Includes are confined to the directory of the top-level config file
(``resolve_inside``), nesting is bounded, and cycles are rejected.
``${VAR}`` and secret references are left untouched here and resolve after
composition, as for a single file. A file without ``$include`` loads exactly
as before.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

INCLUDE_KEY = "$include"
MAX_INCLUDE_DEPTH = 8


def deep_merge(base: Any, override: Any) -> Any:
    """Return *override* merged onto *base*; mappings merge, others replace."""
    if isinstance(base, dict) and isinstance(override, dict):
        merged = dict(base)
        for key, value in override.items():
            merged[key] = deep_merge(base[key], value) if key in base else value
        return merged
    return override


def _observe_aliases(
    path: str, on_file: Callable[[str], None], root: Optional[str] = None,
) -> None:
    """Observe logical symlink components in addition to the canonical file."""
    logical = Path(path)
    for component in (logical, *logical.parents):
        if str(component) == root:
            break
        if not component.is_symlink():
            continue
        if root is None:
            parent = os.path.realpath(component.parent)
        else:
            from praisonaiagents.tools.path_safety import resolve_inside

            try:
                parent = resolve_inside(root, str(component.parent))
            except ValueError:
                continue
        on_file(os.path.join(parent, component.name))


def load_composed_yaml(path: str, *, on_file: Optional[Callable[[str], None]] = None) -> Any:
    """Load *path* and resolve its ``$include`` directives.

    If supplied, *on_file* observes each source before it is read, including
    a missing source that may be created after an unsuccessful reload.

    Raises:
        ValueError: An include escapes the config directory, is missing,
            is not a mapping, nests too deeply or forms a cycle.
    """
    if on_file is not None:
        _observe_aliases(os.fspath(path), on_file)
    resolved = os.path.realpath(path)
    if on_file is not None:
        on_file(resolved)
    # A pipe such as /dev/stdin resolves to a name that cannot be opened.
    source = resolved if os.path.exists(resolved) else path
    return _load(resolved, os.path.dirname(resolved), [], 0, on_file, source)


def _load(
    path: str, root: str, stack: List[str], depth: int,
    on_file: Optional[Callable[[str], None]], source: Optional[str] = None,
) -> Any:
    import yaml

    with open(source or path, "r", encoding="utf-8") as fh:
        try:
            raw = yaml.safe_load(fh)
        except yaml.YAMLError:
            if depth == 0:
                raise
            raise ValueError(f"{INCLUDE_KEY} file {path} contains invalid YAML") from None
    if not isinstance(raw, dict) or INCLUDE_KEY not in raw:
        return raw

    if depth >= MAX_INCLUDE_DEPTH:
        raise ValueError(
            f"{INCLUDE_KEY} nesting deeper than {MAX_INCLUDE_DEPTH} levels in {path}"
        )
    raw = dict(raw)
    includes = raw.pop(INCLUDE_KEY)
    if isinstance(includes, str):
        includes = [includes]
    if not isinstance(includes, list) or not all(isinstance(i, str) for i in includes):
        raise ValueError(f"{INCLUDE_KEY} in {path} must be a path or a list of paths")

    from praisonaiagents.tools.path_safety import resolve_inside

    stack = stack + [path]
    merged: Dict[str, Any] = {}
    for inc in includes:
        # Relative to the including file, but never outside the root config dir.
        candidate = inc if os.path.isabs(inc) else os.path.join(os.path.dirname(path), inc)
        if on_file is not None:
            logical = os.path.expanduser(os.path.expandvars(candidate))
            _observe_aliases(logical, on_file, root)
        try:
            inc_path = resolve_inside(root, candidate)
        except ValueError:
            raise ValueError(
                f"{INCLUDE_KEY} '{inc}' in {path} is outside the config directory {root}"
            ) from None
        if inc_path in stack:
            raise ValueError(f"{INCLUDE_KEY} cycle: {' -> '.join(stack + [inc_path])}")
        if on_file is not None:
            on_file(inc_path)
        if not os.path.isfile(inc_path):
            raise ValueError(f"{INCLUDE_KEY} '{inc}' in {path} not found: {inc_path}")
        included = _load(inc_path, root, stack, depth + 1, on_file)
        if included is None:
            continue
        if not isinstance(included, dict):
            raise ValueError(f"{INCLUDE_KEY} '{inc}' in {path} must contain a mapping")
        merged = deep_merge(merged, included)
    return deep_merge(merged, raw)
