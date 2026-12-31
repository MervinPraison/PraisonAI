"""Write an edit of a layered (``$include``) config as overrides in its root file.

Included files may be shared with other deployments, so they are never written.
Only the changed keys are spliced into the root file's text, which keeps its
comments, layout and ``$include``. The new text is composed with the normal
loader before it is published, so an edit that the merge rules cannot express
is refused instead of being half applied.
"""

from __future__ import annotations

import contextlib
import os
import re
import textwrap
from typing import Any, List, Optional, Sequence, Tuple

import yaml

from ..bots._config_compose import INCLUDE_KEY, load_composed_yaml

_REMOVED = object()


def is_layered(config_path: str) -> bool:
    """True when the root file itself uses ``$include``."""
    if not os.path.exists(config_path):
        return False
    with open(config_path, encoding="utf-8") as fh:
        root = yaml.safe_load(fh)
    return isinstance(root, dict) and INCLUDE_KEY in root


def files_defining(config_path: str, keys: Sequence[str]) -> List[str]:
    """Return the composed files, the root included, that set *keys*."""
    seen: List[str] = []
    load_composed_yaml(config_path, on_file=lambda p: seen.append(os.path.realpath(p)))
    found = []
    for path in dict.fromkeys(seen):
        if os.path.isdir(path):  # a symlinked folder on the way to an include
            continue
        with open(path, encoding="utf-8") as fh:
            value = yaml.safe_load(fh)
        for key in keys:
            if not isinstance(value, dict) or key not in value:
                break
            value = value[key]
        else:
            found.append(path)
    return found


def layered_edit(config_path: str, before: dict, after: dict) -> bytes:
    """Return root file bytes that compose to *after* instead of *before*.

    Raises:
        ValueError: The change cannot be expressed as an override in the root.
    """
    from .admin import _stage_config_bytes

    with open(config_path, "rb") as fh:
        text = fh.read().decode("utf-8")
    payload = _splice(text, _changes(before, after)).encode("utf-8")
    staged = _stage_config_bytes(config_path, payload)  # same folder, so includes resolve
    try:
        composed = load_composed_yaml(staged)
    except (ValueError, yaml.YAMLError):
        composed = None
    finally:
        with contextlib.suppress(OSError):
            os.unlink(staged)
    if composed == after:
        return payload

    where = _first_difference(composed or before, after)
    root = os.path.realpath(config_path)
    included = [p for p in files_defining(config_path, where) if p != root]
    name = ".".join(map(str, where))
    if included:
        raise ValueError(
            f"{name} is set in {', '.join(included)}, which {config_path} includes and other "
            f"configs may share. An override in {config_path} cannot express this change; "
            "edit that file yourself if the change is meant for every config that includes it."
        )
    raise ValueError(f"cannot change {name} in {config_path} automatically; please edit it by hand")


def _changes(before: dict, after: dict) -> dict:
    changes: dict = {}
    for key in {**before, **after}:
        if key not in after:
            changes[key] = _REMOVED
        elif key not in before:
            changes[key] = after[key]
        elif before[key] != after[key]:
            both = isinstance(before[key], dict) and isinstance(after[key], dict)
            changes[key] = _changes(before[key], after[key]) if both else after[key]
    return changes


def _first_difference(old: Any, new: Any) -> Tuple[Any, ...]:
    if isinstance(old, dict) and isinstance(new, dict):
        for key in {**old, **new}:
            if key not in old or key not in new:
                return (key,)
            if old[key] != new[key]:
                return (key, *_first_difference(old[key], new[key]))
    return ()


def _splice(text: str, changes: dict) -> str:
    if not text.endswith("\n"):
        text = _end_last_line(text)
    edits: List[Tuple[int, int, int, str]] = []
    _collect(text, yaml.compose(text, Loader=yaml.SafeLoader), changes, 0, edits)
    # An aliased section is visited once per alias, but is written once.
    unique = {(start, end, new): (start, depth, end, new) for start, depth, end, new in edits}
    # At one position the innermost insertion belongs first.
    out, pos = [], 0
    for start, _, end, new in sorted(unique.values(), key=lambda e: e[:2]):
        if new and end > start and text[end - 1] == "\n":
            new += "\n"  # a block scalar ends on the line after it
        out += [text[pos:start], new]
        pos = end
    return "".join(out) + text[pos:]


def _end_last_line(text: str) -> str:
    """Add the final newline, but not to the value of a trailing ``|`` or ``>`` block."""
    last = [t for t in yaml.scan(text) if isinstance(t, yaml.ScalarToken)][-1]
    if last.style in ("|", ">") and not last.value.endswith("\n"):
        at = last.start_mark.index + 1
        header = re.match("[0-9+-]*", text[at:]).group()
        text = text[:at] + header.strip("+-") + "-" + text[at + len(header):]
    return text + "\n"


def _collect(text: str, node: Any, changes: dict, depth: int, edits: list) -> None:
    entries = {k.value: (k, v) for k, v in node.value}
    column = node.value[0][0].start_mark.column
    for key, value in changes.items():
        k, v = entries.get(key, (None, None))
        if value is _REMOVED:
            if k is not None and node.flow_style:
                at = [sub for sub, _ in node.value].index(k)
                if any(changes.get(sub.value) is not _REMOVED for sub, _ in node.value[:at]):
                    edits.append((_end(text, *node.value[at - 1]), -depth, _end(text, k, v), ""))
                elif at + 1 < len(node.value):
                    edits.append((k.start_mark.index, -depth, node.value[at + 1][0].start_mark.index, ""))
            elif k is not None:
                start = k.start_mark.index - k.start_mark.column
                edits.append((start, -depth, _next_line(text, _end(text, k, v)), ""))
        elif k is None:
            entry = {key: _without_removed(value)}
            if node.flow_style:
                at = _end(text, *node.value[-1])
                edits.append((at, -depth, at, ", " + _flow(entry)[1:-1]))
            else:
                at = _next_line(text, _end(text, node))
                edits.append((at, -depth, at, _block(entry, column)))
        elif isinstance(value, dict) and isinstance(v, yaml.MappingNode) and v.value:
            if all(value.get(sub.value) is _REMOVED for sub, _ in v.value) and (
                v.flow_style or len(value) == len(v.value)
            ):
                # An empty block would read as null and hide the included keys.
                edits.append((v.start_mark.index, -depth, _end(text, v), _flow(_without_removed(value))))
            else:
                _collect(text, v, value, depth + 1, edits)
        else:
            value = _without_removed(value)
            if isinstance(value, (dict, list)) and value and not node.flow_style:
                new = "\n" + _block(value, column + 2).rstrip("\n")
            else:
                new = " " + _flow(value)
                if v.start_mark.line > k.end_mark.line and v.start_mark.column <= column:
                    # The list's dashes stand under its key, where no other value
                    # may stand. Put the new one on the key's own line.
                    at = text.index(":", k.end_mark.index) + 1
                    first = v.start_mark.index - v.start_mark.column
                    edits.append((at, -depth, at, new))
                    edits.append((first, -depth, _next_line(text, _end(text, k, v)), ""))
                    continue
            start = v.start_mark.index
            if text[start - 1] == " ":
                start -= 1
            edits.append((start, -depth, max(start, _end(text, k, v)), new))


def _end(text: str, node: Any, value: Optional[Any] = None) -> int:
    """Index just after the last content of *node*, before trailing comments."""
    if value is not None:
        if value.start_mark.index < node.end_mark.index:
            # An alias points back at its anchor, so its own end is read from the text.
            alias = re.compile(r"\s*:\s*\*[\w-]+").match(text, node.end_mark.index)
            return alias.end() if alias else node.end_mark.index
        node = value
    if isinstance(node, yaml.CollectionNode) and node.value and not node.flow_style:
        last = node.value[-1]
        return _end(text, *last) if isinstance(last, tuple) else _end(text, last)
    return node.end_mark.index


def _next_line(text: str, index: int) -> int:
    return index if text[index - 1] == "\n" else text.index("\n", index) + 1


def _without_removed(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _without_removed(v) for k, v in value.items() if v is not _REMOVED}
    return value


def _block(value: Any, column: int) -> str:
    dumped = yaml.safe_dump(value, default_flow_style=False, sort_keys=False,
                            allow_unicode=True, width=float("inf"))
    return textwrap.indent(dumped, " " * column)


def _flow(value: Any) -> str:
    dumped = yaml.safe_dump([value], default_flow_style=True, sort_keys=False,
                            allow_unicode=True, width=float("inf"))
    return dumped.strip()[1:-1]
