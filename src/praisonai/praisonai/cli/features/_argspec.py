"""
Shared spec-driven argument parser for legacy wrapper CLI feature handlers.

Used by the ``recipe``, ``endpoints`` and ``registry`` handlers. ``serve`` keeps
its own strict validator on purpose.

Spec format: ``{name: {"default": ..., "flag": bool, "short": "-x",
"positional": bool, "multi" | "repeatable": bool}}``. ``multi`` and
``repeatable`` are aliases: the option may be given several times and its
values are collected into a fresh list.
"""

from typing import Any, Dict, List


def _is_list_option(opt: Dict[str, Any]) -> bool:
    return bool(opt.get("multi") or opt.get("repeatable"))


def parse_spec_args(args: List[str], spec: Dict[str, Any]) -> Dict[str, Any]:
    """Parse ``args`` permissively against ``spec``.

    Supports positionals, ``--long`` and ``-x`` options, boolean flags and
    list options. Unknown options and surplus positionals are ignored; an
    option missing its value keeps its default.
    """
    result = {k: v.get("default") for k, v in spec.items()}
    for k, v in spec.items():
        if _is_list_option(v):
            result[k] = []
    positional_keys = [k for k, v in spec.items() if v.get("positional")]
    positional_idx = 0

    def _assign(key: str, i: int) -> int:
        opt = spec[key]
        if opt.get("flag"):
            result[key] = True
        elif i + 1 < len(args):
            if _is_list_option(opt):
                result[key].append(args[i + 1])
            else:
                result[key] = args[i + 1]
            return i + 1
        return i

    i = 0
    while i < len(args):
        arg = args[i]
        if arg.startswith("--"):
            key = arg[2:].replace("-", "_")
            if key in spec:
                i = _assign(key, i)
        elif arg.startswith("-") and len(arg) == 2:
            for key, val in spec.items():
                if val.get("short") == arg:
                    i = _assign(key, i)
                    break
        elif positional_idx < len(positional_keys):
            result[positional_keys[positional_idx]] = arg
            positional_idx += 1
        i += 1

    return result
