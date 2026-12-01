"""extract_functions_from_loaded_module(exclude_classes=True) (#6862)."""

import types

from praisonai_code.tool_resolver import extract_functions_from_loaded_module


class _Callable:
    def __call__(self):
        return "called"


def _module():
    mod = types.ModuleType("tools_mod")

    def search(q):
        return q

    def _helper():
        return None

    class Tool:
        pass

    mod.search = search
    mod._helper = _helper
    mod.Tool = Tool
    mod.instance = _Callable()
    mod.CONSTANT = 3
    return mod


def test_default_keeps_classes():
    names = set(extract_functions_from_loaded_module(_module(), skip_private=True))
    assert names == {"search", "Tool", "instance"}


def test_exclude_classes_drops_classes_only():
    names = set(
        extract_functions_from_loaded_module(_module(), skip_private=True, exclude_classes=True)
    )
    assert names == {"search", "instance"}
