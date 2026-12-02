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



def _lazy_module(name, lazy, error):
    """A module with a PEP 562 lazy member whose lookup raises ``error``."""
    mod = types.ModuleType(name)
    mod.search = lambda q: q

    def __getattr__(attr):
        if attr == lazy:
            raise error
        raise AttributeError(attr)

    mod.__getattr__ = __getattr__
    mod.__dir__ = lambda: ["search", lazy]
    return mod


def test_skip_private_does_not_resolve_private_members():
    mod = _lazy_module("lazy_tools", "_lazy", RuntimeError("private member resolved"))
    names = set(extract_functions_from_loaded_module(mod, skip_private=True))
    assert names == {"search"}


def test_attribute_error_member_is_skipped():
    mod = _lazy_module("broken_tools", "broken", AttributeError("broken"))
    assert set(extract_functions_from_loaded_module(mod)) == {"search"}
