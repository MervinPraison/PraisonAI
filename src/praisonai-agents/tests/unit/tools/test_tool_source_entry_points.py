"""The ``praisonai.tool_sources`` group holds tool sources, and older tools."""

import warnings
from types import SimpleNamespace

from praisonaiagents.tools.base import BaseTool
from praisonaiagents.tools.registry import ToolRegistry


class CorpSource:
    name = "corp"

    def lookup(self, name):
        return None


def old_tool(x: str) -> str:
    """A tool published under the former group name."""
    return x


def _registry(**published):
    registry = ToolRegistry()
    registry._entry_points_for_group = lambda group: [
        SimpleNamespace(name=name, load=lambda obj=obj: obj)
        for name, obj in published.items()
    ] if group == "praisonai.tool_sources" else []
    return registry


def test_a_tool_source_is_not_listed_as_a_tool():
    registry = _registry(as_class=CorpSource, as_instance=CorpSource())

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no advice to move it to praisonai.tools
        assert registry.discover_plugins() == 0

    assert registry.get("as_class") is None
    assert registry.get("as_instance") is None


def test_a_tool_in_that_group_still_resolves():
    registry = _registry(old=old_tool)

    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        assert registry.discover_plugins() == 1

    assert registry.get("old") is old_tool
    assert any(w.category is DeprecationWarning for w in seen)


class Dictionary(BaseTool):
    name = "dictionary"
    description = "Look a word up."

    def lookup(self, word: str) -> str:
        return word

    def run(self, word: str) -> str:
        return self.lookup(word)


def test_a_tool_class_with_a_lookup_method_is_still_a_tool():
    registry = _registry(as_class=Dictionary, as_instance=Dictionary())

    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        assert registry.discover_plugins() == 2
