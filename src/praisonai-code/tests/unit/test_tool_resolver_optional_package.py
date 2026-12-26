"""A tool of praisonai-tools that lacks an optional package must not hide the others."""

import logging
import sys
import types

import pytest

from praisonai_code.tool_resolver import ToolResolver

MISSING = "wikipedia package is not available. Please install it using: pip install wikipedia"


def weather(city: str) -> str:
    return city


@pytest.fixture
def tools_package(monkeypatch):
    """A stand-in for praisonai_tools whose module of wiki_page needs a package that is missing."""
    package = types.ModuleType("praisonai_tools")
    package.installed = False

    def load(name):
        if name == "probe_weather":
            return weather
        if name == "probe_wiki_page":
            if package.installed:
                return weather
            raise ImportError(MISSING)
        raise AttributeError(name)

    package.__getattr__ = load
    monkeypatch.setitem(sys.modules, "praisonai_tools", package)
    monkeypatch.setattr("praisonai_code._framework_availability.is_available", lambda name: True)
    return package


@pytest.fixture
def resolver(tools_package, tmp_path):
    return ToolResolver(tools_py_path=str(tmp_path / "tools.py"))


def test_other_tools_still_load(resolver):
    assert resolver.resolve("probe_wiki_page") is None
    assert resolver.resolve("probe_weather") is weather


def test_the_reason_is_told(resolver, caplog):
    with caplog.at_level(logging.WARNING):
        resolver.resolve("probe_wiki_page")
        tools = resolver.resolve_all_from_yaml(
            {"roles": {"a": {"role": "r", "tools": ["probe_wiki_page", "probe_weather"]}}}
        )
    assert list(tools) == ["probe_weather"]
    assert caplog.text.count(MISSING) == 2
    assert "not found" not in caplog.text
    assert MISSING in resolver.describe_unresolved("probe_wiki_page")


def test_tool_loads_after_the_package_was_installed(resolver, tools_package):
    assert resolver.resolve("probe_wiki_page") is None
    tools_package.installed = True
    assert resolver.resolve("probe_wiki_page") is weather


def test_unknown_name_is_still_reported_as_not_found(resolver, caplog):
    with caplog.at_level(logging.WARNING):
        assert resolver.resolve("probe_nothing") is None
    assert "Tool 'probe_nothing' not found in any source" in caplog.text


def test_broken_praisonai_tools_is_still_reported_as_not_found(
    resolver, monkeypatch, tmp_path, caplog
):
    (tmp_path / "praisonai_tools.py").write_text("raise RuntimeError('broken install')\n")
    monkeypatch.delitem(sys.modules, "praisonai_tools")
    monkeypatch.syspath_prepend(str(tmp_path))
    with caplog.at_level(logging.WARNING):
        assert resolver.resolve("probe_nothing") is None
    assert "Tool 'probe_nothing' not found in any source" in caplog.text



@pytest.mark.parametrize("name", ["probe-wiki-page", "PROBE_WIKI_PAGE"])
def test_alias_uses_the_missing_dependency_reason(resolver, tools_package, caplog, name):
    config = {"roles": {"a": {"role": "r", "tools": [name]}}}
    with caplog.at_level(logging.WARNING):
        assert resolver.resolve_all_from_yaml(config) == {}
    assert MISSING in caplog.text
    assert "not found" not in caplog.text
    assert MISSING in resolver.describe_unresolved(name)

    tools_package.installed = True
    assert resolver.resolve_all_from_yaml(config) == {name: weather}
    assert MISSING not in resolver.describe_unresolved(name)
