"""A tool of praisonai-tools that lacks an optional package must not hide the others."""
import logging
import sys

import pytest

from praisonaiagents import Agent
from praisonaiagents.tools import ToolResolutionError, resolver

MISSING = "arxiv package is not available. Please install it using: pip install arxiv"
PACKAGE = f'''
import os
__all__ = ["probe_arxiv", "probe_weather"]
def __getattr__(name):
    if name == "probe_arxiv" and not os.getenv("PROBE_ARXIV_INSTALLED"):
        raise ImportError({MISSING!r})
    if name == "probe_broken":
        raise RuntimeError()
    if name in __all__:
        def tool(city: str) -> str:
            return city
        tool.__name__ = name
        return tool
    raise AttributeError(name)
'''


@pytest.fixture
def install(monkeypatch, tmp_path):
    """Put a stand-in for praisonai_tools with this source on the import path."""
    def _install(source):
        (tmp_path / "praisonai_tools.py").write_text(source)
        monkeypatch.syspath_prepend(str(tmp_path))
        monkeypatch.delitem(sys.modules, "praisonai_tools", raising=False)
        monkeypatch.setattr(resolver, "_praisonai_tools_available", None)
        monkeypatch.setattr(resolver, "_load_errors", {}, raising=False)
        monkeypatch.delenv("PRAISONAI_STRICT_TOOLS", raising=False)
    yield _install
    sys.modules.pop("praisonai_tools", None)


def _names(agent):
    return [tool.__name__ for tool in agent.tools]


def _warnings(caplog):
    return [r.getMessage() for r in caplog.records if r.name == resolver.logger.name]


def test_other_tools_still_load_and_one_warning_names_the_package(install, caplog):
    install(PACKAGE)
    with caplog.at_level(logging.WARNING):
        agent = Agent(name="a", instructions="x", tools=["probe_arxiv", "probe_weather"])
    assert _names(agent) == ["probe_weather"]
    assert _warnings(caplog) == [f"Tool 'probe_arxiv' cannot be loaded: {MISSING}"]


def test_unknown_name_beside_it_is_still_reported(install, caplog):
    install(PACKAGE)
    with caplog.at_level(logging.WARNING):
        Agent(name="a", instructions="x", tools=["probe_arxiv", "probe_wether", "probe_broken"])
    (warning,) = _warnings(caplog)
    assert f"Tool 'probe_arxiv' cannot be loaded: {MISSING}" in warning
    assert "Unknown tool 'probe_wether'. Did you mean 'probe_weather'" in warning
    assert "Tool 'probe_broken' cannot be loaded: RuntimeError()" in warning


def test_tool_loads_after_the_package_was_installed(install, monkeypatch):
    install(PACKAGE)
    assert resolver.resolve_tool_name("probe_arxiv") is None
    monkeypatch.setenv("PROBE_ARXIV_INSTALLED", "1")
    assert _names(Agent(name="a", instructions="x", tools=["probe_arxiv"])) == ["probe_arxiv"]


def test_strict_error_names_the_package(install):
    install(PACKAGE)
    with pytest.raises(ToolResolutionError, match=MISSING) as error:
        resolver.resolve_tool_names(["probe_arxiv"], strict=True)
    assert error.value.unknown == ["probe_arxiv"]


def test_broken_praisonai_tools_is_told_once(install, caplog):
    install("raise RuntimeError('broken install')")
    with caplog.at_level(logging.WARNING):
        assert resolver.resolve_tool_name("probe_weather") is None
        assert resolver.resolve_tool_name("probe_arxiv") is None
    assert _warnings(caplog) == ["praisonai-tools cannot be loaded: broken install"]


def test_without_praisonai_tools_it_is_looked_for_once(monkeypatch):
    looked_for = []
    monkeypatch.setattr(resolver, "_praisonai_tools_available", None)
    monkeypatch.setattr(resolver.importlib.util, "find_spec", looked_for.append)
    assert resolver.resolve_tool_name("probe_weather") is None
    assert resolver.resolve_tool_name("probe_arxiv") is None
    assert looked_for.count("praisonai_tools") == 1
