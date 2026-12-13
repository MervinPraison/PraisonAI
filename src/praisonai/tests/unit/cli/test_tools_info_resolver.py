"""`tools info` locates tools through the canonical ToolResolver (#7607)."""

from unittest.mock import Mock

import pytest

from praisonai.cli.features.tools import ToolsHandler

@pytest.fixture(autouse=True)
def isolate_project(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))


def local_only_tool(query: str, limit: int = 3) -> str:
    """A tool only the resolver knows about."""
    return query


class _FakeResolver:
    def __init__(self, tools):
        self._tools = tools
        self.list_available_sources = Mock()

    def resolve(self, name, instantiate=False):
        return self._tools.get(name)

def _handler_with(resolver):
    handler = ToolsHandler()
    handler._resolver = resolver
    handler._resolver_loaded = True
    return handler


def test_info_finds_resolver_only_tool():
    resolver = _FakeResolver({"local_only_tool": local_only_tool})
    info = _handler_with(resolver).execute("info", ["local_only_tool"])

    assert info["name"] == "local_only_tool"
    resolver.list_available_sources.assert_not_called()
    assert info["parameters"] == ["query", "limit"]
    assert "only the resolver knows" in info["doc"]


def test_info_reports_not_found_when_resolver_misses():
    handler = _handler_with(_FakeResolver({}))

    assert handler.action_info(["definitely_not_a_tool_7607"]) == {}


def test_info_falls_back_to_builtins_without_resolver(monkeypatch):
    import praisonaiagents.tools as tools_module

    name = "fake_builtin_7607"
    monkeypatch.setattr(tools_module, name, local_only_tool, raising=False)
    handler = _handler_with(None)

    info = handler.action_info([name])

    assert info["name"] == name


def test_info_requires_a_name():
    assert _handler_with(None).action_info([]) == {}


def test_info_resolves_an_opted_in_local_tool(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_ALLOW_LOCAL_TOOLS", "true")
    (tmp_path / "tools.py").write_text(
        'def lookup_fixture(key: str) -> str:\n'
        '    """Look up a fixture key."""\n'
        '    return key\n',
        encoding="utf-8",
    )

    info = ToolsHandler().execute("info", ["lookup_fixture"])

    assert info["parameters"] == ["key"]
    assert info["doc"] == "Look up a fixture key."
