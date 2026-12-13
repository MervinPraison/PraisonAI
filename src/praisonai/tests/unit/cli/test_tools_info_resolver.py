"""`tools info` locates tools through the canonical ToolResolver (#7607)."""

from praisonai.cli.features.tools import ToolsHandler


def local_only_tool(query: str, limit: int = 3) -> str:
    """A tool only the resolver knows about."""
    return query


class _FakeResolver:
    def __init__(self, tools, sources):
        self._tools = tools
        self._sources = sources

    def resolve(self, name, instantiate=False):
        return self._tools.get(name)

    def list_available_sources(self):
        return dict(self._sources)


def _handler_with(resolver):
    handler = ToolsHandler()
    handler._resolver = resolver
    handler._resolver_loaded = True
    return handler


def test_info_finds_resolver_only_tool():
    handler = _handler_with(
        _FakeResolver({"local_only_tool": local_only_tool}, {"local_only_tool": "local"})
    )

    info = handler.action_info(["local_only_tool"])

    assert info["name"] == "local_only_tool"
    assert info["source"] == "local"
    assert info["parameters"] == ["query", "limit"]
    assert "only the resolver knows" in info["doc"]


def test_info_reports_not_found_when_resolver_misses():
    handler = _handler_with(_FakeResolver({}, {}))

    assert handler.action_info(["definitely_not_a_tool_7607"]) == {}


def test_info_falls_back_to_builtins_without_resolver(monkeypatch):
    import praisonaiagents.tools as tools_module

    name = "fake_builtin_7607"
    monkeypatch.setattr(tools_module, name, local_only_tool, raising=False)
    handler = _handler_with(None)

    info = handler.action_info([name])

    assert info["name"] == name
    assert "source" not in info


def test_info_requires_a_name():
    assert _handler_with(None).action_info([]) == {}
