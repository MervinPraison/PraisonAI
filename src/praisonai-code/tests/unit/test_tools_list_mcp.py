"""Tests for MCP server tools appearing in ``praisonai tools list``.

Covers the wrapper feature (#3815) that lets a CLI-first user see the tools
exposed by configured MCP servers alongside built-in / local / external /
registered tools, with lazy, fail-soft discovery.
"""

import threading
from unittest import mock

import pytest
from typer.testing import CliRunner

from praisonai_code.cli.commands import tools as tools_cmd


runner = CliRunner()


def _make_tool(name, doc):
    def fn():
        pass

    fn.__name__ = name
    fn.__doc__ = doc
    return fn


class _FakeMCP:
    def __init__(self, tools):
        self._tools = tools
        self.closed = threading.Event()

    def shutdown(self):
        self.closed.set()

    def __iter__(self):
        return iter(self._tools)


def test_discover_mcp_tools_zero_cost_without_config():
    """No MCP config -> no discovery work, empty result (fail-soft)."""
    import praisonai_code.cli.configuration.resolver as resolver

    with mock.patch.object(resolver, "resolve_config", return_value=object()), \
         mock.patch(
             "praisonai_code.cli.commands.run._collect_mcp_servers_from_config",
             return_value=[],
         ):
        tools, unavailable = tools_cmd._discover_mcp_tools()

    assert tools == {}
    assert unavailable == {}


def test_discover_mcp_tools_uses_runtime_names_and_reports_unavailable():
    """Reachable servers list tools under their runtime callable names (matching
    what the run path dispatches); unreachable ones get a reason."""
    import praisonai_code.cli.configuration.resolver as resolver

    servers = [
        {"name": "files", "command": "npx"},
        {"name": "broken", "command": "npx"},
    ]

    def fake_create(self, server, timeout=30):
        if server["name"] == "files":
            return _FakeMCP(
                [_make_tool("read", "Read a file"), _make_tool("write", "Write a file")]
            )
        return None

    with mock.patch.object(resolver, "resolve_config", return_value=object()), \
         mock.patch(
             "praisonai_code.cli.commands.run._collect_mcp_servers_from_config",
             return_value=servers,
         ), \
         mock.patch(
             "praisonai_code.cli.features.mcp.MCPHandler.create_mcp_from_server",
             new=fake_create,
         ):
        tools, unavailable = tools_cmd._discover_mcp_tools()

    # Names match the bare runtime __name__ the agent actually calls, NOT a
    # fabricated <server>_<tool> prefix.
    assert tools == {
        "read": "Read a file",
        "write": "Write a file",
    }
    assert "broken" in unavailable


def test_discover_mcp_tools_disambiguates_duplicate_names():
    """Two servers exposing the same tool name both stay visible."""
    import praisonai_code.cli.configuration.resolver as resolver

    servers = [
        {"name": "a", "command": "npx"},
        {"name": "b", "command": "npx"},
    ]

    def fake_create(self, server, timeout=30):
        return _FakeMCP([_make_tool("read", f"Read via {server['name']}")])

    with mock.patch.object(resolver, "resolve_config", return_value=object()), \
         mock.patch(
             "praisonai_code.cli.commands.run._collect_mcp_servers_from_config",
             return_value=servers,
         ), \
         mock.patch(
             "praisonai_code.cli.features.mcp.MCPHandler.create_mcp_from_server",
             new=fake_create,
         ):
        tools, unavailable = tools_cmd._discover_mcp_tools()

    assert "read" in tools
    assert "read (b)" in tools
    assert unavailable == {}


def _discover(servers, fake_create, timeout=0.1):
    import praisonai_code.cli.configuration.resolver as resolver

    with mock.patch.object(tools_cmd, "_MCP_DISCOVERY_TIMEOUT_S", timeout), \
         mock.patch.object(resolver, "resolve_config", return_value=object()), \
         mock.patch(
             "praisonai_code.cli.commands.run._collect_mcp_servers_from_config",
             return_value=servers,
         ), \
         mock.patch(
             "praisonai_code.cli.features.mcp.MCPHandler.create_mcp_from_server",
             new=fake_create,
         ):
        return tools_cmd._discover_mcp_tools()


def _discovery_threads():
    return [t for t in threading.enumerate() if t.name == "mcp-discovery"]


def test_discover_mcp_tools_leaves_a_server_that_does_not_answer():
    """The listing goes on without a hung server, which is closed when it answers."""
    release, gave_up = threading.Event(), threading.Event()
    late = _FakeMCP([_make_tool("late", "Too late")])

    def fake_create(self, server, timeout=30):
        if server["name"] == "slow":
            if not release.wait(20):
                gave_up.set()  # discovery waited for this thread
            return late
        return _FakeMCP([_make_tool("read", "Read a file")])

    # The good server answers at once, but on a busy machine: 3 seconds.
    tools, unavailable = _discover(
        [{"name": "slow", "command": "npx"}, {"name": "good", "command": "npx"}],
        fake_create, timeout=3,
    )
    try:
        assert not gave_up.is_set()
        assert tools == {"read": "Read a file"}
        assert unavailable == {"slow": "timed out after 3s"}
        assert not late.closed.is_set()
    finally:
        release.set()
    assert late.closed.wait(20)
    for thread in _discovery_threads():
        thread.join(20)
    assert not _discovery_threads()


def test_discover_mcp_tools_does_not_wait_for_a_server_to_close():
    release, closed = threading.Event(), threading.Event()

    class SlowToClose(_FakeMCP):
        def shutdown(self):
            if release.wait(20):
                closed.set()

    tools, unavailable = _discover(
        [{"name": "a", "command": "npx"}],
        lambda self, server, timeout=30: SlowToClose([_make_tool("read", "Read a file")]),
        timeout=10,
    )
    assert tools == {"read": "Read a file"}
    assert unavailable == {}
    release.set()  # after the listing has returned
    assert closed.wait(20)


@pytest.mark.parametrize("configured, expected", [
    (None, 8000), (30000, 8000), (2000, 2000), (0, 8000),
])
def test_discovery_timeout_also_limits_the_client(configured, expected):
    """The client must not wait longer than the listing, or its server stays open."""
    seen = []

    def fake_create(self, server, timeout=30):
        seen.append(server["timeout"])

    server = {"name": "a", "command": "npx"}
    if configured is not None:
        server["timeout"] = configured
    before = dict(server)
    _discover([server], fake_create, timeout=8)
    assert seen == [expected]
    assert server == before


def test_list_default_includes_mcp_bucket_and_summary():
    fake = ({"read": "Read a file"}, {})
    with mock.patch.object(tools_cmd, "_discover_mcp_tools", return_value=fake):
        result = runner.invoke(tools_cmd.app, ["list"])

    assert result.exit_code == 0, result.output
    assert "read" in result.output
    assert "MCP: 1" in result.output


def test_list_source_mcp_shows_only_mcp_and_unavailable():
    fake = ({"read": "Read a file"}, {"broken": "timeout"})
    with mock.patch.object(tools_cmd, "_discover_mcp_tools", return_value=fake):
        result = runner.invoke(tools_cmd.app, ["list", "--source", "mcp"])

    assert result.exit_code == 0, result.output
    assert "read" in result.output
    assert "Unavailable MCP servers" in result.output
    assert "broken" in result.output


def test_list_other_source_does_not_trigger_mcp_discovery():
    with mock.patch.object(
        tools_cmd, "_discover_mcp_tools", side_effect=AssertionError("called")
    ):
        result = runner.invoke(tools_cmd.app, ["list", "--source", "builtin"])

    assert result.exit_code == 0, result.output
