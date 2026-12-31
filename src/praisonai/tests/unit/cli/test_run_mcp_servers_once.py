"""A configured MCP server is connected once by ``praisonai run "<prompt>"``.

The default tools of a prompt already include the configured servers. Adding
them a second time made every such run stop with "Duplicate tool name".
"""

import pytest
from typer.testing import CliRunner


@pytest.mark.parametrize("ad_hoc", [None, "npx -y pkg"])
def test_configured_server_is_connected_once(tmp_path, monkeypatch, ad_hoc):
    import praisonaiagents
    from praisonai_code.cli.commands import run
    from praisonai_code.cli.configuration import resolver
    from praisonai_code.cli.features.mcp import MCPHandler

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("PRAISONAI_CONFIG_CONTENT", '{"mcp": {"servers": {"one": {"command": "python s.py"}}}}')
    monkeypatch.setattr(resolver, "_default_resolver", None)
    monkeypatch.setattr(run, "resolve_config", resolver.resolve_config)

    def ping_one():
        """Ping."""

    def ping_two():
        """Ping."""

    connected = []
    monkeypatch.setattr(MCPHandler, "create_mcp_from_server",
                        lambda self, server, timeout=30: connected.append(server["name"]) or [ping_one])
    monkeypatch.setattr(MCPHandler, "create_mcp_tools",
                        lambda self, command, env=None, timeout=30: connected.append(command) or [ping_two])
    names = []

    class FakeAgent:
        def __init__(self, **kwargs):
            names.extend(getattr(t, "__name__", "") for t in kwargs.get("tools") or [])
            raise SystemExit(0)

    monkeypatch.setattr(praisonaiagents, "Agent", FakeAgent)
    CliRunner().invoke(run.app, (["--mcp", ad_hoc] if ad_hoc else []) + ["hello"])

    assert names, "the prompt never reached the agent"
    assert connected == ["one"] + ([ad_hoc] if ad_hoc else [])
    assert names.count("ping_one") == 1
    assert names.count("ping_two") == (1 if ad_hoc else 0)


def test_servers_that_the_default_tools_did_not_load_stay(monkeypatch, tmp_path):
    """The workspace of the default tools can be another folder than the one of the run."""
    from types import SimpleNamespace

    from praisonai_code.cli.configuration import resolver
    from praisonai_code.cli.features import interactive_tools

    monkeypatch.setenv("PRAISONAI_WORKSPACE", str(tmp_path))
    monkeypatch.setattr(resolver, "resolve_config", lambda cwd=None, **kwargs: SimpleNamespace(
        mcp={"servers": {"here": {"command": "a"}} if cwd is None else {}}))
    assert interactive_tools.configured_mcp_servers() == []
    monkeypatch.delenv("PRAISONAI_WORKSPACE")
    monkeypatch.delenv("PRAISON_WORKSPACE", raising=False)
    assert interactive_tools.configured_mcp_servers() == [{"command": "a", "name": "here"}]
