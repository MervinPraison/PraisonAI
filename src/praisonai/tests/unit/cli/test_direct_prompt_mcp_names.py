"""``praisonai "<prompt>" --mcp`` with a server that has a tool named like a built-in one."""

import sys

import pytest

from praisonai.cli.legacy.dispatch.argparse_builder import build_argument_parser
from praisonai.cli.main import PraisonAI


@pytest.mark.parametrize("options, expected", [([], "mcp_read_file"), (["--no-tools"], "read_file")])
def test_mcp_tool_with_a_built_in_name(monkeypatch, tmp_path, options, expected):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("PRAISONAI_CONFIG_CONTENT", "{}")  # not the servers of whoever runs this
    monkeypatch.delenv("PRAISONAI_MCP", raising=False)

    def read_file(path: str) -> str:
        """Read a file."""
        return "from the MCP server"

    monkeypatch.setattr("praisonai_code.cli.features.mcp.MCPHandler.create_mcp_tools",
                        lambda self, command, env_vars=None, timeout=30: [read_file])
    monkeypatch.setattr(sys, "argv", [
        "praisonai", "hi", "--no-rules", "--no-acp", "--no-lsp", "--mcp", "python ms.py", *options])
    cli = PraisonAI()
    cli.args = build_argument_parser(in_test_env=False)[0]
    cli.config_list = [{"model": "gpt-6-luna"}]

    import praisonaiagents

    agents = []

    class Stop(BaseException):
        pass

    class StoppingAgent(praisonaiagents.Agent):
        def __init__(self, **config):
            super().__init__(**config)  # raises DuplicateToolNameError without the change
            agents.append(self)
            raise Stop

    monkeypatch.setattr("praisonaiagents.Agent", StoppingAgent)
    with pytest.raises(Stop):
        cli.handle_direct_prompt("hi")

    names = [getattr(tool, "__name__", None) for tool in agents[0].tools]
    assert expected in names
    assert names.count("read_file") == 1


def test_tool_of_a_saved_server_and_of_the_user_with_one_name(monkeypatch, tmp_path):
    """The server is one of the default tools, so it is named before ``--tools`` is read."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("PRAISONAI_CONFIG_CONTENT",
                       '{"mcp": {"servers": {"crm": {"command": "python", "args": ["crm.py"]}}}}')
    monkeypatch.delenv("PRAISONAI_MCP", raising=False)
    monkeypatch.setenv("PRAISONAI_ALLOW_LOCAL_TOOLS", "true")
    from praisonai_code.cli.configuration import resolver
    monkeypatch.setattr(resolver, "_default_resolver", None)  # it keeps the config it read
    (tmp_path / "mine.py").write_text(
        'def lookup_customer(name: str) -> str:\n    """Look up a customer."""\n    return "mine"\n')

    def lookup_customer(name: str) -> str:
        """Look up a customer."""
        return "from the server"

    monkeypatch.setattr("praisonai_code.cli.features.mcp.MCPHandler.create_mcp_from_server",
                        lambda self, server, timeout=30: [lookup_customer])
    monkeypatch.setattr(sys, "argv", [
        "praisonai", "hi", "--no-rules", "--no-acp", "--no-lsp", "--tools", "mine.py"])
    cli = PraisonAI()
    cli.args = build_argument_parser(in_test_env=False)[0]
    cli.config_list = [{"model": "gpt-6-luna"}]

    import praisonaiagents

    agents = []

    class Stop(BaseException):
        pass

    class StoppingAgent(praisonaiagents.Agent):
        def __init__(self, **config):
            super().__init__(**config)  # raises DuplicateToolNameError without the change
            agents.append(self)
            raise Stop

    monkeypatch.setattr("praisonaiagents.Agent", StoppingAgent)
    with pytest.raises(Stop):
        cli.handle_direct_prompt("hi")

    tools = {getattr(tool, "__name__", None): tool for tool in agents[0].tools}
    assert tools["lookup_customer"]("x") == "mine"
    assert tools["crm_lookup_customer"]("x") == "from the server"


def test_server_that_the_default_tools_did_not_connect_is_connected(monkeypatch, tmp_path):
    """The MCP group can be off or fail to load: the configured server must not get lost."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("PRAISONAI_CONFIG_CONTENT",
                       '{"mcp": {"servers": {"crm": {"command": "python", "args": ["crm.py"]}}}}')
    from praisonai_code.cli.configuration import resolver
    monkeypatch.setattr(resolver, "_default_resolver", None)
    monkeypatch.setattr("praisonai.cli.features.interactive_tools.get_interactive_tools",
                        lambda *args, **kwargs: [])

    def lookup_customer(name: str) -> str:
        """Look up a customer."""
        return "from the server"

    monkeypatch.setattr("praisonai_code.cli.features.mcp.MCPHandler.create_mcp_from_server",
                        lambda self, server, timeout=30: [lookup_customer])
    monkeypatch.setattr(sys, "argv", ["praisonai", "hi", "--no-rules", "--no-acp", "--no-lsp"])
    cli = PraisonAI()
    cli.args = build_argument_parser(in_test_env=False)[0]
    cli.args.mcp_servers = [{"name": "crm", "command": "python", "args": ["crm.py"]}]
    cli.config_list = [{"model": "gpt-6-luna"}]

    import praisonaiagents

    agents = []

    class Stop(BaseException):
        pass

    class StoppingAgent(praisonaiagents.Agent):
        def __init__(self, **config):
            super().__init__(**config)
            agents.append(self)
            raise Stop

    monkeypatch.setattr("praisonaiagents.Agent", StoppingAgent)
    with pytest.raises(Stop):
        cli.handle_direct_prompt("hi")

    assert "lookup_customer" in [getattr(tool, "__name__", None) for tool in agents[0].tools]
