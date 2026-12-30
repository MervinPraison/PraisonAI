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
