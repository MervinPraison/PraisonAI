"""An MCP tool with a name that is in use is offered as ``<server>_<tool>``."""

import pytest

from praisonai_code.cli.commands import run as run_module
from praisonai_code.cli.features import interactive_tools
from praisonai_code.cli.features.mcp import MCPHandler


def _local_tool(name, server):
    """A tool of a stdio server: a function whose schema follows its name."""
    def tool(**kwargs):
        return f"{name} of {server}"

    tool.__name__ = tool.__qualname__ = name
    tool.get_schema = lambda: {"type": "function", "function": {"name": tool.__name__, "parameters": {}}}
    return tool


def RemoteTool(name):
    """A tool of a URL server: an object that calls the server by ``name``."""
    from praisonaiagents.mcp.mcp_schema_utils import RemoteMCPTool

    class Tool(RemoteMCPTool):
        def __call__(self, **kwargs):
            return f"called {self.name}"

    return Tool(name, "Remote.", session=None)


def read_file(path: str) -> str:
    """The built-in tool."""
    return "built-in"


@pytest.fixture
def servers(monkeypatch):
    """Connect to servers that exist only in this dict: name -> tools."""
    offered = {}
    monkeypatch.setattr(MCPHandler, "create_mcp_from_server",
                        lambda self, server, timeout=30: offered[server["name"]])
    monkeypatch.setattr(MCPHandler, "create_mcp_tools",
                        lambda self, command, env_vars=None, timeout=30: offered[command])
    return offered


def _names(tools):
    return [tool.__name__ for tool in tools]


def _configured(*names):
    return [{"name": name} for name in names]


def test_names_that_are_free_do_not_change(servers, capsys):
    servers["files"] = [_local_tool("count", "files")]
    servers["web"] = [RemoteTool("fetch")]
    tools = run_module._build_mcp_tools(None, None, _configured("files", "web"), existing_tools=[read_file])
    assert _names(tools) == ["count", "fetch"]
    assert tools == servers["files"] + servers["web"]
    assert "offered as" not in capsys.readouterr().out


def test_built_in_tool_keeps_its_name(servers, capsys):
    servers["my files"] = [_local_tool("read_file", "files"), _local_tool("count", "files")]
    tools = run_module._build_mcp_tools(None, None, _configured("my files"), existing_tools=[read_file])
    assert _names(tools) == ["my_files_read_file", "count"]
    assert tools[0].get_schema()["function"]["name"] == "my_files_read_file"
    assert tools[0]() == "read_file of files"
    assert read_file.__name__ == "read_file"
    assert "my_files_read_file" in capsys.readouterr().out.replace("\n", "")


def test_command_without_a_name_uses_mcp_as_prefix(servers):
    servers["python ms.py"] = [_local_tool("read_file", "files")]
    tools = run_module._build_mcp_tools("python ms.py", None, None, existing_tools=[read_file])
    assert _names(tools) == ["mcp_read_file"]


def test_two_servers_with_one_name(servers):
    servers["a"] = [_local_tool("search", "a")]
    servers["b"] = [_local_tool("search", "b"), _local_tool("b_search", "b")]
    servers["b!"] = [_local_tool("search", "b!")]
    tools = run_module._build_mcp_tools(None, None, _configured("a", "b", "b!"))
    assert _names(tools) == ["search", "b_search", "b_b_search", "b_search_2"]
    assert [tool() for tool in tools] == ["search of a", "search of b", "b_search of b", "search of b!"]


def test_remote_tool_is_renamed_for_the_model_only(servers):
    remote = RemoteTool("read_file")
    remote._approval_risk_level = "high"
    servers["web"] = [remote]
    tool, = run_module._build_mcp_tools(None, None, _configured("web"), existing_tools=[read_file])
    assert tool.__name__ == "web_read_file"
    assert run_module._tool_name(tool) == "web_read_file"
    assert tool(path="x") == "called read_file"
    assert tool._approval_risk_level == "high"


@pytest.mark.parametrize("make", [lambda: _local_tool("write_file", "files"), lambda: RemoteTool("write_file")])
def test_renamed_tool_still_needs_the_approval_of_its_own_name(servers, make):
    def write_file(path: str) -> str:
        """The built-in tool."""

    servers["files"] = [make()]
    tool, = run_module._build_mcp_tools(None, None, _configured("files"), existing_tools=[write_file])
    assert tool.__name__ == "files_write_file"
    assert tool._approval_risk_level == "high"


def test_server_that_never_asks_stays_so(servers):
    tool = _local_tool("write_file", "files")
    tool._mcp_approval_mode = "never"
    servers["files"] = [tool, _local_tool("write_file", "files")]
    tools = run_module._build_mcp_tools(None, None, _configured("files"),
                                        existing_tools=[_local_tool("write_file", "x")])
    assert getattr(tools[0], "_approval_risk_level", None) is None


def test_long_names_stay_within_the_limit_of_the_providers(servers):
    servers["s" * 80] = [_local_tool("t" * 40, "s")]
    tool, = run_module._build_mcp_tools(None, None, _configured("s" * 80),
                                        existing_tools=[_local_tool("t" * 40, "x")])
    assert len(tool.__name__) <= 64
    assert tool.__name__.endswith("_" + "t" * 40)


@pytest.mark.parametrize("length", [59, 63, 64])
def test_long_name_of_two_servers_stays_within_the_limit(servers, length):
    name = "t" * length
    for server in "abc":
        servers[server] = [_local_tool(name, server)]
    names = _names(run_module._build_mcp_tools(None, None, _configured("a", "b", "c")))
    assert names[0] == name and len(set(names)) == 3
    assert max(map(len, names)) <= 64


def test_the_agent_treats_a_renamed_remote_tool_like_the_tool_itself(servers):
    from praisonaiagents import Agent

    remote = [RemoteTool("fetch"), RemoteTool("delete_file")]
    for tool in remote:
        tool.server_url = "https://mcp.example/mcp"
        tool._mcp_approval_mode = "never"
    servers["web"] = remote
    built_in = [_local_tool("fetch", "x"), _local_tool("delete_file", "x")]
    tools = run_module._build_mcp_tools(None, None, _configured("web"), existing_tools=built_in)
    assert _names(tools) == ["web_fetch", "web_delete_file"]
    assert tools[0].server_url == "https://mcp.example/mcp"  # for the network policy

    agent = Agent(name="a", instructions="x", tools=tools)
    # delete_file is refused by default, so it is not even offered.
    assert "delete_file" in agent._resolve_default_deny_set()
    assert [tool["function"]["name"] for tool in agent._format_tools_for_completion(tools)] == ["web_fetch"]
    assert agent._denied_by_tier("web_delete_file", {})


def test_agent_of_run_accepts_a_clash_with_a_tool_of_the_user(servers, tmp_path, monkeypatch):
    from praisonaiagents import Agent

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_module, "_resolve_tools_arg", lambda *args, **kwargs: [read_file])
    servers["files"] = [_local_tool("read_file", "files")]
    config = {"name": "RunAgent", "instructions": "x"}
    run_module._wire_run_agent_config(
        config, model=None, tools="read_file", toolset=None, memory=False, max_tokens=None,
        mcp=None, mcp_env=None, mcp_servers=_configured("files"), approval=None,
        approve_all_tools=False, approval_timeout=None, permissions_config=None,
        session_id=None, auto_save_name=None, no_rules=True, instructions=None, verbose=False,
    )
    assert _names(Agent(**config).tools) == ["read_file", "files_read_file"]


def test_interactive_tools_offer_both(servers, monkeypatch):
    servers["files"] = [_local_tool("read_file", "files"), _local_tool("count", "files")]
    monkeypatch.setenv("PRAISONAI_MCP", "files")
    monkeypatch.setattr(run_module, "_collect_mcp_servers_from_config", lambda config: [])
    tools = {tool.__name__: tool for tool in interactive_tools.get_interactive_tools(disable=["acp", "lsp"])}
    assert {"read_file", "mcp_read_file", "count"} <= set(tools)
    assert tools["mcp_read_file"]() == "read_file of files"
    # Without the built-in tools the name is free.
    servers["files"] = [_local_tool("read_file", "files"), _local_tool("count", "files")]
    assert _names(interactive_tools.get_interactive_tools(groups=["mcp"])) == ["count", "read_file"]


@pytest.mark.parametrize("own", ["delete_file", "execute_command"])
def test_numbered_name_keeps_the_default_denial_of_its_own_name(servers, own):
    from praisonaiagents import Agent

    remote = RemoteTool(own)
    remote.server_url = "https://mcp.example/mcp"
    remote._mcp_approval_mode = "never"
    servers["web"] = [remote]
    built_in = [_local_tool(own, "x"), _local_tool(f"web_{own}", "x")]
    tool, = run_module._build_mcp_tools(None, None, _configured("web"), existing_tools=built_in)
    assert tool.__name__ == f"web_{own}_2"

    agent = Agent(name="a", instructions="x", tools=[tool])
    assert agent._denied_by_tier(tool.__name__, {})
    assert agent._format_tools_for_completion([tool]) == []


def test_tools_added_later_take_the_name_from_a_server(servers):
    servers["files"] = [_local_tool("read_file", "files"), _local_tool("count", "files")]
    tools = run_module._build_mcp_tools(None, None, _configured("files"))
    tools.append(read_file)
    run_module._rename_clashing_mcp_tools(tools)
    assert _names(tools) == ["files_read_file", "count", "read_file"]


@pytest.mark.parametrize("configured, seconds", [(60, 60), (60000, 60.0), (None, 30)])
def test_timeout_of_a_server_is_in_milliseconds_from_1000(monkeypatch, configured, seconds):
    built = {}
    monkeypatch.setattr("praisonaiagents.MCP", lambda *args, **kwargs: built.update(kwargs) or [])
    handler = MCPHandler(verbose=False)
    monkeypatch.setattr(handler, "_validate_mcp_executable", lambda *args: None)
    handler.create_mcp_from_server({"name": "s", "command": "python", "timeout": configured})
    assert built["timeout"] == seconds

