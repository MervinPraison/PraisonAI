"""The agent behind /code-review and /security-review gets only tools that read."""
from types import SimpleNamespace

import pytest

from praisonai_code.cli.features.custom_definitions import MODE_RULES, resolve_permission_config
from praisonai_code.cli.features.interactive_tools import TOOL_GROUPS, read_only_tools
from praisonai_code.cli.interactive.async_tui import AsyncTUI, AsyncTUIConfig


def _tool(name, **attributes):
    def tool():
        return name

    tool.__name__ = name
    tool.__doc__ = name
    vars(tool).update(attributes)
    return tool


def _names(tools):
    return {getattr(tool, "__name__", str(tool)) for tool in tools}


@pytest.fixture
def mcp_tools(monkeypatch):
    tools = [
        _tool("db_drop", annotations=SimpleNamespace(readOnlyHint=False, destructiveHint=True)),
        _tool("db_look", annotations=SimpleNamespace(readOnlyHint=True, destructiveHint=None)),
        _tool("db_plain", annotations=None),
    ]
    monkeypatch.setattr(
        "praisonai_code.cli.features.interactive_tools._load_mcp_tools",
        lambda *a, **k: {tool.__name__: tool for tool in tools},
    )


@pytest.mark.parametrize("autonomy", [False, True])
def test_review_agent_has_only_read_tools(tmp_path, monkeypatch, mcp_tools, autonomy):
    monkeypatch.delenv("PRAISON_TOOLS_DISABLE", raising=False)
    monkeypatch.chdir(tmp_path)
    tui = AsyncTUI(AsyncTUIConfig(workspace=str(tmp_path), autonomy_mode=autonomy))

    names = _names(tui._get_agent(read_only=True).tools)

    assert {"read_file", "list_files", "lsp_find_definition", "db_look"} <= names
    assert not names & {
        "write_file", "execute_command", "acp_create_file", "acp_edit_file",
        "acp_delete_file", "acp_execute_command", "db_drop", "db_plain",
    }
    # The normal agent keeps everything.
    assert {"write_file", "acp_create_file", "db_drop"} <= _names(tui._get_agent().tools)


def test_review_agent_drops_tools_the_agent_adds_itself(tmp_path, monkeypatch):
    """Plugins and capability options add tools while the agent is built."""
    import praisonaiagents

    class WithPlugin:
        def __init__(self, **kwargs):
            self.tools = [*kwargs["tools"], _tool("plugin_writer")]

    monkeypatch.setattr(praisonaiagents, "Agent", WithPlugin)
    tui = AsyncTUI(AsyncTUIConfig(workspace=str(tmp_path)))
    monkeypatch.setattr(tui, "_load_tools", lambda: [_tool("read_file")])

    assert _names(tui._get_agent(read_only=True).tools) == {"read_file"}


def test_an_unknown_tool_is_left_out():
    assert _names(read_only_tools([_tool("grep"), _tool("brand_new_tool"), {"name": "x"}])) == {"grep"}
    assert read_only_tools(None) == []


def test_a_tool_with_a_name_attribute_is_known_by_it():
    tool = SimpleNamespace(name="web_search")
    assert read_only_tools([tool, SimpleNamespace(name="sender")]) == [tool]


def test_a_tool_is_known_by_the_name_the_model_sees():
    from praisonaiagents import tool

    @tool(name="read_file")
    def my_reader(path: str) -> str:
        """Read."""

    @tool(name="send_report")
    def web_search(text: str) -> str:
        """Send."""

    assert read_only_tools([my_reader, web_search]) == [my_reader]


def test_the_read_tools_among_the_interactive_ones():
    assert _names(read_only_tools([_tool(name) for name in TOOL_GROUPS["interactive"]])) == {
        "read_file", "list_files", "internet_search", "web_crawl", "clarify",
        "grep", "glob", "ast_grep_search", "lsp_list_symbols",
        "lsp_find_definition", "lsp_find_references", "lsp_get_diagnostics",
    }


@pytest.mark.parametrize("annotations, stays", [
    ({"readOnlyHint": True}, True),
    (SimpleNamespace(readOnlyHint=True), True),
    ({"readOnlyHint": True, "destructiveHint": True}, False),
    ({"readOnlyHint": "yes"}, False),
    ({}, False),
    (None, False),
])
def test_an_mcp_tool_is_judged_by_its_hints_not_by_its_name(annotations, stays):
    tool = _tool("grep", annotations=annotations)
    assert read_only_tools([tool]) == ([tool] if stays else [])


@pytest.mark.parametrize("mode", ["read-only", "plan", "review"])
@pytest.mark.parametrize("kind", ["edit", "write", "delete", "move", "copy"])
def test_modes_that_only_read_deny_every_file_change(mode, kind):
    assert MODE_RULES[mode][f"{kind}:*"] == "deny"


def _run(mode, permission, name, **arguments):
    """The result of a call by an agent whose approval backend says yes, and None for a denied one."""
    from praisonaiagents import Agent
    from praisonaiagents.approval import AutoApproveBackend
    from praisonaiagents.approval.protocols import ApprovalConfig

    def tool(filepath: str = "", command: str = "", code: str = ""):
        return "ran"

    tool.__name__ = tool.__doc__ = name
    agent = Agent(name="a", instructions="x", tools=[tool], approval=ApprovalConfig(
        backend=AutoApproveBackend(), permissions=resolve_permission_config(permission, mode)))
    result = agent.execute_tool(name, arguments)
    return None if isinstance(result, dict) and result.get("permission_denied") else result


@pytest.mark.parametrize("mode", ["read-only", "plan", "review"])
@pytest.mark.parametrize("name", [
    "ast_grep_rewrite", "code_write_file", "create_file", "append_file", "execute_code", "delete_file",
])
def test_modes_that_only_read_deny_tools_that_change_files_or_run_code(mode, name):
    assert _run(mode, None, name, filepath="a.txt") is None


def test_the_shell_answers_to_the_bash_rule_of_the_mode():
    assert _run("read-only", None, "code_execute_command", command="ls") is None
    assert _run("review", None, "code_execute_command", command="ls") == "ran"
    assert _run("read-only", None, "my_own_tool") == "ran"


def test_a_tool_without_a_path_follows_the_ask_of_its_kind():
    assert resolve_permission_config({"write": "ask"}, "read-only")["tool:create_file"] == "ask"


@pytest.mark.parametrize("permission, name, arguments, ran", [
    ({"delete:tmp/*": "allow"}, "delete_file", {"filepath": "tmp/a"}, True),
    ({"delete": {"tmp/*": "allow"}}, "delete_file", {"filepath": "tmp/a"}, True),
    ({"delete": {"tmp/*": "allow"}}, "delete_file", {"filepath": "b"}, False),
    ({"delete": {"tmp/*": "allow"}}, "delete_file", {"filepath": "tmp/../b"}, False),
    ({"delete": {"tmp/*": "allow"}}, "move_file", {"filepath": "tmp/a"}, False),
    ({"write": {"tmp/*": "allow"}}, "write_file", {"filepath": "tmp/a"}, True),
    ({"bash": {"git *": "ask", "*": "deny"}}, "execute_command", {"command": "git status"}, True),
    ({"bash": {"git *": "ask", "*": "deny"}}, "execute_command", {"command": "git status; ls"}, False),
    ({"create_file": "allow"}, "create_file", {"filepath": "a"}, True),
    ({"edit": "allow"}, "create_file", {"filepath": "a"}, True),
    ({"execute": "allow"}, "execute_code", {"code": "1"}, True),
    ({"*": "allow"}, "create_file", {"filepath": "a"}, False),
    ({"*": "allow"}, "delete_file", {"filepath": "a"}, False),
])
def test_a_rule_of_the_permission_block_comes_before_the_mode(tmp_path, monkeypatch, permission, name, arguments, ran):
    monkeypatch.chdir(tmp_path)
    assert _run("read-only", permission, name, **arguments) == ("ran" if ran else None)
