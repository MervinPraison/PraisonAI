"""`web_search` and `clarify` are tools, and also names of loaded submodules."""
import pytest

import praisonaiagents.tools.clarify as clarify_module
import praisonaiagents.tools.web_search as search_module
from praisonaiagents import Agent
from praisonaiagents.mcp import mcp_server
from praisonaiagents.tools import registry
from praisonaiagents.tools.resolver import resolve_tool_name
from praisonaiagents.workflows.yaml_parser import YAMLWorkflowParser

search_web = search_module.search_web


@pytest.fixture(autouse=True)
def _own_home(monkeypatch, tmp_path):
    # These tests exercise built-in fallback. Explicitly registered tools
    # from other tests win lookup precedence by design.
    monkeypatch.setattr(registry, "_global_registry", registry.ToolRegistry(discovery_enabled=False))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))


def test_agent_offers_the_search_tool_to_the_model():
    agent = Agent(name="a", instructions="x", tools=["web_search"])
    assert agent.tools == [search_web]
    schemas = agent._format_tools_for_completion(agent.tools)
    assert [s["function"]["name"] for s in schemas] == ["search_web"]


def test_both_names_together_offer_one_tool():
    agent = Agent(name="a", instructions="x", tools=["search_web", "web_search"])
    schemas = agent._format_tools_for_completion(agent.tools)
    assert [s["function"]["name"] for s in schemas] == ["search_web"]


def test_workflow_file_gives_the_search_tool():
    workflow = YAMLWorkflowParser().parse_string("""
name: w
agents:
  a:
    role: r
    goal: g
    tools: [no_such_tool, web_search]
steps:
  - agent: a
    action: find
""")
    assert workflow.steps[0].tools == [search_web]


def test_mcp_server_serves_the_search_tool(monkeypatch):
    served = []
    monkeypatch.setattr(mcp_server.ToolsMCPServer, "run_stdio",
                        lambda self: served.extend(self.tools))
    mcp_server.launch_tools_mcp_server(tool_names=["clarify", "web_search"])  # clarify cannot be served
    assert served == [search_web]


def test_clarify_gives_the_tool():
    assert resolve_tool_name("clarify") is clarify_module.clarify


@pytest.mark.parametrize("name", ["shell_tools", "jira_tools"])
def test_names_of_whole_modules_still_give_the_module(name):
    assert resolve_tool_name(name).__name__ == f"praisonaiagents.tools.{name}"
