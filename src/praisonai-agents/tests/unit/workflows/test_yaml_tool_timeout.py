"""A YAML agent's ``tool_timeout`` stops a slow tool in a workflow run."""
import asyncio
import time

import pytest

from praisonaiagents import Agent
from praisonaiagents.model_harness import ScriptedModel
from praisonaiagents.workflows import YAMLWorkflowParser, yaml_parser

AGENTS = """
agents:
  worker:
    instructions: Work.
    llm: gpt-4o-mini
    tools: [slow_tool]
    tool_timeout: {timeout}
"""
ROLES = """
roles:
  worker:
    role: Worker
    backstory: Work.
    llm: gpt-4o-mini
    tools: [slow_tool]
    tool_timeout: {timeout}
"""
STEPS = """
name: demo
steps:
  - agent: worker
    action: Work
"""


def slow_tool() -> str:
    """Take a while."""
    time.sleep(1.5)
    return "slow tool finished"


def _parse(template, timeout):
    parser = YAMLWorkflowParser(tool_registry={"slow_tool": slow_tool})
    return parser.parse_string(STEPS + template.format(timeout=timeout))


@pytest.mark.parametrize("template", [AGENTS, ROLES])
@pytest.mark.parametrize("timeout, expected", [(7, 7), (0.5, 0.5), (0, None), ("true", None)])
def test_tool_timeout_reaches_the_agent(template, timeout, expected):
    assert _parse(template, timeout).steps[0].agent._tool_timeout == expected


@pytest.mark.parametrize("use_async", [False, True])
def test_slow_tool_is_stopped(use_async, monkeypatch):
    model = ScriptedModel([ScriptedModel.tool_call("slow_tool"), "gave up"])
    monkeypatch.setattr(
        yaml_parser, "Agent", lambda **kwargs: Agent(**{**kwargs, "llm": model}))
    workflow = _parse(AGENTS, 0.2)

    result = asyncio.run(workflow.astart("go")) if use_async else workflow.start("go")

    assert "gave up" in result["output"]
    seen = str(model.requests[-1].messages)
    assert "timed out" in seen
    assert "slow tool finished" not in seen


@pytest.mark.parametrize("limit, stopped", [(None, False), (0.2, True), (0, False)])
@pytest.mark.parametrize("nested", [False, True])
def test_the_limit_of_the_run_holds_in_an_included_recipe(tmp_path, monkeypatch, limit, stopped, nested):
    recipe = tmp_path / "helper"
    recipe.mkdir()
    (recipe / "agents.yaml").write_text(STEPS + AGENTS.format(timeout=60))
    (recipe / "tools.py").write_text(
        "import time\n\ndef slow_tool() -> str:\n"
        "    '''Take a while.'''\n    time.sleep(0.6)\n    return 'slow tool finished'\n")
    (tmp_path / "outer").mkdir()
    (tmp_path / "outer" / "agents.yaml").write_text("name: outer\nsteps:\n  - include: helper\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_ALLOW_LOCAL_TOOLS", "1")
    model = ScriptedModel([ScriptedModel.tool_call("slow_tool"), "the end"])
    monkeypatch.setattr(
        yaml_parser, "Agent", lambda **kwargs: Agent(**{**kwargs, "llm": model}))
    workflow = YAMLWorkflowParser().parse_string(
        f"name: main\nsteps:\n  - include: {'outer' if nested else 'helper'}\n")
    if limit is not None:
        workflow._tool_timeout = limit

    assert workflow.start("go")["output"] == "the end"

    seen = str(model.requests[-1].messages)
    assert ("timed out" in seen) is stopped
    assert ("slow tool finished" in seen) is not stopped
