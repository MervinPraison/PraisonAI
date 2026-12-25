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
