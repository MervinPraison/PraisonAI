"""Regression: ``AgentsGenerator.build_agents()`` must honour workflow YAMLs.

Before the fix, ``build_agents()`` always went through the flat
``roles:``/``agents:`` adapter builder, so for ``process: workflow`` YAMLs it
returned agents that differed from what a real run executes (or ``[]`` for a
steps-only workflow). It now builds through ``_build_yaml_workflow`` like the
run paths and returns the agents reachable from the parsed steps.
"""
import logging
import textwrap
from unittest.mock import patch

import pytest

pytest.importorskip("praisonaiagents")

from praisonaiagents import Agent  # noqa: E402

from praisonai.agents_generator import AgentsGenerator  # noqa: E402


def _bare_generator():
    gen = AgentsGenerator.__new__(AgentsGenerator)
    gen.logger = logging.getLogger(__name__)
    return gen


def _agent(name):
    return Agent(name=name, instructions=f"You are {name}.", llm="gpt-4o-mini")


def test_collect_workflow_agents_walks_patterns_in_order_and_dedupes():
    from praisonaiagents import Task
    from praisonaiagents.workflows import Workflow, loop, parallel, repeat, route

    a, b, c, d, e, f = (_agent(n) for n in "abcdef")
    task_step = Task(name="t", description="do it", agent=f)

    def fn_step(ctx):  # plain function steps are leaves, not walked
        return "ok"

    workflow = Workflow(
        name="wf",
        steps=[
            a,
            route({"x": [b], "default": [c]}),
            parallel([c, d]),
            loop(step=e, over="items"),
            repeat(a, until=lambda ctx: True, max_iterations=2),
            task_step,
            fn_step,
        ],
    )

    gen = _bare_generator()
    with patch.object(gen, "_load_config", return_value={"process": "workflow"}):
        with patch.object(gen, "_build_yaml_workflow", return_value=(workflow, None)):
            agents = gen.build_agents()

    assert agents == [a, b, c, d, e, f]


def test_build_agents_uses_workflow_branch_for_workflow_yaml():
    from praisonaiagents.workflows import Workflow

    a, b = _agent("a"), _agent("b")
    workflow = Workflow(name="wf", steps=[a, b])
    gen = _bare_generator()

    with patch.object(
        AgentsGenerator, "_load_config", return_value={"process": "workflow"}
    ), patch.object(
        AgentsGenerator, "_build_yaml_workflow", return_value=(workflow, "topic")
    ) as build_wf, patch.object(
        AgentsGenerator,
        "_prepare_for_run",
        side_effect=AssertionError("flat adapter path must not run"),
    ):
        agents = gen.build_agents()

    build_wf.assert_called_once()
    assert agents == [a, b]


def test_build_agents_steps_only_workflow_yaml_returns_step_agents():
    """A real parsed steps-only workflow YAML yields its step agents, not []."""
    yaml_content = textwrap.dedent(
        """
        name: wf
        process: workflow
        workflow:
          default_llm: gpt-4.1-mini
        agents:
          classifier:
            role: Classifier
            goal: Classify
            instructions: Classify the input.
          writer:
            role: Writer
            goal: Write
            instructions: Write the answer.
          reviewer:
            role: Reviewer
            goal: Review
            instructions: Review the answer.
            llm: gpt-4o
        steps:
          - agent: classifier
          - route:
              short: [writer]
              default: [reviewer]
        """
    )
    gen = AgentsGenerator(agent_file=None, framework="praisonai", config_list=[], agent_yaml=yaml_content)
    agents = gen.build_agents()

    assert agents[0].role == "Classifier"
    assert sorted(agent.role for agent in agents[1:]) == ["Reviewer", "Writer"]
    assert {agent.role: agent.llm for agent in agents} == {
        "Classifier": "gpt-4.1-mini",
        "Reviewer": "gpt-4o",
        "Writer": "gpt-4.1-mini",
    }
