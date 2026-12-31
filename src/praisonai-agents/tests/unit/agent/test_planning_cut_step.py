"""A plan ends with the step that a time limit or a cancel cut short, on both model routes."""
import asyncio
import json
from types import SimpleNamespace

import pytest

pytest.importorskip("litellm")

from praisonaiagents.config.feature_configs import ExecutionConfig  # noqa: E402
from praisonaiagents.planning.plan import Plan, PlanStep  # noqa: E402
from tests.unit.agent.test_turn_time_limit import Token, _own_home, make, server  # noqa: E402,F401  (fixtures)

LIMIT = 0.8  # the first step must fit in, on a slow machine too
STEPS = [f"step {i}" for i in (1, 2, 3)]


class Planner:
    def create_plan_sync(self, request, agents):
        return Plan(name="p", steps=[PlanStep(description=step) for step in STEPS])


def planning_agent(server, route, silent_at, **kw):
    """An agent with a plan of three steps. The model gives no answer to turn number ``silent_at``."""
    agent = make(server, route, planning=True, **kw)
    agent._get_planning_agent = Planner
    chat, agent.asked = agent.chat, []

    def step(prompt, **kwargs):
        agent.asked.append(prompt)
        if len(agent.asked) == silent_at:
            server.mode = "silent"
        return chat(prompt, **kwargs)

    agent.chat = step
    return agent


def assert_ends(agent, route, reason, **kwargs):
    if route == "native":
        with pytest.raises(InterruptedError):
            agent.start("go", **kwargs)
    else:
        assert agent.start("go", **kwargs).startswith("Task interrupted")
    assert agent.last_stop_reason == reason


@pytest.mark.parametrize("route", ["native", "litellm"])
@pytest.mark.parametrize("silent_at", [1, 2, 4])  # 4 is the turn that writes the report
def test_time_limit_in_a_step_ends_the_plan(server, route, silent_at):
    agent = planning_agent(server, route, silent_at, execution=ExecutionConfig(max_execution_time=LIMIT))
    assert_ends(agent, route, "timeout")
    assert len(agent.asked) == server.requests == silent_at
    assert not any("Task interrupted" in prompt for prompt in agent.asked)


@pytest.mark.parametrize("route", ["native", "litellm"])
def test_cancel_in_a_step_ends_the_plan(server, route):
    agent = planning_agent(server, route, 2)
    assert_ends(agent, route, "cancelled", cancel_token=Token().later(LIMIT))
    assert len(agent.asked) == server.requests == 2


def scripted(server, reasons):
    """An agent whose turns end with ``reasons``, one after the other, and always with a text."""
    agent = make(server, "native", planning=True)
    agent._get_planning_agent = Planner
    agent.asked = []

    def turn(prompt, **kwargs):
        agent.asked.append(prompt)
        agent._last_stop_reason = reasons[len(agent.asked) - 1]
        return f"text {len(agent.asked)}"

    async def aturn(prompt, **kwargs):
        return turn(prompt)

    async def plan(**kwargs):
        text = json.dumps({"steps": [{"description": step} for step in STEPS]})
        return SimpleNamespace(choices=[SimpleNamespace(
            finish_reason="stop", message=SimpleNamespace(content=text, tool_calls=None))], usage=None)

    planner = type(agent)(name="planner", instructions="x", llm="gpt-4o-mini", planning=True)._get_planning_agent()
    planner.create_plan_sync = Planner().create_plan_sync
    agent._get_planning_agent = lambda: planner
    agent.chat, agent.achat, agent._achat_completion_with_retry_dispatch = turn, aturn, plan
    return agent


def start(agent, mode):
    return agent.start("go") if mode == "start" else asyncio.run(agent.astart("go"))


@pytest.mark.parametrize("mode", ["start", "astart"])
@pytest.mark.parametrize("reason", ["timeout", "cancelled"])
def test_both_plan_loops_look_at_the_reason(server, mode, reason):
    agent = scripted(server, ["completed", reason, "completed", "completed"])
    assert start(agent, mode) == "text 2"
    assert len(agent.asked) == 2
    assert agent.last_stop_reason == reason


@pytest.mark.parametrize("mode", ["start", "astart"])
def test_a_step_that_used_up_its_tool_rounds_does_not_end_the_plan(server, mode):
    agent = scripted(server, ["completed", "max_steps", "completed", "completed"])
    assert start(agent, mode) == "text 4"
    assert len(agent.asked) == 4
