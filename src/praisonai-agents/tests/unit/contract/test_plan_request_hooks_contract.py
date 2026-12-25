"""The request for a plan passes the same input checks and LLM hooks in start(), run() and astart()."""
import asyncio
import json

import pytest

from praisonaiagents.config.feature_configs import PlanningConfig
from praisonaiagents.hooks import HookEvent, HookResult
from praisonaiagents.hooks.registry import HookRegistry
from tests.unit.contract.test_chat_path_contract import REQUESTS, ROUTES, _agent, lookup, stub  # noqa: F401

PLANNERS = ["same_model", "other_model", "tools"]


def _planning(route, planner):
    if planner == "other_model":
        return PlanningConfig(llm="gpt-4o" if route == "openai_client" else "openai/other-model")
    return PlanningConfig(tools=[lookup]) if planner == "tools" else True


def _turn(agent, mode, prompt):
    return asyncio.run(agent.astart(prompt)) if mode == "astart" else getattr(agent, mode)(prompt)


def _hooks(event, handler):
    registry = HookRegistry()
    registry.register_function(event=event, func=handler)
    return registry


def _rewrite_messages(data):
    for message in data.messages:
        message["content"] = str(message["content"]).replace("4711", "[number]")
    return HookResult.allow()


@pytest.mark.parametrize("planner", PLANNERS)
@pytest.mark.parametrize("mode", ["start", "run"])
@pytest.mark.parametrize("route", ROUTES)
def test_a_before_llm_rewrite_reaches_the_plan_request(stub, route, mode, planner):  # noqa: F811
    agent = _agent(route, stub, planning=_planning(route, planner), hooks=_hooks(HookEvent.BEFORE_LLM, _rewrite_messages))
    assert _turn(agent, mode, "order 4711") == "hello"
    assert "order [number]" in json.dumps(REQUESTS[0][1])
    assert "4711" not in json.dumps(REQUESTS)


@pytest.mark.parametrize("route, mode, planner", [
    *((route, mode, planner) for route in ROUTES for mode in ("start", "run") for planner in PLANNERS),
    ("openai_client", "astart", "same_model"),  # astart() makes a plan in this setup only
])
@pytest.mark.parametrize("event", [HookEvent.BEFORE_LLM, HookEvent.BEFORE_AGENT])
def test_a_hook_that_denies_stops_before_the_plan_request(stub, route, event, mode, planner):  # noqa: F811
    agent = _agent(route, stub, planning=_planning(route, planner), hooks=_hooks(event, lambda data: HookResult.deny("no")))
    assert _turn(agent, mode, "go") is None
    assert not REQUESTS
    assert agent.last_stop_reason == "planning_failed"


@pytest.mark.parametrize("mode", ["start", "run", "astart"])
def test_an_input_guardrail_sees_the_request_before_the_planner(stub, mode):  # noqa: F811
    class NoNumbers:
        def validate_input(self, content, **kwargs):
            return ("4711" not in content), content

        def __call__(self, output):
            return True, output

    agent = _agent("openai_client", stub, planning=True, guardrails=NoNumbers())
    assert "safety guardrail" in _turn(agent, mode, "order 4711")
    assert not REQUESTS


@pytest.mark.parametrize("planner", PLANNERS)
def test_after_llm_sees_the_plan(stub, planner):  # noqa: F811
    seen = []
    agent = _agent("openai_client", stub, planning=_planning("openai_client", planner),
                   hooks=_hooks(HookEvent.AFTER_LLM, lambda data: seen.append((data.model, data.response))))
    assert agent.start("go") == "hello"
    assert seen[0] == ("gpt-4o" if planner == "other_model" else "gpt-4o-mini", "hello")


def test_a_plan_after_switch_model_uses_the_new_model(stub):  # noqa: F811
    seen = []
    agent = _agent("custom_llm" if "custom_llm" in ROUTES else ROUTES[-1], stub, planning=True,
                   hooks=_hooks(HookEvent.BEFORE_LLM, lambda data: seen.append(data.model)))
    agent.start("go")
    REQUESTS.clear(), seen.clear()
    agent.switch_model("openai/gpt-4o")
    agent.start("go again")
    assert seen[0] == "openai/gpt-4o" and "gpt-4o" == REQUESTS[0][1]["model"]
