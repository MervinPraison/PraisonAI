"""The request for a plan passes the same input checks and LLM hooks in start(), run() and astart()."""
import asyncio
import json
import time

import pytest

from praisonaiagents.config.feature_configs import PlanningConfig
from praisonaiagents.hooks import HookEvent, HookResult
from praisonaiagents.hooks.registry import HookRegistry
from tests.unit.contract import test_chat_path_contract as contract
from tests.unit.contract.test_chat_path_contract import REQUESTS, ROUTES, STATE, _agent, lookup, stub  # noqa: F401

PLANNERS = ["same_model", "other_model", "tools"]
MODES = ["start", "run", "astart"]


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
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("route", ROUTES)
def test_a_before_llm_rewrite_reaches_the_plan_request(stub, route, mode, planner):  # noqa: F811
    agent = _agent(route, stub, planning=_planning(route, planner), hooks=_hooks(HookEvent.BEFORE_LLM, _rewrite_messages))
    assert _turn(agent, mode, "order 4711") == "hello"
    assert "order [number]" in json.dumps(REQUESTS[0][1])
    assert "4711" not in json.dumps(REQUESTS)


@pytest.mark.parametrize("planner", PLANNERS)
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("route", ROUTES)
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


@pytest.mark.parametrize("method", ["arun", "astart"])
@pytest.mark.parametrize("route", ["litellm_chat", "litellm_responses"])
def test_an_async_plan_sends_the_plan_then_each_step_then_the_final_request(
        stub, monkeypatch, capsys, route, method):  # noqa: F811
    plan = json.dumps({"steps": [{"description": "Check the source"}, {"description": "Verify the result"}]})
    replies = [plan, "checked source", "verified result", "compiled report"]

    def text():
        return replies[len(REQUESTS) - 1]  # the stub records a request before it answers

    monkeypatch.setattr(contract, "_chat_reply", lambda req: ({"role": "assistant", "content": text()}, "stop"))
    monkeypatch.setattr(contract, "_responses_output", lambda req: [{
        "type": "message", "id": "m", "status": "completed", "role": "assistant",
        "content": [{"type": "output_text", "text": text(), "annotations": []}]}])
    agent = _agent(route, stub, planning=True)

    assert asyncio.run(getattr(agent, method)("Prepare the report")) == "compiled report"

    planning, first, second, final = [
        json.dumps((body.get("messages") or body["input"])[-1]) for _, body in REQUESTS]
    assert "expert planning specialist" in planning and "Prepare the report" in planning
    assert "Check the source" in first
    assert "Verify the result" in second
    assert "checked source" in final and "verified result" in final
    assert agent.last_stop_reason == "completed"
    assert "planning specialist" not in capsys.readouterr().out


@pytest.mark.parametrize("planner", PLANNERS)
def test_an_async_plan_that_the_provider_filtered_runs_no_step(stub, monkeypatch, planner):  # noqa: F811
    monkeypatch.setattr(contract, "_chat_reply", lambda req: (
        {"role": "assistant", "content": '{"steps": [{"description": "Partial plan"}]}'}, "content_filter"))
    agent = _agent("litellm_chat", stub, planning=_planning("litellm_chat", planner))

    assert _turn(agent, "astart", "go") is None
    assert len(REQUESTS) == 1
    assert agent.last_stop_reason == "content_filtered"


@pytest.mark.parametrize("limit", ["timeout", "max_execution_time"])
@pytest.mark.parametrize("planner", PLANNERS)
def test_a_time_limit_does_not_wait_for_the_plan_request(stub, planner, limit):  # noqa: F811
    agent = _agent("litellm_chat", stub, planning=_planning("litellm_chat", planner))
    asyncio.run(agent.achat("warm up"))  # loading LiteLLM must not use up the limit
    REQUESTS.clear()
    STATE["delay"] = 5.0

    started = time.monotonic()
    if limit == "timeout":
        outcome = asyncio.run(agent.astart("go", return_outcome=True, timeout=1.5))
        assert outcome.reason == "hard_timeout"
    else:
        agent.max_execution_time = 1.5
        with pytest.raises(InterruptedError):
            asyncio.run(agent.astart("go"))
        assert agent.last_stop_reason == "timeout"

    assert time.monotonic() - started < 4.5  # asyncio.run() also waits for the worker thread
    assert len(REQUESTS) <= 1  # no step


def test_a_plan_after_switch_model_uses_the_new_model(stub):  # noqa: F811
    seen = []
    agent = _agent("custom_llm" if "custom_llm" in ROUTES else ROUTES[-1], stub, planning=True,
                   hooks=_hooks(HookEvent.BEFORE_LLM, lambda data: seen.append(data.model)))
    agent.start("go")
    REQUESTS.clear(), seen.clear()
    agent.switch_model("openai/gpt-4o")
    agent.start("go again")
    assert seen[0] == "openai/gpt-4o" and "gpt-4o" == REQUESTS[0][1]["model"]
