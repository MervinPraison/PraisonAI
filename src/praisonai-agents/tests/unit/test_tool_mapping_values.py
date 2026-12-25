"""Model-typed JSON object values should reach the tool as model instances."""

import asyncio
from typing import Dict, List, Mapping, MutableMapping, MutableSequence, Sequence

import pytest
from pydantic import BaseModel

from praisonaiagents.agent.tool_execution import (
    ToolExecutionMixin, _ToolArgumentError, _coerce_value,
)


class Destination(BaseModel):
    city: str


def route(stops: Dict[str, Destination]) -> str:
    return stops["arrival"].city


def test_dispatch_converts_model_values_without_mutating_the_payload():
    from praisonaiagents import Agent

    agent = Agent(name="router", instructions="route", llm="gpt-4o-mini", tools=[route])
    args = {"stops": {"arrival": {"city": "Oslo"}}}
    assert asyncio.run(agent._execute_tool_async_impl("route", args)) == "Oslo"
    assert args["stops"]["arrival"] == {"city": "Oslo"}


def test_mapping_casts_nested_values_and_preserves_json_keys():
    payload = '{"001": [{"city": "Lima"}]}'
    assert _coerce_value(payload, Dict[str, List[Destination]]) == {
        "001": [Destination(city="Lima")]
    }


def test_dispatch_reports_invalid_model_in_mapping():
    with pytest.raises(_ToolArgumentError, match="city"):
        ToolExecutionMixin()._cast_arguments(route, {"stops": {"arrival": {}}})


def itinerary(routes: Mapping[str, Sequence[Destination]]) -> str:
    return routes["001"][0].city


@pytest.mark.parametrize("use_async", [False, True])
def test_dispatch_converts_models_in_abstract_containers(use_async, tmp_path, monkeypatch):
    from praisonaiagents import Agent

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    agent = Agent(name="router", instructions="route", llm="gpt-4o-mini", tools=[itinerary])
    args = {"routes": {"001": [{"city": "Lima"}]}}
    if use_async:
        result = asyncio.run(agent.execute_tool_async("itinerary", args))
    else:
        result = agent.execute_tool("itinerary", args)
    assert result == "Lima"
    assert args == {"routes": {"001": [{"city": "Lima"}]}}


def test_invalid_model_in_abstract_container_is_reported_before_dispatch():
    with pytest.raises(_ToolArgumentError, match="city"):
        ToolExecutionMixin()._cast_arguments(itinerary, {"routes": {"001": [{}]}})


def test_mutable_container_annotations_also_cast_json_strings():
    assert _coerce_value('{"001": ["3"]}', MutableMapping[str, MutableSequence[int]]) == {"001": [3]}


@pytest.mark.parametrize("use_async", [False, True])
def test_input_guardrail_sees_the_same_destination_as_the_tool(use_async, tmp_path, monkeypatch):
    from praisonaiagents import Agent
    from praisonaiagents.tools import tool

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    checked, received = [], []

    def record(arguments):
        checked.append(arguments["routes"]["001"][0])
        return True, arguments

    @tool(input_guardrails=[record])
    def guarded_route(routes: Mapping[str, Sequence[Destination]]) -> str:
        """Return the destination city."""
        received.append(routes["001"][0])
        return routes["001"][0].city

    agent = Agent(name="router", instructions="route", llm="gpt-4o-mini", tools=[guarded_route])
    args = {"routes": {"001": [{"city": "Lima"}]}}
    if use_async:
        result = asyncio.run(agent.execute_tool_async("guarded_route", args))
    else:
        result = agent.execute_tool("guarded_route", args)

    assert result == "Lima"
    assert checked == received == [Destination(city="Lima")]
    assert checked[0] is received[0]

    invalid = {"routes": {"001": [{}]}}
    if use_async:
        error = asyncio.run(agent.execute_tool_async("guarded_route", invalid))
    else:
        error = agent.execute_tool("guarded_route", invalid)
    assert "city" in str(error)
    assert len(checked) == len(received) == 1


def test_input_guardrail_can_reject_or_rewrite_nested_values(tmp_path, monkeypatch):
    from praisonaiagents import Agent
    from praisonaiagents.tools import tool

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    checked, received = [], []

    def limit(arguments):
        count = arguments["counts"]["A"][0]
        checked.append(count)
        if count == 7:
            return False, "over limit"
        return True, {"counts": {"A": ["8"]}}

    @tool(input_guardrails=[limit])
    def count_items(counts: Dict[str, Sequence[int]]) -> str:
        """Record a count."""
        received.append(counts["A"][0])
        return "ok"

    agent = Agent(name="counter", instructions="count", llm="gpt-4o-mini", tools=[count_items])
    denied = agent.execute_tool("count_items", {"counts": {"A": ["7"]}})
    assert denied["guardrail_denied"] is True
    assert agent.execute_tool("count_items", {"counts": {"A": ["2"]}}) == "ok"
    assert checked == [7, 2]
    assert received == ["8"]  # the guardrail's explicit rewrite is final
