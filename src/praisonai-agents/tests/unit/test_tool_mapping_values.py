"""Model-typed JSON object values should reach the tool as model instances."""

import asyncio
from typing import Dict, List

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
