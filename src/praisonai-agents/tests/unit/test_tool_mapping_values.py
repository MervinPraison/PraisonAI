"""Model-typed JSON object values should reach the tool as model instances."""

import asyncio
import collections.abc
from typing import (
    Annotated, Any, Collection, Dict, Iterable, List, Mapping, MutableMapping, MutableSequence,
    Optional, Sequence, Union,
)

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


@pytest.mark.parametrize("annotation", [
    Sequence[Destination],
    MutableSequence[Destination],
    Collection[Destination],
    Iterable[Destination],
    Optional[Sequence[Destination]],
    Union[Sequence[Destination], int],
    Annotated[Sequence[Destination], "stops"],
    collections.abc.Sequence[Destination],
])
@pytest.mark.parametrize("value", [[{"city": "Lima"}], '[{"city": "Lima"}]'])
def test_array_annotations_convert_their_items(annotation, value):
    def tool(stops):
        """Annotations are set below."""

    tool.__annotations__ = {"stops": annotation}
    cast = ToolExecutionMixin()._cast_arguments(tool, {"stops": value})
    assert cast == {"stops": [Destination(city="Lima")]}


@pytest.mark.parametrize("annotation", [Sequence[str], Iterable[str], Sequence, Sequence[Destination]])
@pytest.mark.parametrize("text", ["abc", "12", "[draft] hello", ""])
def test_plain_text_is_never_split_or_parsed_as_a_sequence(annotation, text):
    assert _coerce_value(text, annotation) is text


@pytest.mark.parametrize("annotation, value", [
    (Sequence, [{"city": "Lima"}]),
    (Mapping, {"a": {"city": "Lima"}}),
    (Sequence[int], ("1", "2")),
    (Mapping[int, int], {"1": "2"}),
    (Sequence[Any], ["1"]),
])
def test_values_with_nothing_to_convert_keep_their_identity(annotation, value):
    assert _coerce_value(value, annotation) is value


@pytest.mark.parametrize("annotation, value, expected", [
    (Union[Mapping[str, Any], Destination], {"city": "Lima"}, Destination(city="Lima")),
    (Union[Sequence[str], List[Destination]], [{"city": "Lima"}], [Destination(city="Lima")]),
])
def test_abstract_union_member_leaves_the_value_to_the_next_one(annotation, value, expected):
    assert _coerce_value(value, annotation) == expected


def test_input_guardrail_sees_the_json_and_its_rewrite_is_converted(tmp_path, monkeypatch):
    """Same order as for ``List`` and ``Dict``: check the JSON, then convert."""
    from praisonaiagents import Agent
    from praisonaiagents.tools.decorator import FunctionTool

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)

    def only_lima(arguments):
        if arguments["routes"]["001"][0]["city"] != "Lima":
            return False, "unknown city"
        return True, {"routes": {"001": [{"city": "Cusco"}]}}

    guarded = FunctionTool(itinerary, input_guardrails=[only_lima])
    agent = Agent(name="router", instructions="route", llm="gpt-4o-mini", tools=[guarded])
    assert agent.execute_tool("itinerary", {"routes": {"001": [{"city": "Lima"}]}}) == "Cusco"
    denied = agent.execute_tool("itinerary", {"routes": {"001": [{"city": "Oslo"}]}})
    assert denied["guardrail_denied"] is True
