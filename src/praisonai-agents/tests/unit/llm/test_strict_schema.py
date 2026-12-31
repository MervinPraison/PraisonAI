"""Strict structured output needs closed objects: OpenAI answers 400 to an open one."""
from typing import Dict, List, Optional, Union

import pytest
from pydantic import BaseModel

from praisonaiagents import Agent
from praisonaiagents.llm._strict_schema import strict_schema
from praisonaiagents.llm.llm import LLM


class Part(BaseModel):
    name: str
    size: int = 1


class Report(BaseModel):
    title: str
    parts: List[Part]
    best: Optional[Part] = None
    either: Union[Part, str]


def _objects(schema):
    if isinstance(schema, dict):
        if schema.get("type") == "object":
            yield schema
        for value in schema.values():
            yield from _objects(value)
    elif isinstance(schema, list):
        for value in schema:
            yield from _objects(value)


def _assert_strict(schema):
    objects = list(_objects(schema))
    assert len(objects) == 2
    for part in objects:
        assert part["additionalProperties"] is False and part["required"] == list(part["properties"])


@pytest.mark.parametrize("given", [Report, Report.model_json_schema()], ids=["model", "dict"])
def test_every_route_sends_a_strict_schema(given):
    output = {"output_pydantic" if given is Report else "output_json": given}
    llm = LLM(model="openai/gpt-4o-mini", api_key="test")
    messages = [{"role": "user", "content": "hi"}]
    _assert_strict(llm._build_completion_params(messages=messages, **output)["response_format"]["json_schema"]["schema"])
    _assert_strict(llm._build_responses_params(messages, **output)["text"]["format"]["schema"])
    _assert_strict(Agent(instructions="x")._build_response_format(given)["json_schema"]["schema"])


def test_the_given_schema_is_not_changed():
    given = {"type": "object", "properties": {"a": {"type": "object", "properties": {"b": {"type": "string"}}},
                                              "c": {"anyOf": [{"type": "object", "properties": {}}, {"type": "null"}]}}}
    before = repr(given)
    strict = strict_schema(given)
    assert repr(given) == before
    assert strict["properties"]["a"]["required"] == ["b"]
    assert strict["properties"]["c"]["anyOf"][0]["additionalProperties"] is False


def test_a_map_stays_open_where_asked():
    class Counts(BaseModel):
        by_name: Dict[str, int]

    given = Counts.model_json_schema()
    assert strict_schema(given)["properties"]["by_name"]["additionalProperties"] is False
    assert strict_schema(given, close_maps=False)["properties"]["by_name"]["additionalProperties"] == {"type": "integer"}
    anything = {"type": "object", "additionalProperties": {}}
    assert strict_schema(anything, close_maps=False)["additionalProperties"] == {}
