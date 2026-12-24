"""Parameter descriptions in a tool's docstring reach the model's schema."""

from typing import Dict, Optional

import pytest

from praisonaiagents import tool
from praisonaiagents.tools import registry
from praisonaiagents.tools.base import BaseTool
from praisonaiagents.tools.decorator import get_tool_schema
from praisonaiagents.tools.schema import build_tool_definition


def search(query: str, limit: int = 5, weights: Optional[Dict[str, int]] = None) -> dict:
    """Search the web.

    Args:
        query: What to search.
        limit: How many results: at most 50.
        weights: Boost per field.

    Returns:
        dict: the matches
    """
    return {}


class SearchTool(BaseTool):
    name = "search"
    description = "Search the web."

    def run(self, query: str, limit: int = 5, weights: Optional[Dict[str, int]] = None) -> dict:
        return {}

    run.__doc__ = search.__doc__


@pytest.fixture(autouse=True)
def _own_registry(monkeypatch):
    monkeypatch.setattr(registry, "_global_registry", registry.ToolRegistry())


@pytest.mark.parametrize("definition", [
    lambda: build_tool_definition(search),
    lambda: get_tool_schema(search),
    lambda: tool(search).get_schema(),
    lambda: tool(name="find", description="Find things")(search).get_schema(),
    lambda: SearchTool().get_schema(),
], ids=["plain", "get_tool_schema", "decorator", "decorator_args", "class"])
def test_every_kind_of_tool_describes_its_parameters(definition):
    properties = definition()["function"]["parameters"]["properties"]

    assert {name: prop.get("description") for name, prop in properties.items()} == {
        "query": "What to search.",
        "limit": "How many results: at most 50.",
        "weights": "Boost per field.",
    }


def test_a_tool_without_a_docstring_gets_no_descriptions():
    class Bare(BaseTool):
        name = "bare"
        description = "Bare."

        def run(self, query: str) -> str:  # BaseTool.run's docstring is not about this one
            return query

    def bare(query: str) -> str:
        return query

    for definition in (Bare().get_schema(), tool(description="Bare.")(bare).get_schema()):
        assert definition["function"]["parameters"]["properties"] == {"query": {"type": "string"}}
