"""An Optional[T] parameter without a default must be listed as required."""
from typing import Optional

from praisonaiagents import tool
from praisonaiagents.tools.schema import build_tool_definition


def lookup(city: str, country: Optional[str], region: Optional[str] = None) -> str:
    """Look up a city."""
    return f"{city}/{country}/{region}"


def test_build_tool_definition_requires_optional_without_default():
    params = build_tool_definition(lookup)["function"]["parameters"]
    assert params["required"] == ["city", "country"]


def test_tool_decorator_schema_requires_optional_without_default():
    params = tool(lookup).get_schema()["function"]["parameters"]
    assert params["required"] == ["city", "country"]
