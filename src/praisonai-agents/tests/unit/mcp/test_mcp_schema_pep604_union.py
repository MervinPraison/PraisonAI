"""``X | None`` in a function's type hints gives the same MCP schema as ``Optional[X]``."""
import pytest

from praisonaiagents.mcp.mcp_utils import (
    function_to_mcp_schema,
    python_type_to_json_schema,
)


def test_pep604_optional_matches_typing_optional():
    assert python_type_to_json_schema(int | None) == {"type": "integer"}
    assert python_type_to_json_schema(list[str] | None) == {"type": "array", "items": {"type": "string"}}


def test_pep604_union_of_several_types():
    assert python_type_to_json_schema(int | str) == {"anyOf": [{"type": "integer"}, {"type": "string"}]}


def test_function_with_pep604_optional_params():
    def search(query: str, limit: int | None = None, cursor: str | None = None) -> str:
        """Search."""

    schema = function_to_mcp_schema(search)["inputSchema"]
    assert schema["properties"]["limit"] == {"type": "integer"}
    assert schema["properties"]["cursor"] == {"type": "string"}
    assert schema["required"] == ["query"]


def test_pep604_optional_without_default_is_not_required():
    def lookup(key: str, region: str | None) -> str:
        """Look up."""

    assert function_to_mcp_schema(lookup)["inputSchema"]["required"] == ["key"]


def test_union_accepts_a_value_that_matches_several_members():
    jsonschema = pytest.importorskip("jsonschema")

    schema = python_type_to_json_schema(dict[str, int] | dict[str, str])
    jsonschema.validate({"a": 1}, schema)
    jsonschema.validate(1, python_type_to_json_schema(int | float))
