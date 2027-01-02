"""A tool keeps its parameters when one of its type hints cannot be resolved.

With postponed annotations, ``get_type_hints()`` raises for the whole function
when a single name is unknown at schema time (a class local to a factory, or
a name imported only under ``TYPE_CHECKING``). The ``@tool`` and ``BaseTool``
schemas then dropped every parameter, so the model could not pass ``query``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import pytest

from praisonaiagents.tools import tool
from praisonaiagents.tools.base import BaseTool
from praisonaiagents.tools.schema import build_tool_definition, resolve_type_hints

if TYPE_CHECKING:
    from decimal import Decimal


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


def search(query: str, limit: int, price: Optional[Decimal] = None) -> str:
    """Search the catalog.

    Args:
        query: What to look for
        limit: How many results
    """
    return query


class SearchTool(BaseTool):
    name = "catalog_search"
    description = "Search the catalog."

    def run(self, query: str, limit: int, price: Optional[Decimal] = None) -> str:
        return query


def _check(parameters):
    props = parameters["properties"]
    assert list(props) == ["query", "limit", "price"]
    assert props["query"]["type"] == "string"
    assert props["limit"]["type"] == "integer"
    assert parameters["required"] == ["query", "limit"]


def test_tool_decorator_keeps_parameters():
    _check(tool(search).get_schema()["function"]["parameters"])


def test_base_tool_keeps_parameters():
    _check(SearchTool().get_schema()["function"]["parameters"])


def test_tool_definition_keeps_the_resolvable_types():
    _check(build_tool_definition(search)["function"]["parameters"])


def test_resolve_type_hints_skips_only_the_unknown_name():
    hints = resolve_type_hints(search)
    assert hints["query"] is str and hints["limit"] is int and hints["return"] is str
    assert "price" not in hints
