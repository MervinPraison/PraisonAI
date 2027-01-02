"""A tool keeps its parameters when one of its type hints cannot be resolved.

With postponed annotations, ``get_type_hints()`` raises for the whole function
when a single name is unknown at schema time (a class local to a factory, or
a name imported only under ``TYPE_CHECKING``). The ``@tool`` and ``BaseTool``
schemas then dropped every parameter, so the model could not pass ``query``.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Annotated, Optional

import pytest

from praisonaiagents.agent.tool_execution import ToolExecutionMixin
from praisonaiagents.tools import Injected, tool
from praisonaiagents.tools.base import BaseTool
from praisonaiagents.tools.injected import (
    AgentState,
    get_injected_params,
    inject_into_plain_callable,
    with_injection_context,
)
from praisonaiagents.tools.schema import _named_function, build_tool_definition, resolve_type_hints

if TYPE_CHECKING:
    from decimal import Decimal

State = Injected[dict]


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


def test_resolve_type_hints_supports_include_extras():
    def annotated_fn(limit: Annotated[int, "positive"], price: Optional[Decimal] = None) -> str:
        return str(limit)

    stripped = resolve_type_hints(annotated_fn)
    assert stripped["limit"] is int
    assert "price" not in stripped

    with_extras = resolve_type_hints(annotated_fn, include_extras=True)
    assert with_extras["limit"] == Annotated[int, "positive"]
    assert "price" not in with_extras


def test_postponed_injected_alias_hidden_in_schema_and_injected_at_runtime():
    def search_with_state(
        query: str,
        limit: int,
        state: State,
        price: Optional[Decimal] = None,
    ) -> dict:
        return {"query": query, "limit": limit, "session_id": state["session_id"]}

    decorated = tool(search_with_state)
    _check(decorated.get_schema()["function"]["parameters"])
    _check(build_tool_definition(search_with_state)["function"]["parameters"])

    injected = get_injected_params(search_with_state)
    assert injected == {"state": Injected[dict]}

    agent_state = AgentState(agent_id="a1", run_id="r1", session_id="s-42")
    plain_kwargs = inject_into_plain_callable(
        search_with_state,
        {"query": "books", "limit": 5},
        state=agent_state,
    )
    assert plain_kwargs["state"]["session_id"] == "s-42"

    with with_injection_context(agent_state):
        result = decorated(query="books", limit=5)
    assert result == {"query": "books", "limit": 5, "session_id": "s-42"}


def test_named_function_partial_and_callable_instance_keep_valid_types():
    def search_with_tag(
        query: str,
        limit: int,
        tag: Optional[str] = None,
        price: Optional[Decimal] = None,
    ) -> str:
        return query

    bound = functools.partial(search_with_tag, query="fixed")
    named_partial = _named_function(bound)
    partial_params = build_tool_definition(named_partial)["function"]["parameters"]
    assert list(partial_params["properties"]) == ["limit", "tag", "price"]
    assert partial_params["properties"]["limit"]["type"] == "integer"
    assert partial_params["properties"]["tag"] == {"anyOf": [{"type": "string"}, {"type": "null"}]}
    assert partial_params["required"] == ["limit"]

    class Searcher:
        def __call__(self, query: str, limit: int, price: Optional[Decimal] = None) -> str:
            return query

    named_callable = _named_function(Searcher())
    _check(build_tool_definition(named_callable)["function"]["parameters"])
    _check(tool(Searcher()).get_schema()["function"]["parameters"])


def test_runtime_argument_coercion_with_unresolved_sibling_hint():
    executor = ToolExecutionMixin()

    plain_cast = executor._cast_arguments(search, {"query": "books", "limit": "10"})
    assert plain_cast == {"query": "books", "limit": 10}
    assert type(plain_cast["limit"]) is int

    decorated_cast = executor._cast_arguments(tool(search).run, {"query": "books", "limit": "10"})
    assert decorated_cast == {"query": "books", "limit": 10}
    assert type(decorated_cast["limit"]) is int


def test_resolve_type_hints_without_globals_does_not_leak_schema_module_globals():
    class NoGlobalsCallable:
        __module__ = None

        def __call__(self, count, leaked, missing):
            return count

    obj = NoGlobalsCallable()
    obj.__annotations__ = {
        "count": "int",
        "leaked": "Callable",
        "helper": "fix_array_schemas",
        "missing": "NoSuchType",
    }

    hints = resolve_type_hints(obj)
    assert hints == {"count": int}
