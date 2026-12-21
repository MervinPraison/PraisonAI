"""Regression tests for issue #7570.

Three gaps in ``praisonaiagents``:

1. Tools were identified by bare ``__name__``, so same-named tools silently
   shadowed each other, lambdas were advertised under an invalid name, and
   ``functools.partial`` / callable objects were dropped with a warning.
2. Tool results were serialised by six drifted copies, so the model saw JSON,
   ``repr`` or ``{"result": "<repr>"}`` depending on the execution path.
3. Conditions and ``{{variables}}`` substituted values were re-parsed as text.

These tests pin the shared name table (``tools/base.index_tools``) and the
shared result serialiser (``tools/result_encoding.serialize_tool_result``).
"""

import datetime
import functools
from dataclasses import dataclass
from decimal import Decimal
from enum import Enum

import pytest
from pydantic import BaseModel

from praisonaiagents.tools.base import (
    ToolValidationError,
    index_tools,
    tool_name,
)
from praisonaiagents.tools.result_encoding import (
    EMPTY_TOOL_RESULT,
    serialize_tool_result,
)

# ── Section 1: the shared name table ────────────────────────────────────────

def search_crm(query: str) -> str:
    """Search the customer CRM by free-text query."""
    return "crm:" + query


def search_inventory(sku: str) -> str:
    """Search the inventory by SKU."""
    return "inventory:" + sku


class TestIndexTools:
    def test_distinct_names_build_a_table(self):
        table = index_tools([search_crm, search_inventory])
        assert table == {"search_crm": search_crm, "search_inventory": search_inventory}

    def test_duplicate_names_raise(self):
        with pytest.raises(ToolValidationError, match="Duplicate tool name 'search_crm'"):
            index_tools([search_crm, search_crm_alias])

    def test_same_object_twice_is_allowed(self):
        table = index_tools([search_crm, search_crm])
        assert table == {"search_crm": search_crm}

    def test_lambda_name_is_rejected(self):
        with pytest.raises(ToolValidationError, match="no valid name"):
            index_tools([lambda q: q])

    def test_name_with_invalid_characters_is_rejected(self):
        def bad_name():
            return 1

        bad_name.__name__ = "not a name!"
        with pytest.raises(ToolValidationError, match="no valid name"):
            index_tools([bad_name])

    def test_name_over_64_chars_is_rejected(self):
        def long_name():
            return 1

        long_name.__name__ = "x" * 65
        with pytest.raises(ToolValidationError, match="no valid name"):
            index_tools([long_name])

    def test_partial_uses_wrapped_function_name(self):
        partial = functools.partial(search_inventory, "A-1")
        table = index_tools([partial])
        assert table == {"search_inventory": partial}

    def test_explicit_name_wins_over_dunder(self):
        class Callable_:
            name = "explicit_name"

            def __call__(self, x: int) -> int:
                return x

        table = index_tools([Callable_()])
        assert list(table) == ["explicit_name"]

    def test_tool_name_reads_openai_dict(self):
        spec = {"type": "function", "function": {"name": "remote_tool"}}
        assert tool_name(spec) == "remote_tool"


def search_crm_alias(query: str) -> str:
    """Alias registered under the same name as search_crm."""
    return "crm-alias:" + query


search_crm_alias.__name__ = "search_crm"


class TestAgentConstructionValidation:
    def _agent(self, tools):
        from praisonaiagents import Agent

        return Agent(name="a", instructions="x", tools=tools, output="silent")

    def test_duplicate_tool_names_fail_at_construction(self):
        from praisonaiagents.config.agent_init import DuplicateToolNameError

        with pytest.raises((ToolValidationError, DuplicateToolNameError), match="Duplicate tool name"):
            self._agent([search_crm, search_crm_alias])

    def test_lambda_tool_fails_at_construction(self):
        with pytest.raises(ToolValidationError, match="no valid name"):
            self._agent([search_crm, lambda q: q])

    def test_distinct_tools_construct_and_index(self):
        agent = self._agent([search_crm, search_inventory])
        table = agent._tool_index()
        assert set(table) == {"search_crm", "search_inventory"}


# ── Section 2: the shared result serialiser ──────────────────────────────────

class Order(BaseModel):
    name: str
    when: datetime.date


@dataclass
class Point:
    x: int
    y: int


class Color(Enum):
    RED = "red"


class TestSerializeToolResult:
    def test_none_becomes_the_empty_sentence(self):
        assert serialize_tool_result(None) == EMPTY_TOOL_RESULT

    def test_strings_pass_through_unchanged(self):
        assert serialize_tool_result("plain") == "plain"

    def test_json_values_are_unchanged(self):
        assert serialize_tool_result({"ok": True, "items": [1, 2], "none": None}) == (
            '{"ok": true, "items": [1, 2], "none": null}'
        )

    def test_pydantic_model_dumps_as_json(self):
        assert serialize_tool_result(Order(name="a", when=datetime.date(2026, 1, 2))) == (
            '{"name": "a", "when": "2026-01-02"}'
        )

    def test_dataclass_dumps_as_json(self):
        assert serialize_tool_result(Point(1, 2)) == '{"x": 1, "y": 2}'

    def test_datetime_and_decimal_leaves(self):
        assert serialize_tool_result(
            {"at": datetime.datetime(2026, 1, 2, 3, 4), "price": Decimal("1.50")}
        ) == '{"at": "2026-01-02T03:04:00", "price": "1.50"}'

    def test_set_bytes_and_enum_leaves(self):
        assert serialize_tool_result({"tags": {"b", "a"}, "data": b"x\xff", "c": Color.RED}) == (
            '{"tags": ["a", "b"], "data": "x\ufffd", "c": "red"}'
        )

    def test_list_of_models(self):
        assert serialize_tool_result([Order(name="a", when=datetime.date(2026, 1, 2))]) == (
            '[{"name": "a", "when": "2026-01-02"}]'
        )


class TestSerialiserWiring:
    def test_durable_tool_result_content_uses_the_shared_serialiser(self):
        from praisonaiagents.agent.durable import _tool_result_content

        assert _tool_result_content(None) == EMPTY_TOOL_RESULT
        assert _tool_result_content(Order(name="a", when=datetime.date(2026, 1, 2))) == (
            '{"name": "a", "when": "2026-01-02"}'
        )

    def test_adapter_format_tool_result_message_uses_the_shared_serialiser(self):
        from praisonaiagents.llm.adapters import DefaultAdapter

        message = DefaultAdapter().format_tool_result_message(
            "get_order", Order(name="a", when=datetime.date(2026, 1, 2))
        )
        assert message["role"] == "tool"
        assert message["content"] == '{"name": "a", "when": "2026-01-02"}'

    def test_adapter_error_dict_keeps_its_prose(self):
        from praisonaiagents.llm.adapters import DefaultAdapter

        message = DefaultAdapter().format_tool_result_message("get_order", {"error": "boom"})
        assert message["content"].startswith("Error: boom")

    def test_openai_client_serialiser_delegates(self):
        from praisonaiagents.llm.openai_client import _serialize_tool_result

        assert _serialize_tool_result(None) == EMPTY_TOOL_RESULT
        assert _serialize_tool_result(Point(1, 2)) == '{"x": 1, "y": 2}'
