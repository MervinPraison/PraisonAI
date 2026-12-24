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

import dataclasses
import datetime
import functools
import json
from dataclasses import dataclass
from decimal import Decimal
from enum import Enum
from typing import ClassVar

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

    def test_hosted_provider_descriptors_are_skipped(self):
        from praisonaiagents.tools.hosted import FileSearchTool, WebSearchTool

        table = index_tools([search_crm, WebSearchTool(), FileSearchTool(vector_store_ids=["vs_1"])])
        assert table == {"search_crm": search_crm}

    def test_nested_tool_lists_are_flattened(self):
        # A nested list is a documented "list of pre-formatted tools" group:
        # its entries are validated as tools instead of the list object.
        table = index_tools([search_crm, [search_inventory]])
        assert table == {"search_crm": search_crm, "search_inventory": search_inventory}

        with pytest.raises(ToolValidationError, match="no valid name"):
            index_tools([[lambda q: q]])

    def test_duck_typed_mcp_container_is_skipped(self):
        # Objects that expose to_openai_tool() without a local name (tests,
        # wrappers) are forwarded by the formatter, not dispatched by name.
        class MockMCPTool:
            def to_openai_tool(self):
                return {"type": "function", "function": {"name": "mcp_search"}}

        table = index_tools([search_crm, MockMCPTool()])
        assert table == {"search_crm": search_crm}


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

    def test_lambda_tool_is_rejected_when_advertised(self):
        # Construction tolerates unnamed helpers (external-agent test doubles
        # pass a bare lambda), and advertising raises instead of sending
        # ``<lambda>`` to a real provider (Issue #7570 review).
        agent = self._agent([search_crm, lambda q: q])
        with pytest.raises(ToolValidationError, match="no valid name"):
            agent._format_tools_for_completion()

    def test_distinct_tools_construct_and_index(self):
        agent = self._agent([search_crm, search_inventory])
        table = agent._tool_index()
        assert set(table) == {"search_crm", "search_inventory"}

    def test_functiontool_array_schema_is_normalized(self):
        # A BaseTool/FunctionTool owns its schema, but a bare ``list`` parameter
        # must still get ``items`` for strict providers (review).
        from praisonaiagents.tools.decorator import tool

        @tool
        def collect(items: list) -> str:
            """Collect items."""
            return str(items)

        agent = self._agent([collect])
        schema = agent._generate_tool_definition("collect")
        items_prop = schema["function"]["parameters"]["properties"]["items"]
        assert items_prop["type"] == "array"
        assert "items" in items_prop

    def test_basetool_schema_is_preserved(self):
        from praisonaiagents.tools.base import BaseTool

        class ReceiptTool(BaseTool):
            name: ClassVar[str] = "get_receipt"
            description: ClassVar[str] = "Fetch the receipt"
            parameters: ClassVar[dict] = {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}

            def run(self, id: str) -> str:
                return f"receipt {id}"

        agent = self._agent([ReceiptTool()])
        schema = agent._generate_tool_definition("get_receipt")
        assert schema["function"]["name"] == "get_receipt"
        assert schema["function"]["parameters"]["required"] == ["id"]


class TestDispatchScopePrecedence:
    """A turn-supplied callable shadows the agent tool of the same name."""

    def _agent(self, tools):
        from praisonaiagents import Agent

        return Agent(name="a", instructions="x", tools=tools, output="silent")

    def test_turn_tool_shadows_agent_tool(self):
        agent = self._agent([search_crm])
        turn_search = search_crm_alias
        table = agent._dispatch_tool_index()
        # No turn scope active: the agent tool wins.
        assert table["search_crm"] is search_crm

        agent._turn_scope_tools = lambda: (turn_search,)
        table = agent._dispatch_tool_index()
        assert table["search_crm"] is turn_search

    def test_override_list_replaces_scope(self):
        agent = self._agent([search_crm])
        table = agent._dispatch_tool_index(tools_override=[search_inventory])
        assert table == {"search_inventory": search_inventory}

    def test_turn_gate_sees_agent_level_partial(self):
        # A partial on the agent's tools resolves by its wrapped function's
        # name at dispatch; the turn gate's active-tool inventory must see
        # the same name or an excluded partial would slip through a
        # restricted turn (Issue #7570 review).
        agent = self._agent([functools.partial(search_inventory, "A-1")])
        assert agent._get_tool_display_name(agent.tools[0]) == "search_inventory"
        token = agent._enter_turn_tool_scope([search_crm])
        try:
            denial = agent._turn_tool_denial("search_inventory")
            assert denial is not None and denial["permission_denied"] is True
        finally:
            agent._exit_turn_tool_scope(token)

    def test_partial_metadata_resolves_through_find_declared_tool(self):
        # Guardrail and restart_safe metadata lookups use the same tool
        # identity as dispatch, so a partial's declarations are not skipped.
        part = functools.partial(search_inventory, "A-1")
        agent = self._agent([part])
        assert agent._find_declared_tool("search_inventory") is part

    def test_nested_group_tool_metadata_and_turn_restriction(self):
        # A tool inside a nested list group is dispatched (index_tools
        # flattens), so its guardrail metadata and turn restriction must
        # resolve through the same flattened view (review).
        agent = self._agent([[search_inventory]])
        assert agent._find_declared_tool("search_inventory") is search_inventory
        token = agent._enter_turn_tool_scope([])
        try:
            denial = agent._turn_tool_denial("search_inventory")
            assert denial is not None and denial["permission_denied"] is True
        finally:
            agent._exit_turn_tool_scope(token)

    def test_advertised_name_beats_an_earlier_name_alias(self):
        # Greptile: a ``@tool(name="find_customer")`` on ``def lookup`` used to
        # be canonicalized to itself because its ``__name__`` matched before the
        # later tool advertised as ``lookup``. Advertised names win.
        from praisonaiagents.tools.decorator import tool
        from praisonaiagents import Agent

        @tool(name="find_customer")
        def lookup(query: str) -> str:
            """First function, advertised as find_customer."""
            return "first:" + query

        @tool(name="lookup")
        def find_customer(query: str) -> str:
            """Second function, advertised as lookup."""
            return "second:" + query

        agent = Agent(name="a", instructions="x", tools=[lookup, find_customer], output="silent")
        assert agent.execute_tool("lookup", {"query": "a"}) == "second:a"
        assert agent.execute_tool("find_customer", {"query": "b"}) == "first:b"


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

    def test_strings_are_json_encoded(self):
        # The native loop contract (test_native_falsey_tool_results) pins
        # string results as JSON, so the shared serialiser keeps it.
        assert serialize_tool_result("plain") == '"plain"'
        assert serialize_tool_result("") == '""'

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
        # bytes keep their lossless repr (``b'x\\xff'``) instead of a lossy
        # decode, so distinct binary receipts stay distinguishable (review).
        expected = json.dumps({"tags": ["a", "b"], "data": str(b"x\xff"), "c": "red"})
        assert serialize_tool_result({"tags": {"b", "a"}, "data": b"x\xff", "c": Color.RED}) == expected

    def test_non_ascii_keeps_prior_json_escaping(self):
        # The pre-change json.dumps default escaped non-ASCII; a serialisable
        # result must keep the same JSON bytes (review).
        assert serialize_tool_result({"word": "\u00e9"}) == '{"word": "\\u00e9"}'

    def test_strict_mode_reraises_encoding_errors(self):
        # Callers that must distinguish a JSON receipt from a text fallback
        # (native OpenAI media handoff) use strict=True.
        with pytest.raises(TypeError):
            serialize_tool_result({("k", 1): "v"}, strict=True)

    def test_nested_dataclass_omits_unset_fields(self):
        @dataclass
        class Partial:
            count: int
            later: str = dataclasses.field(init=False, repr=False)

        @dataclass
        class Outer:
            name: str
            inner: "Point"

        assert serialize_tool_result({"receipt": Partial(0)}) == '{"receipt": {"count": 0}}'
        assert serialize_tool_result(Outer("a", Point(1, 2))) == '{"name": "a", "inner": {"x": 1, "y": 2}}'

    def test_unencodable_value_falls_back_to_text(self):
        # A dict with tuple keys cannot be JSON-encoded; the text fallback
        # keeps the completed tool's result deliverable (Issue #7570 review).
        assert serialize_tool_result({("k", 1): "v"}) == str({("k", 1): "v"})

    def test_recursive_dataclass_falls_back_to_text(self):
        # A self-referential dataclass would recurse forever; the shared
        # serialiser falls back to text instead of turning the review's
        # returned value into a RecursionError.
        @dataclass
        class Node:
            child: object = None

        node = Node()
        node.child = node
        assert serialize_tool_result(node) == str(node)

    def test_assigned_init_false_dataclass_field_is_kept(self):
        # init=False fields assigned by __post_init__ or carrying a default
        # hold real values and must not be dropped.
        @dataclass
        class Total:
            base: int
            total: int = dataclasses.field(init=False, default=7)

        @dataclass
        class Computed:
            base: int
            total: int = dataclasses.field(init=False)

            def __post_init__(self):
                self.total = self.base * 2

        assert serialize_tool_result(Total(1)) == '{"base": 1, "total": 7}'
        assert serialize_tool_result(Computed(3)) == '{"base": 3, "total": 6}'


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


class TestPreformattedDictDispatch:
    """A preformatted OpenAI function dict is a spec, not a local impl."""

    def test_registered_tool_runs_when_local_entry_is_preformatted_dict(self):
        # Greptile: index_tools includes a preformatted dict by its function
        # name, so dispatch saw a non-None func and skipped the global registry
        # despite ToolConfig(allow_global_tools=True).
        from praisonaiagents import Agent, BaseTool, register_tool, get_registry
        from praisonaiagents.config.feature_configs import ToolConfig

        get_registry().clear()

        class RegistryTool(BaseTool):
            name = "registry_lookup"
            description = "Look up from the registry"

            def run(self, key: str) -> str:
                return "registry:" + key

        register_tool(RegistryTool())
        try:
            preformatted = {
                "type": "function",
                "function": {
                    "name": "registry_lookup",
                    "description": "Registry tool",
                    "parameters": {"type": "object", "properties": {"key": {"type": "string"}},
                                    "required": ["key"]},
                },
            }
            agent = Agent(
                name="t", instructions="x", output="silent",
                tools=[preformatted], tool_config=ToolConfig(allow_global_tools=True),
            )
            assert agent.execute_tool("registry_lookup", {"key": "a"}) == "registry:a"
        finally:
            get_registry().clear()
