"""Regression tests for ENG-22: LLM tool formatting must not bypass _refused_by_openai."""

import logging

import pytest

from praisonaiagents.llm.llm import LLM
from praisonaiagents.tools import BaseTool
from praisonaiagents.tools.registry import get_registry


REFUSED_CHANGES = [
    pytest.param({"name": "Web Search"}, id="space-in-name"),
    pytest.param({"name": "x" * 65}, id="name-too-long"),
    pytest.param({"parameters": {"q": {"type": "string"}}}, id="params-missing-type-object"),
]


def _make_llm() -> LLM:
    return LLM(model="openai/gpt-4o-mini", api_key="test")


def _make_base_tool(**attrs):
    return type(
        "SearchTool",
        (BaseTool,),
        {
            "name": "search",
            "description": "Search items",
            "run": lambda self, q: q,
            **attrs,
        },
    )()


def _make_preformatted(name="search", parameters=None):
    if parameters is None:
        parameters = {"type": "object", "properties": {"q": {"type": "string"}}}
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": "Search items",
            "parameters": parameters,
        },
    }


@pytest.mark.parametrize("change", REFUSED_CHANGES)
def test_callable_get_schema_refused_by_openai_is_dropped(change, caplog):
    llm = _make_llm()
    bad_tool = _make_base_tool(**change)
    good_tool = _make_base_tool()

    assert llm._generate_tool_definition(good_tool)["function"]["name"] == "search"

    with caplog.at_level(logging.WARNING):
        assert llm._generate_tool_definition(bad_tool) is None
        assert llm._format_tools_for_litellm([bad_tool]) is None

    assert "is not offered to the model" in caplog.text


@pytest.mark.parametrize("change", REFUSED_CHANGES)
def test_registry_tool_get_schema_refused_by_openai_is_dropped(change, caplog):
    llm = _make_llm()
    registry = get_registry()
    reg_name = "eng22_registry_probe_tool"
    bad_tool = _make_base_tool(**change)

    registry.register(bad_tool, name=reg_name, overwrite=True)
    try:
        with caplog.at_level(logging.WARNING):
            assert llm._generate_tool_definition(reg_name) is None
            assert llm._format_tools_for_litellm([reg_name]) is None
    finally:
        registry.unregister(reg_name)

    assert "is not offered to the model" in caplog.text


@pytest.mark.parametrize("change", REFUSED_CHANGES)
def test_preformatted_dict_tool_refused_by_openai_is_dropped(change, caplog):
    llm = _make_llm()
    bad_spec = _make_preformatted(**change)
    good_spec = _make_preformatted(
        name="valid_search",
        parameters={"type": "object", "properties": {"tags": {"type": "array"}}},
    )

    with caplog.at_level(logging.WARNING):
        assert llm._format_tools_for_litellm([bad_spec]) is None
        formatted = llm._format_tools_for_litellm([bad_spec, good_spec])

    assert formatted is not None
    assert [t["function"]["name"] for t in formatted] == ["valid_search"]
    assert formatted[0]["function"]["parameters"]["properties"]["tags"]["items"] == {"type": "string"}
    # Caller's preformatted dict must not be mutated in place
    assert "items" not in good_spec["function"]["parameters"]["properties"]["tags"]
    assert "is not offered to the model" in caplog.text


@pytest.mark.parametrize("change", REFUSED_CHANGES)
def test_preformatted_list_subtool_refused_by_openai_is_dropped(change, caplog):
    llm = _make_llm()
    bad_spec = _make_preformatted(**change)
    good_spec = _make_preformatted(name="valid_from_list")

    with caplog.at_level(logging.WARNING):
        assert llm._format_tools_for_litellm([[bad_spec]]) is None
        formatted = llm._format_tools_for_litellm([[bad_spec, good_spec]])

    assert formatted is not None
    assert [t["function"]["name"] for t in formatted] == ["valid_from_list"]
    assert "is not offered to the model" in caplog.text


def test_plain_callable_with_overlong_name_refused_by_openai_is_dropped(caplog):
    llm = _make_llm()

    def overlong(q: str) -> str:
        """Overlong tool."""
        return q

    overlong.__name__ = overlong.__qualname__ = "a" * 65

    with caplog.at_level(logging.WARNING):
        assert llm._generate_tool_definition(overlong) is None
        assert llm._format_tools_for_litellm([overlong]) is None

    assert "is not offered to the model" in caplog.text
