"""Definitions decide which extra arguments an Ollama tool call keeps."""

import pytest

from praisonaiagents.llm import LLM


@pytest.mark.parametrize("extras, kept", [
    ({}, False), ({"additionalProperties": False}, False), ({"additionalProperties": True}, True),
    ({"additionalProperties": {}}, True), ({"additionalProperties": {"type": "string"}}, True),
])
def test_extra_arguments_are_kept_where_the_definition_allows_them(extras, kept):
    definition = {"type": "function", "function": {
        "name": "find", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}, **extras}}}
    given = {"q": "a", "other": "b"}
    result = LLM(model="ollama/qwen")._validate_and_filter_ollama_arguments("find", given, [definition])
    assert result == (given if kept else {"q": "a"})
