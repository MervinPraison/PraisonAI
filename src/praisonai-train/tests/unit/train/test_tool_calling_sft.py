"""Tool-calling SFT rows keep `tools`, assistant `tool_calls` and tool turns.

Rendered with the real Qwen3 chat template (fixtures/qwen3_chat_template.jinja, the
tokenizer_config chat_template of Qwen/Qwen3-0.6B) through jinja2, the way
transformers renders it.
"""

import json
import pathlib

import jinja2
import pytest
from jinja2.sandbox import ImmutableSandboxedEnvironment

from praisonai_train.train.llm import trainer as trainer_mod

TEMPLATE = (pathlib.Path(__file__).parent / "fixtures" / "qwen3_chat_template.jinja").read_text()
TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "Weather",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]
ROW = {
    "tools": json.dumps(TOOLS),
    "messages": [
        {"role": "user", "content": "weather in Paris?"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"type": "function", "function": {"name": "get_weather",
                                              "arguments": '{"city": "Paris"}'}}]},
        {"role": "tool", "name": "get_weather", "content": "20C"},
        {"role": "assistant", "content": "It is 20C."},
    ],
}


class Tok:
    """apply_chat_template as transformers does it: real template, jinja sandbox."""

    def __init__(self):
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        env.filters["tojson"] = lambda x, **k: json.dumps(x, ensure_ascii=False)
        self.tpl = env.from_string(TEMPLATE)

    def apply_chat_template(self, messages, tools=None, tokenize=False,
                            add_generation_prompt=False, **kw):
        def fail(msg):
            raise jinja2.TemplateError(msg)
        return self.tpl.render(messages=messages, tools=tools, raise_exception=fail,
                               add_generation_prompt=add_generation_prompt, **kw)


def test_standard_turns_keeps_tool_fields_and_parses_string_arguments():
    turns = trainer_mod.standard_turns(ROW["messages"])
    assert turns[1]["content"] == ""
    assert turns[1]["tool_calls"][0]["function"]["arguments"] == {"city": "Paris"}
    assert turns[2] == {"role": "tool", "content": "20C", "name": "get_weather"}


def test_plain_turns_are_unchanged():
    assert trainer_mod.standard_turns([{"role": "user", "content": "hi", "tool_calls": None},
                                       {"from": "gpt", "value": "yo"}]) == [
        {"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]


def test_formatting_renders_tools_block_call_and_response():
    convo = trainer_mod.standard_turns(ROW["messages"])
    out = trainer_mod.formatting_prompts_func(
        {"conversations": [convo], "tools": [ROW["tools"]]}, Tok())["text"][0]
    assert "<tools>" in out and '"name": "get_weather"' in out
    assert '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}' in out
    assert "<tool_response>\n20C\n</tool_response>" in out
    assert out.rstrip().endswith("It is 20C.<|im_end|>")


def test_rows_without_tools_format_as_before():
    out = trainer_mod.formatting_prompts_func(
        {"conversations": [[{"role": "user", "content": "hi"},
                            {"role": "assistant", "content": "yo"}]]}, Tok())["text"][0]
    assert "<tools>" not in out and "yo<|im_end|>" in out


def test_is_tool_data_detects_a_tools_column_or_tool_turns():
    assert trainer_mod.is_tool_data(["tools", "messages"], None)
    assert trainer_mod.is_tool_data(["messages"], [ROW["messages"]])
    assert not trainer_mod.is_tool_data(["messages"], [[{"role": "user", "content": "x"}]])
