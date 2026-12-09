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
    turns = trainer_mod.standard_turns(ROW["messages"], for_training=True)
    assert turns[1]["content"] == ""
    assert turns[1]["tool_calls"][0]["function"]["arguments"] == {"city": "Paris"}
    assert turns[2] == {"role": "tool", "content": "20C", "name": "get_weather"}


def test_plain_turns_are_unchanged():
    assert trainer_mod.standard_turns([{"role": "user", "content": "hi", "tool_calls": None},
                                       {"from": "gpt", "value": "yo"}]) == [
        {"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]


def test_formatting_renders_tools_block_call_and_response():
    out = trainer_mod.formatting_prompts_func(
        {"conversations": [ROW["messages"]], "tools": [ROW["tools"]]}, Tok(),
        template_kwargs={"tools": [{"type": "function", "function": {"name": "default_tool"}}]},
    )["text"][0]
    assert "<tools>" in out and '"name": "get_weather"' in out
    assert "default_tool" not in out
    assert '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}' in out
    assert "<tool_response>\n20C\n</tool_response>" in out
    assert out.rstrip().endswith("It is 20C.<|im_end|>")


def test_rows_without_tools_format_as_before():
    out = trainer_mod.formatting_prompts_func(
        {"conversations": [[{"role": "user", "content": "hi"},
                            {"role": "assistant", "content": "yo"}]]}, Tok())["text"][0]
    assert "<tools>" not in out and "yo<|im_end|>" in out


@pytest.mark.parametrize("role_key, content_key", [("role", "content"), ("from", "value")])
def test_process_dataset_preserves_tool_turns_past_the_first_batch(monkeypatch, role_key, content_key):
    datasets = pytest.importorskip("datasets")
    ordinary = {"messages": [{role_key: "input", content_key: "Hi"},
                             {role_key: "output", content_key: "Hello"}]}
    turn_fields = {"role": role_key, "content": content_key}
    tool_row = {"messages": [
        {turn_fields.get(key, key): value for key, value in turn.items()}
        for turn in ROW["messages"]
    ]}
    dataset = datasets.Dataset.from_list([ordinary] * 1001 + [tool_row])
    monkeypatch.setattr(trainer_mod, "load_dataset", lambda *a, **k: dataset, raising=False)

    def reject_tool_columns(_):
        pytest.fail("The text-only standardizer would discard tool metadata.")

    monkeypatch.setattr(trainer_mod, "standardize_sharegpt", reject_tool_columns, raising=False)
    model = trainer_mod.TrainModel.__new__(trainer_mod.TrainModel)
    model.config = {"method": "sft"}
    model.chat_tokenizer = Tok()
    rows = model.process_dataset({"name": "hub/chat-dataset"})
    assert len(rows) == 1002
    assert "<|im_start|>user\nHi" in rows[0]["text"]
    assert "Hello<|im_end|>" in rows[0]["text"]
    assert '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}' in rows[-1]["text"]
    assert "<tool_response>\n20C\n</tool_response>" in rows[-1]["text"]


@pytest.mark.parametrize("arguments", ["broken-json", "[]", []])
def test_invalid_tool_arguments_fail_with_a_dataset_error(arguments):
    with pytest.raises(ValueError, match="arguments must be a JSON object"):
        trainer_mod.standard_turns(
            [{"role": "assistant", "tool_calls": [{"function": {"arguments": arguments}}]}],
            for_training=True,
        )


def test_invalid_tools_column_fails_with_a_dataset_error():
    with pytest.raises(ValueError, match="tools column"):
        trainer_mod.formatting_prompts_func(
            {"conversations": [ROW["messages"]], "tools": ['{"invalid": true}']}, Tok(),
        )
