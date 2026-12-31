"""Assistant text sent to the Responses API is ``output_text``, user text is ``input_text``."""
from praisonaiagents.llm.llm import LLM
from praisonaiagents.llm.openai_client import OpenAIClient

HISTORY = [
    {"role": "user", "content": [{"type": "text", "text": "Name a colour."}]},
    {"role": "assistant", "content": [{"type": "text", "text": "Blue."}]},
    {
        "role": "assistant",
        "content": [{"type": "text", "text": "Checking"}],
        "tool_calls": [{"id": "call_1", "function": {"name": "add", "arguments": "{}"}}],
    },
    {"role": "tool", "tool_call_id": "call_1", "content": "3"},
]


def _check(items):
    assert items[0]["content"] == [{"type": "input_text", "text": "Name a colour."}]
    assert items[1]["content"] == [{"type": "output_text", "text": "Blue."}]
    assert items[2] == {"role": "assistant", "content": [{"type": "output_text", "text": "Checking"}]}
    assert items[3]["type"] == "function_call"


def test_llm_responses_params_use_output_text_for_assistant():
    _check(LLM(model="gpt-4o-mini")._build_responses_params(messages=HISTORY)["input"])


def test_openai_client_responses_input_uses_output_text_for_assistant():
    client = OpenAIClient.__new__(OpenAIClient)
    _check(client._build_responses_input(HISTORY, "gpt-4o-mini")["input"])
