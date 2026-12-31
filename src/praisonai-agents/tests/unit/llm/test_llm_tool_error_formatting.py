"""Raised KeyError tool exceptions retain their class name across all LLM tool loops."""

import asyncio
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from praisonaiagents.llm.llm import LLM


def _tool_def():
    def lookup(key: str) -> str:
        """Look up a key."""
        return key
    return lookup


def _chat_tool_call_resp():
    return {
        "choices": [{
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": '{"key": "missing"}'},
                }],
            },
        }],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


def _chat_final_resp():
    return {
        "choices": [{
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": "done"},
        }],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


def _responses_tool_call_resp():
    return SimpleNamespace(
        id="resp_1",
        output=[SimpleNamespace(
            type="function_call",
            call_id="call_1",
            name="lookup",
            arguments='{"key": "missing"}',
        )],
        output_text="",
        status="completed",
        usage=None,
    )


def _responses_final_resp():
    return SimpleNamespace(
        id="resp_2",
        output=[SimpleNamespace(
            type="message",
            content=[SimpleNamespace(type="output_text", text="done")],
        )],
        output_text="done",
        status="completed",
        usage=None,
    )


@pytest.mark.parametrize("parallel", [False, True])
def test_sync_chat_tool_keyerror_includes_class_name(parallel):
    llm = LLM(model="groq/llama-3.1-8b-instant")
    seen = []
    responses = [_chat_tool_call_resp(), _chat_final_resp()]

    def fake(**params):
        from litellm import ModelResponse
        seen.append(list(params["messages"]))
        return ModelResponse(**responses.pop(0))

    def boom(name, args, **kw):
        raise KeyError("foo")

    with patch.object(type(llm), "_supports_responses_api", return_value=False), \
            patch.object(llm, "_completion_with_retry", side_effect=fake):
        out = llm.get_response(
            "go", stream=False, verbose=False,
            tools=[_tool_def()], execute_tool_fn=boom, parallel_tool_calls=parallel,
        )
    assert out == "done"
    tool_msg = [m["content"] for m in seen[1] if m["role"] == "tool"][0]
    assert "KeyError: 'foo'" in tool_msg


def test_sync_responses_tool_keyerror_includes_class_name():
    llm = LLM(model="openai/gpt-4o-mini")
    seen = []
    responses = [_responses_tool_call_resp(), _responses_final_resp()]

    def fake(**params):
        seen.append(list(params.get("input", [])))
        return responses.pop(0)

    def boom(*args, **kw):
        raise KeyError("foo")

    with patch.object(type(llm), "_should_use_responses_api", return_value=True), \
            patch.object(llm, "_call_responses_api", side_effect=fake):
        out = llm.get_response(
            "go", stream=False, verbose=False,
            tools=[_tool_def()], execute_tool_fn=boom,
        )
    assert out == "done"
    outputs = [item["output"] for item in seen[1] if isinstance(item, dict) and item.get("type") == "function_call_output"]
    assert outputs and "KeyError: 'foo'" in outputs[0]


def test_stream_fallback_tool_keyerror_includes_class_name():
    llm = LLM(model="groq/llama-3.1-8b-instant")
    seen = []
    responses = [_chat_tool_call_resp(), _chat_final_resp()]

    def fake(**params):
        from litellm import ModelResponse
        seen.append(list(params["messages"]))
        return ModelResponse(**responses.pop(0))

    def boom(*args, **kw):
        raise KeyError("foo")

    with patch.object(type(llm), "_supports_responses_api", return_value=False), \
            patch.object(type(llm), "_supports_streaming_tools", return_value=False), \
            patch.object(llm, "_completion_with_retry", side_effect=fake):
        out = "".join(llm.get_response_stream("go", tools=[_tool_def()], execute_tool_fn=boom))
    assert out == "done"
    tool_msg = [m["content"] for m in seen[1] if m["role"] == "tool"][0]
    assert "KeyError: 'foo'" in tool_msg


def test_format_tool_error_preserves_other_exceptions():
    from praisonaiagents.llm.llm import _format_tool_error

    assert _format_tool_error(KeyError("foo")) == "KeyError: 'foo'"
    assert _format_tool_error(KeyError()) == "KeyError"
    assert _format_tool_error(ValueError("boom")) == "boom"
    assert _format_tool_error(RuntimeError()) == "RuntimeError"
    assert _format_tool_error(RuntimeError("   ")) == "RuntimeError"


def test_async_tool_keyerror_includes_class_name():
    llm = LLM(model="groq/llama-3.1-8b-instant")
    seen = []
    responses = [_chat_tool_call_resp(), _chat_final_resp()]

    async def fake(**params):
        from litellm import ModelResponse
        seen.append(list(params["messages"]))
        return ModelResponse(**responses.pop(0))

    async def boom(name, args, **kw):
        raise KeyError("foo")

    with patch.object(type(llm), "_supports_responses_api", return_value=False), \
            patch.object(llm, "_acompletion_with_retry", side_effect=fake):
        out = asyncio.run(llm.get_response_async(
            "go", stream=False, verbose=False,
            tools=[_tool_def()], execute_tool_fn=boom,
        ))
    assert out == "done"
    tool_msg = [m["content"] for m in seen[1] if m["role"] == "tool"][0]
    assert "KeyError: 'foo'" in tool_msg
