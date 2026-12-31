"""After a tool call, an answer of only spaces is empty, and one with words stays, in the async path."""

from unittest.mock import AsyncMock

import pytest

from praisonaiagents.llm.llm import LLM

ModelResponse = pytest.importorskip("litellm").ModelResponse

TOOL_CALL = {"role": "assistant", "content": "", "tool_calls": [{
    "index": 0, "id": "call-1", "type": "function", "function": {"name": "lookup", "arguments": "{}"},
}]}


@pytest.mark.asyncio
@pytest.mark.parametrize("answer, expected", [("  \n ", ""), ("  found it\n", "  found it\n")])
async def test_the_answer_after_a_tool_call(monkeypatch, answer, expected):
    llm = LLM(model="openai/gpt-4o-mini", api_key="test-key")
    monkeypatch.setattr(llm, "_supports_responses_api", lambda: False)

    def complete(**kwargs):
        called = any(m.get("role") in ("tool", "function") or m.get("tool_calls") for m in kwargs.get("messages", []))
        message = {"role": "assistant", "content": answer} if called else TOOL_CALL
        return ModelResponse(choices=[{"finish_reason": "stop" if called else "tool_calls", "message": message}])

    monkeypatch.setattr(llm, "_acompletion_with_retry", AsyncMock(side_effect=complete))
    result = await llm.get_response_async(
        prompt="Look it up.",
        tools=[{"type": "function", "function": {
            "name": "lookup", "description": "Look up.", "parameters": {"type": "object", "properties": {}},
        }}],
        execute_tool_fn=lambda name, arguments, **kwargs: "found",
        stream=False, verbose=False, self_reflect=False,
    )
    assert result == expected
