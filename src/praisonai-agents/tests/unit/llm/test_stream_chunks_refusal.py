"""A streamed refusal must not come back as an empty assistant reply.

OpenAI (and the synthetic chunk built from a non-streaming completion) puts
the explanation on ``delta.refusal`` while ``delta.content`` stays null.
``process_stream_chunks`` kept content, reasoning and tool calls and dropped
the refusal, so ``Agent.chat()`` stored and returned an empty string.
"""

import types

from praisonaiagents import Agent
from praisonaiagents.llm.openai_client import (
    OpenAIClient,
    _completion_to_stream_chunk,
    process_stream_chunks,
)


def _chunk(content=None, refusal=None, finish=None):
    delta = types.SimpleNamespace(
        content=content,
        refusal=refusal,
        reasoning_content=None,
        tool_calls=None,
    )
    choice = types.SimpleNamespace(delta=delta, finish_reason=finish, index=0)
    return types.SimpleNamespace(
        id="c",
        created=0,
        model="m",
        system_fingerprint=None,
        choices=[choice],
        usage=None,
    )


def test_refusal_deltas_are_assembled_onto_the_message():
    resp = process_stream_chunks(
        [
            _chunk(refusal="I can't "),
            _chunk(refusal="help with that."),
            _chunk(finish="stop"),
        ]
    )
    message = resp.choices[0].message
    assert message.content == ""
    assert message.refusal == "I can't help with that."


def test_wrapped_completion_refusal_survives_stream_assembly():
    completion = types.SimpleNamespace(
        id="c",
        created=0,
        model="m",
        system_fingerprint=None,
        usage=None,
        choices=[
            types.SimpleNamespace(
                index=0,
                finish_reason="stop",
                message=types.SimpleNamespace(
                    content=None,
                    refusal="I can't help with that.",
                    reasoning_content=None,
                    tool_calls=None,
                ),
            )
        ],
    )
    assembled = process_stream_chunks([_completion_to_stream_chunk(completion)])
    message = assembled.choices[0].message
    assert message.refusal == "I can't help with that."
    assert not (message.content or "").strip()


def test_chat_returns_and_stores_streamed_refusal():
    """Chunks that only carry delta.refusal must be what chat() returns and stores."""
    completion = process_stream_chunks(
        [
            _chunk(refusal="I can't "),
            _chunk(refusal="help with that."),
            _chunk(finish="stop"),
        ]
    )

    async def _create(**kwargs):
        return completion

    agent = Agent(name="A", instructions="x", llm="gpt-4o-mini")
    agent.verbose = False
    client = OpenAIClient(api_key="sk-not-a-real-key")
    client._sync_client = types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=_create)),
        beta=types.SimpleNamespace(
            chat=types.SimpleNamespace(completions=types.SimpleNamespace(parse=_create))
        ),
        responses=None,
    )
    client._async_client = client._sync_client
    agent._Agent__openai_client = client
    agent._unified_dispatcher = None

    result = agent.chat("tell me something refused", stream=True)
    assert result == "I can't help with that."
    assert agent._last_stop_reason == "refused"
    assistant = [m for m in agent.chat_history if m.get("role") == "assistant"]
    assert assistant, "no assistant message written to chat_history"
    assert assistant[-1].get("content") == "I can't help with that."
