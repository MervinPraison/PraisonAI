"""A streamed refusal must stay on the assembled message.

OpenAI (and the synthetic chunk built from a non-streaming completion) puts
the explanation on ``delta.refusal`` while ``delta.content`` stays null and
``finish_reason`` is often ``stop``. ``process_stream_chunks`` kept content,
reasoning and tool calls and dropped the refusal, so the message was stored
with ``refusal`` unset. The extractor then treated the turn as a normal stop.

``chat()`` and the extractor still return an empty string for a refusal. The
turn is marked refused through ``last_stop_reason``.
"""

import asyncio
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


def _refusal_chunks():
    return [
        _chunk(refusal="I can't "),
        _chunk(refusal="help with that."),
        _chunk(finish="stop"),
    ]


def test_refusal_deltas_are_assembled_onto_the_message():
    resp = process_stream_chunks(_refusal_chunks())
    message = resp.choices[0].message
    assert message.content == ""
    assert message.refusal == "I can't help with that."
    assert resp.choices[0].finish_reason == "stop"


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


def test_stream_loop_keeps_refusal_and_extractor_returns_empty():
    """process_stream_response must iterate chunks, not a prebuilt completion."""
    seen = []

    def _create(**kwargs):
        seen.append(kwargs.get("stream"))
        assert kwargs.get("stream") is True
        return iter(_refusal_chunks())

    client = OpenAIClient(api_key="sk-not-a-real-key")
    client._sync_client = types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=_create)),
        responses=None,
    )
    resp = client.process_stream_response(
        messages=[{"role": "user", "content": "q"}],
        model="gpt-4o-mini",
    )
    assert seen == [True]
    message = resp.choices[0].message
    assert message.refusal == "I can't help with that."
    assert message.content == ""
    assert resp.choices[0].finish_reason == "stop"

    agent = Agent(name="A", instructions="x", llm="gpt-4o-mini")
    out = agent._extract_llm_response_content(resp)
    assert out == ""
    assert agent._last_stop_reason == "refused"


def test_achat_streamed_stop_refusal_returns_empty_and_marks_refused():
    """achat(stream=True) must consume refusal chunks and still return ''."""
    consumed = []
    calls = []

    async def _create(**kwargs):
        calls.append(kwargs.get("stream"))
        assert kwargs.get("stream") is True, (
            "stream=True fell through to a non-streaming completion"
        )

        async def _gen():
            for ch in _refusal_chunks():
                consumed.append(ch)
                yield ch

        return _gen()

    agent = Agent(name="A", instructions="x", llm="gpt-4o-mini")
    agent.verbose = False
    client = OpenAIClient(api_key="sk-not-a-real-key")
    stub = types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=_create)),
        responses=None,
    )
    client._sync_client = stub
    client._async_client = stub
    agent._Agent__openai_client = client
    agent._unified_dispatcher = None

    result = asyncio.run(agent.achat("tell me something refused", stream=True))

    assert calls == [True]
    assert len(consumed) == 3
    assert result == ""
    assert agent._last_stop_reason == "refused"
    assistant = [m for m in agent.chat_history if m.get("role") == "assistant"]
    assert assistant, "no assistant message written to chat_history"
    assert assistant[-1].get("content") == ""
