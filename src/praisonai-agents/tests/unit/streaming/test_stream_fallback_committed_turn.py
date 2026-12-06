"""A streamed turn that already committed work must not be replayed (#7093).

Once a tool has run locally or text has been yielded to the caller, a later
failure (a 5xx on the post-tool follow-up, a stream dying mid-answer) used to
roll history back and re-issue the whole turn through ``chat()``: tools ran
twice and the caller received duplicated text. These tests drive the real
``start(stream=True)`` path with a scripted transport.
"""

import types

import pytest

from praisonaiagents import Agent
from praisonaiagents.llm.openai_client import OpenAIClient


def _chunk(content=None, tool_calls=None):
    delta = types.SimpleNamespace(content=content, tool_calls=tool_calls)
    return types.SimpleNamespace(
        choices=[types.SimpleNamespace(delta=delta, finish_reason=None, index=0)]
    )


def _tool_call_delta(call_id, name, arguments):
    return types.SimpleNamespace(
        index=0, id=call_id, type="function",
        function=types.SimpleNamespace(name=name, arguments=arguments),
    )


def _dies_after(chunks, error):
    yield from chunks
    raise error


class _Transport:
    def __init__(self, streams):
        self.streams = list(streams)
        self.requests = 0

    def create(self, **kwargs):
        self.requests += 1
        stream = self.streams.pop(0)
        if isinstance(stream, Exception):
            raise stream
        return stream


def _agent(monkeypatch, streams, tools=None):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    agent = Agent(name="A", instructions="x", llm="gpt-4o-mini", tools=tools or [])
    transport = _Transport(streams)
    client = OpenAIClient(api_key="sk-not-a-real-key")
    client._sync_client = types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=transport),
        beta=types.SimpleNamespace(chat=types.SimpleNamespace(completions=transport)),
        responses=None,
    )
    agent._Agent__openai_client = client
    agent._unified_dispatcher = None
    fallback_calls = []

    def recording_chat(prompt, **kwargs):
        fallback_calls.append(prompt)
        return "replayed answer"

    agent.chat = recording_chat
    return agent, transport, fallback_calls


def test_followup_failure_after_tool_does_not_rerun_tool(monkeypatch):
    orders = []

    def record_order(item: str, qty: int) -> str:
        """Record an order."""
        orders.append((item, qty))
        return "ok"

    streams = [
        iter([_chunk(tool_calls=[_tool_call_delta(
            "call_1", "record_order", '{"item": "widget", "qty": 5}')])]),
        RuntimeError("upstream 500"),
    ]
    agent, transport, fallback_calls = _agent(monkeypatch, streams, tools=[record_order])

    with pytest.raises(RuntimeError, match="upstream 500"):
        list(agent.start("order 5 widgets", stream=True))

    assert orders == [("widget", 5)], "the tool must run exactly once"
    assert fallback_calls == [], "a committed turn must not be replayed via chat()"
    assert transport.requests == 2
    # The tool turn that really ran stays in history.
    roles = [m.get("role") for m in agent.chat_history]
    assert roles == ["user", "assistant", "tool"]


def test_stream_dying_mid_answer_does_not_duplicate_text(monkeypatch):
    streams = [_dies_after([_chunk(content="The c"), _chunk(content="apital")],
                           RuntimeError("stream interrupted"))]
    agent, _, fallback_calls = _agent(monkeypatch, streams)

    chunks = []
    with pytest.raises(RuntimeError, match="stream interrupted"):
        for chunk in agent.start("capital of France?", stream=True):
            chunks.append(chunk)

    assert chunks == ["The c", "apital"]
    assert fallback_calls == []


def test_failure_before_any_commit_still_falls_back(monkeypatch):
    agent, _, fallback_calls = _agent(monkeypatch, [RuntimeError("context too long")])

    text = "".join(agent.start("hi", stream=True))

    assert fallback_calls == ["hi"]
    assert text.strip() == "replayed answer"
