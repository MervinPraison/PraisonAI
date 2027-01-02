"""A native stream stopped or broken after one piece of text, in the first request and after a tool."""
import types

import pytest

from praisonaiagents import main
from praisonaiagents.trace.context_events import (
    ContextListSink,
    ContextTraceEmitter,
    trace_context,
)
from tests.unit.agent.test_stream_llm_hooks import _agent, _Chunk, _ToolChunk


def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


class _Provider:
    """One streamed reply that notes its close and, when asked, breaks after its chunks."""

    def __init__(self, chunks, error=None):
        self.chunks, self.error, self.closed = chunks, error, False

    def __iter__(self):
        yield from self.chunks
        if self.error:
            raise self.error

    def close(self):
        self.closed = True


def _run(tmp_path, monkeypatch, after_tool, error=None):
    agent, client = _agent(tmp_path, monkeypatch, [], tools=[add])
    replies = [_Provider([_Chunk("first"), _Chunk("second")] if error is None else [_Chunk("first")], error)]
    if after_tool:
        replies.insert(0, _Provider([_ToolChunk("call_1", "add", '{"a": 2, "b": 3}')]))
    requests = []

    def create(**params):
        requests.append(params)
        return replies[len(requests) - 1]

    monkeypatch.setattr(client.completions, "create", create)
    saved = []  # (text, forced): what a resumed session would find
    monkeypatch.setattr(agent, "_persist_assistant_delta",
                        lambda text, force=False: saved.append((text, force)))
    ended = []
    monkeypatch.setitem(main.sync_display_callbacks, "llm_end", lambda **kw: ended.append(kw))
    sink = ContextListSink()
    return types.SimpleNamespace(agent=agent, requests=requests, replies=replies, saved=saved,
                                 ended=ended, sink=sink, trace=ContextTraceEmitter(sink=sink, enabled=True))


def _responses(sink):
    return [e.data for e in sink.get_events() if e.event_type.value == "llm_response"]


def _roles(agent):
    return [message["role"] for message in agent.chat_history]


@pytest.mark.parametrize("after_tool", [False, True], ids=["first", "follow_up"])
def test_closed_after_one_piece(tmp_path, monkeypatch, after_tool):
    run = _run(tmp_path, monkeypatch, after_tool)
    with trace_context(run.trace):
        stream = run.agent.iter_stream("hi")
        assert next(stream) == "first"
        stream.close()

    assert len(run.requests) == 1 + after_tool
    assert [reply.closed for reply in run.replies] == [True] * len(run.replies)
    assert [text for text, forced in run.saved if forced] == ["first"]
    assert _roles(run.agent) == (["user", "assistant", "tool"] if after_tool else ["user"])
    # The request that was stopped sends no end; the one before the tool sent its own.
    assert len(run.ended) == len(_responses(run.sink)) == int(after_tool)


@pytest.mark.parametrize("after_tool", [False, True], ids=["first", "follow_up"])
def test_broken_after_one_piece_is_not_sent_again(tmp_path, monkeypatch, after_tool):
    run = _run(tmp_path, monkeypatch, after_tool, error=RuntimeError("connection lost"))
    pieces = []
    with trace_context(run.trace), pytest.raises(Exception, match="connection lost"):
        pieces.extend(run.agent.iter_stream("hi"))

    assert pieces == ["first"]
    assert len(run.requests) == 1 + after_tool
    assert [reply.closed for reply in run.replies] == [True] * len(run.replies)
    assert _roles(run.agent) == (["user", "assistant", "tool"] if after_tool else [])
    failed = _responses(run.sink)[-1]
    assert (failed["finish_reason"], failed["response_content"]) == ("error", "connection lost")
    assert len(_responses(run.sink)) == 1 + after_tool
    assert len(run.ended) == int(after_tool)
