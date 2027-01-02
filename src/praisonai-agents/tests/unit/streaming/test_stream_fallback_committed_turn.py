"""A streamed turn that already committed work must not be replayed (#7093).

Once a tool has run locally or text has been yielded to the caller, a later
failure (a 5xx on the post-tool follow-up, a stream dying mid-answer) used to
roll history back and re-issue the whole turn through ``chat()``: tools ran
twice and the caller received duplicated text. These tests drive the real
``start(stream=True)`` path with a scripted transport.
"""

import json
import types
from unittest.mock import Mock

import pytest

from praisonaiagents import Agent
from praisonaiagents.llm.openai_client import OpenAIClient
from praisonaiagents.streaming.events import StreamEventType
from praisonaiagents.tools.injected import AgentState, Injected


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
        self.messages = []

    def create(self, **kwargs):
        self.requests += 1
        self.messages.append(list(kwargs["messages"]))
        stream = self.streams.pop(0)
        if isinstance(stream, Exception):
            raise stream
        return stream


def _agent(monkeypatch, streams, tools=None):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    agent = Agent(name="A", instructions="x", llm="gpt-4o-mini", tools=tools or [])
    transport = _Transport(streams)
    client = OpenAIClient(api_key="sk-not-a-real-key", base_url="http://stub")  # its chunks carry no end marker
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


def test_streamed_tool_sends_structured_result_as_json(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    result = {"item": "widget", "flags": [True, None]}

    def lookup_order() -> dict:
        """Return a structured order."""
        return result

    streams = [
        iter([_chunk(tool_calls=[_tool_call_delta("call_1", "lookup_order", "{}")])]),
        iter([_chunk(content="Found it.")]),
    ]
    agent, transport, _ = _agent(monkeypatch, streams, tools=[lookup_order])

    list(agent.start("Find the order", stream=True))

    tool_message = next(message for message in transport.messages[1] if message["role"] == "tool")
    assert json.loads(tool_message["content"]) == result


def test_streamed_tool_receives_turn_id_and_retry_key(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    seen = []

    def lookup(idempotency_key: str = "", state: Injected[AgentState] = None) -> str:
        """Look up a value."""
        seen.append((state.run_id, idempotency_key))
        return "42"

    def tool_stream():
        return iter([_chunk(tool_calls=[_tool_call_delta("call_1", "lookup", "{}")])])

    streams = [tool_stream(), iter([_chunk(content="Found it.")]),
               tool_stream(), iter([_chunk(content="Found it again.")])]
    agent, _, _ = _agent(monkeypatch, streams, tools=[lookup])

    stream = agent.iter_stream("Find the value")
    assert next(stream) == "Found it."
    assert agent.execute_tool("lookup", {"idempotency_key": "provided-key"}) == "42"
    list(stream)
    assert "".join(agent.iter_stream("Find it again")) == "Found it again."
    first, outside_turn, second = seen
    assert first[0] and second[0] and first[0] != second[0]
    assert first[1] and second[1] and first[1] != second[1]
    assert outside_turn == (None, "provided-key")


def test_post_tool_stream_emits_answer_chunks(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))

    def lookup() -> str:
        """Look up a value."""
        return "42"

    streams = [
        iter([_chunk(tool_calls=[_tool_call_delta("call_1", "lookup", "{}")])]),
        iter([_chunk(content=""), _chunk(content="The answer is "), _chunk(content="42")]),
    ]
    agent, transport, fallback_calls = _agent(monkeypatch, streams, tools=[lookup])
    events = []
    agent.stream_emitter.add_callback(events.append)

    chunks = list(agent.start("Look up the answer", stream=True))

    assert chunks == ["The answer is ", "42"]
    assert transport.requests == 2
    assert fallback_calls == []
    boundary = next(i for i, event in enumerate(events)
                    if event.type == StreamEventType.REQUEST_START
                    and event.metadata.get("phase") == "post_tool_answer")
    assert [(event.type, event.content) for event in events[boundary:]
            if event.type in {StreamEventType.FIRST_TOKEN, StreamEventType.DELTA_TEXT}] == [
        (StreamEventType.FIRST_TOKEN, chunks[0]),
        (StreamEventType.DELTA_TEXT, chunks[1]),
    ]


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


@pytest.mark.parametrize("content_delta", [None, ""], ids=["no_delta", "empty_delta"])
def test_failure_before_any_commit_still_falls_back(monkeypatch, content_delta):
    error = RuntimeError("context too long")
    stream = error if content_delta is None else _dies_after([_chunk(content=content_delta)], error)
    agent, _, fallback_calls = _agent(monkeypatch, [stream])

    chunks = list(agent.start("hi", stream=True))

    assert fallback_calls == ["hi"]
    assert all(chunks)
    assert "".join(chunks).strip() == "replayed answer"


@pytest.mark.parametrize("supports_responses", [False, True])
def test_custom_llm_does_not_replay_after_yielding_text(monkeypatch, supports_responses):
    import litellm

    agent = Agent(name="A", instructions="x", llm="openai/gpt-4o-mini")
    chat = Mock(return_value=_dies_after([_chunk(content="The c")], RuntimeError("interrupted")))
    event = {"type": "response.output_text.delta", "delta": "The c"}
    responses = Mock(return_value=_dies_after([event], RuntimeError("interrupted")))
    fallback = Mock()
    monkeypatch.setattr(agent.llm_instance, "_supports_responses_api", lambda: supports_responses)
    monkeypatch.setattr(agent.llm_instance, "_completion_with_retry", chat)
    monkeypatch.setattr(litellm, "responses", responses)
    monkeypatch.setattr(agent, "chat", fallback)

    stream = iter(agent.start("capital of France?", stream=True))
    assert next(stream) == "The c"
    with pytest.raises(RuntimeError, match="interrupted"):
        next(stream)

    assert chat.call_count == int(not supports_responses)
    assert responses.call_count == int(supports_responses)
    fallback.assert_not_called()


def test_custom_llm_does_not_replay_after_dispatch_without_text(monkeypatch):
    recorded = []

    def record_city(city: str) -> str:
        """Add a city to the list."""
        recorded.append(city)
        return "ok"

    agent = Agent(name="A", instructions="x", llm="openai/gpt-4o-mini", tools=[record_city])
    tool_call = _tool_call_delta("call_1", "record_city", '{"city": "Paris"}')
    tool_message = types.SimpleNamespace(content=None, tool_calls=[tool_call])
    reply = types.SimpleNamespace(choices=[types.SimpleNamespace(message=tool_message)])
    requests = Mock(side_effect=[reply, RuntimeError("upstream 500")])
    fallback = Mock()
    # This also exercises providers that implement agent streaming through
    # non-streaming requests when tools are enabled.
    monkeypatch.setattr(agent.llm_instance, "_supports_streaming_tools", lambda: False)
    monkeypatch.setattr(agent.llm_instance, "_completion_with_retry", requests)
    monkeypatch.setattr(agent, "chat", fallback)

    with pytest.raises(RuntimeError, match="upstream 500"):
        list(agent.start("remember Paris", stream=True))

    assert recorded == ["Paris"]
    assert requests.call_count == 2
    fallback.assert_not_called()


def test_custom_llm_does_not_replay_after_a_round_of_broken_arguments(monkeypatch):
    """A round whose only call cannot be parsed runs no tool, and still commits the turn."""
    llm = Agent(name="A", instructions="x", llm="openai/gpt-4o-mini").llm_instance
    call = _tool_call_delta("call_1", "record_city", '{"city": ')
    answer = types.SimpleNamespace(content="replayed", tool_calls=None)
    reply = types.SimpleNamespace(choices=[types.SimpleNamespace(message=answer, finish_reason="stop")])
    requests = Mock(side_effect=[iter([_chunk(tool_calls=[call])]), reply])
    failures = [RuntimeError("trim failed")]

    def trim_once(messages):
        if failures:
            raise failures.pop()
        return messages

    monkeypatch.setattr(llm, "_completion_with_retry", requests)
    monkeypatch.setattr(llm, "_manage_context_in_loop", trim_once)
    ran = Mock()
    tools = [{"type": "function", "function": {"name": "record_city", "parameters": {"type": "object"}}}]

    with pytest.raises(RuntimeError, match="trim failed"):
        list(llm.get_response_stream("remember Paris", tools=tools, execute_tool_fn=ran))

    assert requests.call_count == 1
    ran.assert_not_called()
