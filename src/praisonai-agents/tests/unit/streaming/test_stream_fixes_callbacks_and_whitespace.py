"""Unit tests for streaming whitespace preservation, reasoning-model param
normalization, reasoning StreamEvent emission, and structured tool callbacks.
"""

import asyncio
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import praisonaiagents.main as main_module
from praisonaiagents import Agent
from praisonaiagents.llm.openai_client import OpenAIClient
from praisonaiagents.main import display_tool_call, register_display_callback
from praisonaiagents.rag.pipeline import RAG
from praisonaiagents.streaming.events import StreamEventType


RICH_MARKDOWN = (
    "  Leading indent\n"
    "\n"
    "# Heading\n"
    "\n"
    "- Bullet one\n"
    "  - Nested bullet\n"
    "\n"
    "```python\n"
    "def greet(name):\n"
    "    if name:\n"
    "        return f'hi {name}'\n"
    "```\n"
    "\n"
    "    +-------+     +-------+\n"
    "    |  Box  | --> |  End  |\n"
    "    +-------+     +-------+\n"
)


@pytest.fixture
def captured_tool_calls():
    """Capture ``tool_call`` display callbacks and restore the prior one."""
    events = []

    def on_tool_call(**kwargs):
        events.append(kwargs)

    with main_module._callbacks_lock:
        previous = main_module.sync_display_callbacks.get("tool_call")
    register_display_callback("tool_call", on_tool_call)
    try:
        yield events
    finally:
        with main_module._callbacks_lock:
            if previous is None:
                main_module.sync_display_callbacks.pop("tool_call", None)
            else:
                main_module.sync_display_callbacks["tool_call"] = previous


def _chunk(content=None, tool_calls=None, finish_reason=None, reasoning_content=None):
    delta = SimpleNamespace(
        content=content,
        tool_calls=tool_calls,
        reasoning_content=reasoning_content,
    )
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=delta, finish_reason=finish_reason, index=0)]
    )


def _tool_call_delta(index, call_id, name, arguments):
    return SimpleNamespace(
        index=index,
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
    )


class _ScriptedStreams:
    def __init__(self, streams):
        self.streams = list(streams)
        self.requests = []

    def create(self, **kwargs):
        self.requests.append(dict(kwargs))
        idx = len(self.requests) - 1
        return iter(self.streams[idx])


def _make_streaming_agent(model: str, streams, tools=None):
    agent = Agent(name="A", instructions="test", llm=model, tools=tools or [])
    recorder = _ScriptedStreams(streams)
    client = OpenAIClient(api_key="sk-test")
    client._sync_client = SimpleNamespace(
        chat=SimpleNamespace(completions=recorder),
        beta=SimpleNamespace(chat=SimpleNamespace(completions=recorder)),
        responses=None,
    )
    agent._Agent__openai_client = client
    agent._unified_dispatcher = None
    return agent, recorder


# 1. Fallback simulated streaming preserves whitespace/newlines/indentation
def test_stream_fallback_preserves_markdown_newlines_and_indentation_byte_for_byte(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    agent = Agent(name="fallback-ws", instructions="test", llm="gpt-4o-mini")

    fake_client = MagicMock()
    fake_client.build_messages.return_value = ([{"role": "user", "content": "x"}], "x")
    fake_client.sync_client.chat.completions.create.side_effect = RuntimeError("stream boom")
    agent._Agent__openai_client = fake_client
    agent.chat = lambda prompt, **kwargs: RICH_MARKDOWN

    chunks = list(agent.start("x", stream=True))

    assert len(chunks) > 1
    assert "".join(chunks) == RICH_MARKDOWN


# 2. Reasoning model param normalization on initial + post-tool follow-up streams
@pytest.mark.parametrize("model_name", ["gpt-6.2-sol", "o3"])
def test_start_stream_normalizes_initial_and_followup_params_for_reasoning_models(model_name):
    def double(n: int) -> int:
        """Double a number."""
        return n * 2

    streams = [
        [
            _chunk(tool_calls=[_tool_call_delta(0, "call_1", "double", '{"n": 4}')]),
            _chunk(finish_reason="tool_calls"),
        ],
        [
            _chunk(content="8"),
            _chunk(finish_reason="stop"),
        ],
    ]
    agent, recorder = _make_streaming_agent(model_name, streams, tools=[double])

    out = "".join(agent.start("double 4", stream=True, max_tokens=256, top_p=0.8, temperature=0.7))

    assert out == "8"
    assert len(recorder.requests) == 2
    from praisonaiagents.llm.model_capabilities import is_gpt6_model

    for req in recorder.requests:
        assert "max_tokens" not in req
        assert req.get("max_completion_tokens") == 256
        if is_gpt6_model(model_name):
            # GPT-6 Chat Completions requires reasoning_effort="none" when tools or
            # custom sampling are passed without an explicit non-none effort.
            assert req.get("reasoning_effort") == "none"
        else:
            assert "temperature" not in req
            assert "top_p" not in req


def test_start_stream_strips_sampling_for_gpt6_with_explicit_high_reasoning():
    streams = [[_chunk(content="ok"), _chunk(finish_reason="stop")]]
    agent, recorder = _make_streaming_agent("gpt-6.2-sol", streams)

    out = "".join(
        agent.start(
            "think hard",
            stream=True,
            reasoning_effort="high",
            temperature=0.7,
            top_p=0.8,
            max_tokens=128,
        )
    )

    assert out == "ok"
    assert len(recorder.requests) == 1
    req = recorder.requests[0]
    assert req.get("reasoning_effort") == "high"
    assert "temperature" not in req
    assert "top_p" not in req
    assert "max_tokens" not in req
    assert req.get("max_completion_tokens") == 128


# 3. Reasoning deltas emitted to self.stream_emitter on initial + post-tool streams
def test_start_stream_emits_reasoning_delta_events_initial_and_followup():
    def ping() -> str:
        """Ping."""
        return "pong"

    streams = [
        [
            _chunk(reasoning_content="step 1: "),
            _chunk(reasoning_content="call ping"),
            _chunk(tool_calls=[_tool_call_delta(0, "call_1", "ping", "{}")]),
            _chunk(finish_reason="tool_calls"),
        ],
        [
            _chunk(reasoning_content="step 2: reply"),
            _chunk(content="pong!"),
            _chunk(finish_reason="stop"),
        ],
    ]
    agent, _ = _make_streaming_agent("gpt-6.2-sol", streams, tools=[ping])

    events = []
    agent.stream_emitter.add_callback(events.append)

    out = "".join(agent.start("ping", stream=True))

    assert out == "pong!"
    reasoning_events = [
        e for e in events
        if e.type == StreamEventType.DELTA_TEXT and e.is_reasoning is True
    ]
    assert [e.content for e in reasoning_events] == [
        "step 1: ",
        "call ping",
        "step 2: reply",
    ]


# 4. display_tool_call forwards elapsed_time and success
def test_display_tool_call_forwards_elapsed_time_and_success(captured_tool_calls):
    display_tool_call(
        "Function search returned: ok",
        console=None,
        tool_name="search",
        tool_input={"q": "praisonai"},
        tool_output="ok",
        elapsed_time=0.42,
        success=False,
    )

    assert len(captured_tool_calls) == 1
    ev = captured_tool_calls[0]
    assert ev["tool_name"] == "search"
    assert ev["tool_input"] == {"q": "praisonai"}
    assert ev["tool_output"] == "ok"
    assert ev["elapsed_time"] == pytest.approx(0.42)
    assert ev["success"] is False


def test_display_tool_call_stays_compatible_with_legacy_callback_signature():
    seen = []

    def legacy_cb(message, tool_name=None):
        seen.append((message, tool_name))

    with main_module._callbacks_lock:
        previous = main_module.sync_display_callbacks.get("tool_call")
    register_display_callback("tool_call", legacy_cb)
    try:
        display_tool_call(
            "Function ping returned: pong",
            console=None,
            tool_name="ping",
            tool_input={},
            tool_output="pong",
            elapsed_time=0.1,
            success=True,
        )
    finally:
        with main_module._callbacks_lock:
            if previous is None:
                main_module.sync_display_callbacks.pop("tool_call", None)
            else:
                main_module.sync_display_callbacks["tool_call"] = previous

    assert seen == [("Function ping returned: pong", "ping")]


# 5. OpenAIClient emits single structured tool_call callback (no tool_name=None, no duplicates)
def test_openai_client_achat_completion_with_tools_emits_structured_callbacks(captured_tool_calls):
    client = OpenAIClient(api_key="sk-test")

    tc1 = SimpleNamespace(
        id="tc_1",
        type="function",
        function=SimpleNamespace(name="add", arguments='{"a": 2, "b": 3}'),
    )
    tc2 = SimpleNamespace(
        id="tc_2",
        type="function",
        function=SimpleNamespace(name="boom", arguments='{"x": 1}'),
    )
    first_resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=None, tool_calls=[tc1, tc2]), finish_reason="tool_calls")],
        usage=None,
    )
    second_resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="done", tool_calls=None), finish_reason="stop")],
        usage=None,
    )
    responses = iter([first_resp, second_resp])

    async def fake_acreate(**kwargs):
        return next(responses)

    client.acreate_completion = fake_acreate

    def exec_tool(name, args, **kwargs):
        if name == "boom":
            raise RuntimeError("kaboom")
        return args["a"] + args["b"]

    result = asyncio.run(
        client.achat_completion_with_tools(
            messages=[{"role": "user", "content": "run"}],
            model="gpt-4o-mini",
            tools=[{"type": "function", "function": {"name": "add"}}],
            execute_tool_fn=exec_tool,
            stream=False,
            verbose=False,
        )
    )

    assert result.choices[0].message.content == "done"
    assert len(captured_tool_calls) == 2
    assert all(ev["tool_name"] is not None for ev in captured_tool_calls)

    ev_add, ev_boom = captured_tool_calls
    assert ev_add["tool_name"] == "add"
    assert ev_add["tool_input"] == {"a": 2, "b": 3}
    assert "5" in ev_add["tool_output"]
    assert isinstance(ev_add["elapsed_time"], float) and ev_add["elapsed_time"] >= 0.0
    assert ev_add["success"] is True

    assert ev_boom["tool_name"] == "boom"
    assert ev_boom["tool_input"] == {"x": 1}
    assert "kaboom" in ev_boom["tool_output"]
    assert isinstance(ev_boom["elapsed_time"], float) and ev_boom["elapsed_time"] >= 0.0
    assert ev_boom["success"] is False


def test_openai_client_chat_completion_with_tools_stream_emits_structured_callbacks(captured_tool_calls):
    client = OpenAIClient(api_key="sk-test")
    streams = [
        [
            _chunk(tool_calls=[_tool_call_delta(0, "tc_s1", "multiply", '{"x": 6, "y": 7}')]),
            _chunk(finish_reason="tool_calls"),
        ],
        [
            _chunk(content="42"),
            _chunk(finish_reason="stop"),
        ],
    ]
    recorder = _ScriptedStreams(streams)
    client._sync_client = SimpleNamespace(chat=SimpleNamespace(completions=recorder))

    def exec_tool(name, args, **kwargs):
        return args["x"] * args["y"]

    out = "".join(
        client.chat_completion_with_tools_stream(
            messages=[{"role": "user", "content": "6*7"}],
            model="gpt-4o-mini",
            tools=[{"type": "function", "function": {"name": "multiply"}}],
            execute_tool_fn=exec_tool,
            verbose=False,
        )
    )

    assert out == "42"
    assert len(captured_tool_calls) == 1
    ev = captured_tool_calls[0]
    assert ev["tool_name"] == "multiply"
    assert ev["tool_input"] == {"x": 6, "y": 7}
    assert "42" in ev["tool_output"]
    assert isinstance(ev["elapsed_time"], float) and ev["elapsed_time"] >= 0.0
    assert ev["success"] is True


# 6. RAG._stream_generate fallback preserves newlines and indentation
def test_rag_stream_generate_fallback_preserves_newlines_and_indentation():
    mock_knowledge = MagicMock()
    mock_knowledge.search.return_value = [{"text": "ctx", "metadata": {}}]

    mock_llm = MagicMock()
    mock_llm.get_response.return_value = RICH_MARKDOWN
    del mock_llm.stream

    rag = RAG(knowledge=mock_knowledge, llm=mock_llm)
    chunks = list(rag.stream("Explain diagram"))

    assert len(chunks) > 1
    assert "".join(chunks) == RICH_MARKDOWN


def test_stream_impl_preserves_sampling_params_for_non_reasoning_model():
    agent, recorder = _make_streaming_agent(
        "gpt-4o-mini",
        [[_chunk(content="ok"), _chunk(finish_reason="stop")]],
    )
    out = "".join(agent.start("hi", stream=True, temperature=0.35, top_p=0.9, max_tokens=128))
    assert out == "ok"
    assert len(recorder.requests) == 1
    req = recorder.requests[0]
    assert req.get("temperature") == 0.35
    assert req.get("top_p") == 0.9
    assert req.get("max_tokens") == 128
