"""LiteLLM get_response(stream=True) and get_response_async(stream=True) hide text tool calls.

Matches #9090's get_response_stream() behavior: when tools + execute_tool_fn are
enabled, streamed deltas in round 1 (and follow-up rounds) must not surface
text-encoded tool calls (``<tool_call>...</tool_call>`` or bare JSON calls on
local models) before ``_recover_text_tool_calls()`` runs, while still flushing
non-tool prose/JSON cleanly at stream end and bypassing hiding once native
``tool_calls`` appear.
"""

import asyncio
from types import SimpleNamespace

import pytest

from praisonaiagents.llm.llm import LLM
from praisonaiagents.streaming.events import StreamEventType


def _chunk(content=None, *, tool_calls=None, reasoning_content=None, finish=None):
    delta = SimpleNamespace(
        content=content,
        tool_calls=tool_calls,
        reasoning_content=reasoning_content,
    )
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=delta, finish_reason=finish)],
        usage=None,
    )


async def _aiter(chunks):
    for ch in chunks:
        yield ch


def _emitted_text(events):
    return "".join(
        e.content or ""
        for e in events
        if e.type in (StreamEventType.FIRST_TOKEN, StreamEventType.DELTA_TEXT) and not e.is_reasoning
    )


def _lookup_tool(ran):
    def lookup(n: int) -> str:
        """Look up n."""
        ran.append(n)
        return f"val-{n}"

    return lookup


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_round_1_hides_tagged_text_tool_call_in_stream_events(monkeypatch, mode):
    llm = LLM(model="openai/qwen3", api_key="k")
    monkeypatch.setattr(LLM, "_supports_responses_api", lambda self: False)
    monkeypatch.setattr(LLM, "_supports_streaming_tools", lambda self: True)

    rounds = [
        [
            _chunk("Checking. <too"),
            _chunk('l_call>{"name": "lookup", "arguments": {"n": 1}}</tool'),
            _chunk("_call>"),
            _chunk(finish="stop"),
        ],
        [_chunk("All "), _chunk("done."), _chunk(finish="stop")],
    ]
    monkeypatch.setattr(LLM, "_completion_with_retry", lambda self, **p: iter(rounds.pop(0)))

    async def _acompletion(self, **p):
        return _aiter(rounds.pop(0))

    monkeypatch.setattr(LLM, "_acompletion_with_retry", _acompletion)

    ran, events = [], []
    lookup = _lookup_tool(ran)
    if mode == "sync":
        result = llm.get_response(
            "go",
            tools=[lookup],
            execute_tool_fn=lambda name, args, *_, **__: lookup(**args),
            stream=True,
            verbose=False,
            stream_callback=events.append,
            emit_events=True,
        )
    else:
        result = asyncio.run(
            llm.get_response_async(
                "go",
                tools=[lookup],
                execute_tool_fn=lambda name, args, *_, **__: lookup(**args),
                stream=True,
                verbose=False,
                stream_callback=events.append,
                emit_events=True,
            )
        )

    assert ran == [1]
    assert result == "All done."
    streamed = _emitted_text(events)
    assert "<tool_call>" not in streamed
    assert "lookup" not in streamed
    assert streamed == "Checking. All done."


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_round_1_hides_bare_json_tool_call_on_local_model(monkeypatch, mode):
    llm = LLM(model="ollama/qwen2.5", api_key="k")
    monkeypatch.setattr(LLM, "_supports_responses_api", lambda self: False)
    monkeypatch.setattr(LLM, "_supports_streaming_tools", lambda self: True)

    rounds = [
        [
            _chunk('{"name": "lookup", '),
            _chunk('"arguments": {"n": 7}}'),
            _chunk(finish="stop"),
        ],
        [_chunk("Result is 7."), _chunk(finish="stop")],
    ]
    monkeypatch.setattr(LLM, "_completion_with_retry", lambda self, **p: iter(rounds.pop(0)))

    async def _acompletion(self, **p):
        return _aiter(rounds.pop(0))

    monkeypatch.setattr(LLM, "_acompletion_with_retry", _acompletion)

    ran, events = [], []
    lookup = _lookup_tool(ran)
    if mode == "sync":
        result = llm.get_response(
            "go",
            tools=[lookup],
            execute_tool_fn=lambda name, args, *_, **__: lookup(**args),
            stream=True,
            verbose=False,
            stream_callback=events.append,
            emit_events=True,
        )
    else:
        result = asyncio.run(
            llm.get_response_async(
                "go",
                tools=[lookup],
                execute_tool_fn=lambda name, args, *_, **__: lookup(**args),
                stream=True,
                verbose=False,
                stream_callback=events.append,
                emit_events=True,
            )
        )

    assert ran == [7]
    assert result == "Result is 7."
    streamed = _emitted_text(events)
    assert '{"name"' not in streamed
    assert streamed == "Result is 7."


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_plain_json_not_a_tool_call_flushes_cleanly_at_stream_end(monkeypatch, mode):
    llm = LLM(model="ollama/qwen2.5", api_key="k", force_tool_usage=False)
    monkeypatch.setattr(LLM, "_supports_responses_api", lambda self: False)
    monkeypatch.setattr(LLM, "_supports_streaming_tools", lambda self: True)

    rounds = [[_chunk('{"answer": '), _chunk('42}'), _chunk(finish="stop")]]
    monkeypatch.setattr(LLM, "_completion_with_retry", lambda self, **p: iter(rounds.pop(0)))

    async def _acompletion(self, **p):
        return _aiter(rounds.pop(0))

    monkeypatch.setattr(LLM, "_acompletion_with_retry", _acompletion)

    ran, events = [], []
    lookup = _lookup_tool(ran)
    if mode == "sync":
        result = llm.get_response(
            "go",
            tools=[lookup],
            execute_tool_fn=lambda name, args, *_, **__: lookup(**args),
            stream=True,
            verbose=False,
            stream_callback=events.append,
            emit_events=True,
        )
    else:
        result = asyncio.run(
            llm.get_response_async(
                "go",
                tools=[lookup],
                execute_tool_fn=lambda name, args, *_, **__: lookup(**args),
                stream=True,
                verbose=False,
                stream_callback=events.append,
                emit_events=True,
            )
        )

    assert ran == []
    assert result == '{"answer": 42}'
    assert _emitted_text(events) == '{"answer": 42}'


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_native_tool_calls_bypass_hiding_and_flush_prose(monkeypatch, mode):
    llm = LLM(model="openai/qwen3", api_key="k")
    monkeypatch.setattr(LLM, "_supports_responses_api", lambda self: False)
    monkeypatch.setattr(LLM, "_supports_streaming_tools", lambda self: True)

    native_tc = [
        SimpleNamespace(
            index=0,
            id="call_native_1",
            type="function",
            function=SimpleNamespace(name="lookup", arguments='{"n": 3}'),
        )
    ]
    rounds = [
        [
            _chunk("Checking <", reasoning_content="thinking"),
            _chunk(None, tool_calls=native_tc),
            _chunk(finish="tool_calls"),
        ],
        [_chunk("Done."), _chunk(finish="stop")],
    ]
    monkeypatch.setattr(LLM, "_completion_with_retry", lambda self, **p: iter(rounds.pop(0)))

    async def _acompletion(self, **p):
        return _aiter(rounds.pop(0))

    monkeypatch.setattr(LLM, "_acompletion_with_retry", _acompletion)

    ran, events = [], []
    lookup = _lookup_tool(ran)
    if mode == "sync":
        result = llm.get_response(
            "go",
            tools=[lookup],
            execute_tool_fn=lambda name, args, *_, **__: lookup(**args),
            stream=True,
            verbose=False,
            stream_callback=events.append,
            emit_events=True,
        )
    else:
        result = asyncio.run(
            llm.get_response_async(
                "go",
                tools=[lookup],
                execute_tool_fn=lambda name, args, *_, **__: lookup(**args),
                stream=True,
                verbose=False,
                stream_callback=events.append,
                emit_events=True,
            )
        )

    assert ran == [3]
    assert result == "Done."
    assert _emitted_text(events) == "Checking <Done."
    if mode == "async":
        reasoning = [e.content for e in events if e.type == StreamEventType.DELTA_TEXT and e.is_reasoning]
        assert reasoning == ["thinking"]


@pytest.mark.parametrize("stream_flag", [True, False])
def test_sync_verbose_live_display_hides_text_tool_call(monkeypatch, stream_flag):
    llm = LLM(model="openai/qwen3", api_key="k")
    monkeypatch.setattr(LLM, "_supports_responses_api", lambda self: False)
    monkeypatch.setattr(LLM, "_supports_streaming_tools", lambda self: True)

    rounds = [
        [
            _chunk("Checking. <too"),
            _chunk('l_call>{"name": "lookup", "arguments": {"n": 2}}</tool'),
            _chunk("_call>"),
            _chunk(finish="stop"),
        ],
        [_chunk("Final answer."), _chunk(finish="stop")],
    ]
    monkeypatch.setattr(LLM, "_completion_with_retry", lambda self, **p: iter(rounds.pop(0)))

    rendered = []

    class _FakeLive:
        def __init__(self, initial, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def update(self, panel):
            rendered.append(panel)

    monkeypatch.setattr("praisonaiagents.llm.llm._get_live", lambda: _FakeLive)
    orig_display = __import__("praisonaiagents.llm.llm", fromlist=["_get_display_functions"])._get_display_functions()
    patched_display = {
        **orig_display,
        "display_generating": lambda text, *a, **k: text,
        "display_interaction": lambda *a, **k: None,
        "display_instruction": lambda *a, **k: None,
        "display_tool_call": lambda *a, **k: None,
        "execute_sync_callback": lambda *a, **k: None,
    }
    monkeypatch.setattr("praisonaiagents.llm.llm._get_display_functions", lambda: patched_display)

    ran = []
    lookup = _lookup_tool(ran)
    result = llm.get_response(
        "go",
        tools=[lookup],
        execute_tool_fn=lambda name, args, *_, **__: lookup(**args),
        stream=stream_flag,
        verbose=True,
    )

    assert ran == [2]
    assert result == "Final answer."
    assert rendered
    assert all("<tool_call>" not in text and "lookup" not in text for text in rendered)
    assert any("Checking." in text for text in rendered)
    assert any("Final answer." in text for text in rendered)


def test_agent_achat_stream_hides_litellm_round_1_text_tool_call(monkeypatch, tmp_path):
    """End-to-end Agent.achat(stream=True) on LiteLLM hides round-1 text tool calls in stream_emitter."""
    from praisonaiagents import Agent

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(LLM, "_supports_responses_api", lambda self: False)
    monkeypatch.setattr(LLM, "_supports_streaming_tools", lambda self: True)

    rounds = [
        [
            _chunk("Let me check. <too"),
            _chunk('l_call>{"name": "lookup", "arguments": {"n": 5}}</tool'),
            _chunk("_call>"),
            _chunk(finish="stop"),
        ],
        [_chunk("Found "), _chunk("val-5."), _chunk(finish="stop")],
    ]

    async def _acompletion(self, **p):
        return _aiter(rounds.pop(0))

    monkeypatch.setattr(LLM, "_acompletion_with_retry", _acompletion)

    ran, events = [], []
    lookup = _lookup_tool(ran)
    agent = Agent(name="a", instructions="Use tools.", llm="openai/qwen3", tools=[lookup], output="silent")
    agent.stream_emitter.add_callback(events.append)

    answer = asyncio.run(agent.achat("find 5", stream=True))

    assert ran == [5]
    assert answer == "Found val-5."
    streamed = _emitted_text(events)
    assert "<tool_call>" not in streamed
    assert "lookup" not in streamed
    assert streamed == "Let me check. Found val-5."

