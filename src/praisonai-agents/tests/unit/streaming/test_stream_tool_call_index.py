"""Streamed tool calls from OpenAI-compatible servers that do not follow the
OpenAI ``index`` convention.

Some servers (Gemini's OpenAI endpoint, vLLM, Ollama) send tool-call deltas
without ``index``, or reuse ``index`` 0 for every parallel call. The native
streaming path of ``Agent.start(stream=True)`` indexed by
``tool_call_delta.index`` directly: a missing index raised ``TypeError`` and
parallel calls sharing index 0 were merged into one call with invalid JSON
arguments. ``llm/openai_client.py`` already handles both shapes.
"""

import weakref
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from praisonaiagents import Agent


@pytest.fixture(autouse=True)
def isolate_project(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)


def _tc(id=None, name=None, arguments=None, index=None):
    return SimpleNamespace(
        index=index, id=id, type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def _chunk(content=None, tool_calls=None):
    return SimpleNamespace(
        choices=[SimpleNamespace(
            delta=SimpleNamespace(content=content, tool_calls=tool_calls),
            finish_reason=None,
        )],
        usage=None,
    )


def _run(monkeypatch, tool_chunks, *followup_chunks):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    seen = []

    def get_weather(city: str) -> str:
        """Return the weather for a city."""
        seen.append(city)
        return f"sunny in {city}"

    agent = Agent(name="t", instructions="test", llm="gpt-4o-mini", tools=[get_weather])
    fake = MagicMock()
    fake.build_messages.return_value = ([{"role": "user", "content": "x"}], "x")
    fake.sync_client.chat.completions.create.side_effect = [
        iter(tool_chunks),
        *(iter(chunks) for chunks in followup_chunks),
        iter([_chunk(content="done")]),
    ]
    agent._Agent__openai_client = fake
    out = "".join(c for c in agent.start("weather?", stream=True) if c)
    return seen, out


def test_tool_call_deltas_without_index(monkeypatch):
    seen, out = _run(monkeypatch, [
        _chunk(tool_calls=[_tc(id="call_a", name="get_weather", arguments='{"city": ')]),
        _chunk(tool_calls=[_tc(arguments='"Paris"}')]),
        _chunk(tool_calls=[_tc(id="call_b", name="get_weather", arguments='{"city": "Rome"}')]),
    ])
    assert seen == ["Paris", "Rome"]
    assert "done" in out


def test_parallel_tool_calls_reusing_index_zero(monkeypatch):
    seen, out = _run(monkeypatch, [
        _chunk(tool_calls=[_tc(index=0, id="call_a", name="get_weather", arguments='{"city": "Paris"}')]),
        _chunk(tool_calls=[_tc(index=0, id="call_b", name="get_weather", arguments='{"city":')]),
        _chunk(tool_calls=[_tc(index=0, arguments=' "Rome"}')]),
    ])
    assert seen == ["Paris", "Rome"]
    assert "done" in out


def test_standard_indexed_fragments_still_accumulate(monkeypatch):
    seen, out = _run(monkeypatch, [
        _chunk(tool_calls=[_tc(index=0, id="call_a", name="get_weather", arguments='{"ci')]),
        _chunk(tool_calls=[_tc(index=1, id="call_b", name="get_weather", arguments='{"city": "Rome"}')]),
        _chunk(tool_calls=[_tc(index=0, arguments='ty": "Paris"}')]),
    ])
    assert seen == ["Paris", "Rome"]
    assert "done" in out


def test_sparse_indices_and_repeated_ids_in_followup(monkeypatch):
    seen, out = _run(
        monkeypatch,
        [_chunk(tool_calls=[_tc(id="first", name="get_weather", arguments='{"city": "Paris"}')])],
        [
            _chunk(tool_calls=[_tc(index=1024, id="call_a", name="get_weather", arguments='{"city":')]),
            _chunk(tool_calls=[_tc(index=1024, id="call_b", name="get_weather", arguments='{"city": "Rome"}')]),
            _chunk(tool_calls=[_tc(id="call_a", arguments=' "Tokyo"}')]),
            _chunk(tool_calls=[_tc(index=1025, id="call_c", name="get_weather", arguments='{"city": "Oslo"}')]),
        ],
    )
    assert seen == ["Paris", "Tokyo", "Rome", "Oslo"]
    assert "done" in out


def test_a_long_stream_does_not_keep_its_chunks(monkeypatch):
    """Neither the first model call nor the one after a tool holds what it has already read."""
    most = []

    def long_answer(*first):
        alive = weakref.WeakSet()
        for chunk in [*first, *(_chunk(content="w") for _ in range(50))][::-1]:
            pending.append(chunk)
        while pending:
            chunk = pending.pop()
            alive.add(chunk)
            yield chunk
            del chunk
            most.append(len(alive))

    class Chunk(SimpleNamespace):
        __hash__ = object.__hash__

    pending = []
    monkeypatch.setitem(_chunk.__globals__, "SimpleNamespace", Chunk)
    call = _chunk(tool_calls=[_tc(id="call_a", name="get_weather", arguments='{"city": "Paris"}')])
    seen, out = _run(monkeypatch, long_answer(call), long_answer())
    assert seen == ["Paris"] and out.count("w") == 100
    assert len(most) == 101 and max(most) <= 3
