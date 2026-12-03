"""Thinking-mode providers need the assistant ``reasoning_content`` replayed.

DeepSeek in thinking mode rejects the follow-up request after a tool call
unless the assistant turn carries back the ``reasoning_content`` it returned.
"""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from praisonaiagents import Agent
from praisonaiagents.llm.openai_client import OpenAIClient


@pytest.fixture(autouse=True)
def isolate_project(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")
    monkeypatch.chdir(tmp_path)


def _chunk(message, finish_reason=None):
    return SimpleNamespace(
        id="fixture", created=0, model="deepseek-flash", usage=None,
        choices=[SimpleNamespace(delta=message, finish_reason=finish_reason)],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['sync', 'async', 'stream'])
@pytest.mark.parametrize('reasoning', ['think first', None, ''])
async def test_native_tool_loop_replays_reasoning_content(mode, reasoning):
    client = OpenAIClient(api_key='sk-test-not-real')
    tool = SimpleNamespace(id='call-1', index=0, type='function',
                           function=SimpleNamespace(name='get_value', arguments='{}'))
    first = SimpleNamespace(role='assistant', content=None, tool_calls=[tool])
    if reasoning is not None:
        first.reasoning_content = reasoning
    last = SimpleNamespace(role='assistant', content='done', tool_calls=None)
    rounds = [(first, 'tool_calls'), (last, 'stop')]
    responses = (
        iter([_chunk(message, finish_reason)]) if mode == 'stream'
        else SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=finish_reason)])
        for message, finish_reason in rounds
    )
    requests = []

    def create(**kwargs):
        requests.append(deepcopy(kwargs))
        return next(responses)

    async def acreate(**kwargs):
        return create(**kwargs)

    client._sync_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    client._async_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=acreate)))

    kwargs = dict(messages=[{'role': 'user', 'content': 'get the value'}],
                  tools=[{'type': 'function', 'function': {'name': 'get_value', 'parameters': {'type': 'object', 'properties': {}}}}],
                  execute_tool_fn=lambda name, arguments, **kw: 42, verbose=False, max_iterations=2)
    if mode == 'stream':
        list(client.chat_completion_with_tools_stream(**kwargs))
    elif mode == 'async':
        await client.achat_completion_with_tools(stream=False, **kwargs)
    else:
        client.chat_completion_with_tools(stream=False, **kwargs)

    assert len(requests) == 2
    assistant = [m for m in requests[1]['messages'] if m.get('role') == 'assistant']
    assert len(assistant) == 1
    if reasoning:
        assert assistant[0]['reasoning_content'] == reasoning
    else:
        # Providers that do not return reasoning get the exact same payload.
        assert 'reasoning_content' not in assistant[0]


def test_agent_start_stream_replays_reasoning_for_each_tool_round():
    def get_value() -> int:
        """Return the fixture value."""
        return 42

    def tool_chunk(round_number, reasoning):
        call = SimpleNamespace(
            id=f"call-{round_number}", index=0, type="function",
            function=SimpleNamespace(name="get_value", arguments="{}"),
        )
        return _chunk(SimpleNamespace(
            content=None, reasoning_content=reasoning, tool_calls=[call],
        ), "tool_calls")

    agent = Agent(name="fixture", llm="deepseek-flash", tools=[get_value])
    fake = MagicMock()
    fake.build_messages.return_value = ([{"role": "user", "content": "fixture"}], "fixture")
    create = fake.sync_client.chat.completions.create
    create.side_effect = [
        iter([
            _chunk(SimpleNamespace(content=None, reasoning_content="first ", tool_calls=None)),
            tool_chunk(1, "round"),
        ]),
        iter([tool_chunk(2, "second round")]),
        iter([_chunk(SimpleNamespace(content="done", tool_calls=None), "stop")]),
    ]
    agent._Agent__openai_client = fake

    assert "".join(agent.start("get the value", stream=True)) == "done"
    first_followup, second_followup = [call.kwargs["messages"] for call in create.call_args_list[1:]]
    assert [m["reasoning_content"] for m in first_followup if m["role"] == "assistant"] == ["first round"]
    assert [m["reasoning_content"] for m in second_followup if m["role"] == "assistant"] == [
        "first round", "second round",
    ]
