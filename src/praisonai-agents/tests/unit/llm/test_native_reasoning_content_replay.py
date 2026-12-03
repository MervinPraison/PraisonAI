"""Thinking-mode providers need the assistant ``reasoning_content`` replayed.

DeepSeek in thinking mode rejects the follow-up request after a tool call
unless the assistant turn carries back the ``reasoning_content`` it returned.
"""

from copy import deepcopy
from types import SimpleNamespace

import pytest

import praisonaiagents.llm.openai_client as oc
from praisonaiagents.llm.openai_client import OpenAIClient


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['sync', 'async', 'stream'])
@pytest.mark.parametrize('reasoning', ['think first', None, ''])
async def test_native_tool_loop_replays_reasoning_content(monkeypatch, mode, reasoning):
    client = OpenAIClient(api_key='sk-test-not-real')
    tool = SimpleNamespace(id='call-1', type='function',
                           function=SimpleNamespace(name='get_value', arguments='{}'))
    first = SimpleNamespace(role='assistant', content=None, tool_calls=[tool])
    if reasoning is not None:
        first.reasoning_content = reasoning
    responses = iter([
        SimpleNamespace(choices=[SimpleNamespace(message=first, finish_reason='tool_calls')]),
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            role='assistant', content='done', tool_calls=None), finish_reason='stop')]),
    ])
    requests = []

    def create(**kwargs):
        requests.append(deepcopy(kwargs))
        return [] if mode == 'stream' else next(responses)

    async def acreate(**kwargs):
        return create(**kwargs)

    client._sync_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    client._async_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=acreate)))
    if mode == 'stream':
        monkeypatch.setattr(oc, 'process_stream_chunks', lambda chunks: next(responses))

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
