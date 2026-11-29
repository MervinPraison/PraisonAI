"""Verbose runs record real token usage and make one call per round (#6885).

With ``verbose`` on, the native OpenAI tool loop streams through a Rich Live
display. That branch must ask for the trailing usage chunk, and it must skip
chunks with an empty ``choices`` list (the usage chunk itself, and Azure's
leading ``prompt_filter_results`` chunk) instead of crashing into the
non-streaming retry, which bills the same request a second time.
"""

import io
from types import SimpleNamespace

import pytest
from rich.console import Console

from praisonaiagents.llm.openai_client import OpenAIClient
from praisonaiagents.llm.unified_adapters import OpenAIAdapter
from praisonaiagents.telemetry import token_collector


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path, monkeypatch):
    # AGENTS.md 9.4: never read the developer's machine or write into the checkout.
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)


def _chunk(content=None, finish_reason=None):
    delta = SimpleNamespace(content=content, tool_calls=None, role='assistant')
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=delta, finish_reason=finish_reason)],
        usage=None,
    )


def _empty_chunk(usage=None):
    return SimpleNamespace(choices=[], usage=usage)


async def _stream(include_usage):
    yield _empty_chunk()  # Azure prompt_filter_results shape
    yield _chunk('done')
    yield _chunk(finish_reason='stop')
    if include_usage:  # OpenAI only sends this when asked for it
        yield _empty_chunk(SimpleNamespace(prompt_tokens=7, completion_tokens=3, total_tokens=10))


def _client(requests):
    client = OpenAIClient(api_key='sk-test-not-real')

    async def acreate(**kwargs):
        requests.append(kwargs)
        if kwargs.get('stream'):
            options = kwargs.get('stream_options') or {}
            return _stream(bool(options.get('include_usage')))
        # The non-streaming retry: only reached if the Live branch failed.
        return SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(role='assistant', content='done', tool_calls=None),
                finish_reason='stop')],
            usage=SimpleNamespace(prompt_tokens=7, completion_tokens=3, total_tokens=10),
        )

    client._async_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=acreate)))
    return client


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['sync', 'async'])
async def test_verbose_round_records_usage_with_one_call(mode, monkeypatch):
    # The tool loop tracks usage on the process-wide token collector: give
    # this test its own so the 10 synthetic tokens don't leak into others.
    monkeypatch.setattr(token_collector, "_token_collector", token_collector.TokenCollector())
    requests = []
    client = _client(requests)
    kwargs = dict(
        tools=[{'type': 'function', 'function': {
            'name': 'lookup', 'parameters': {'type': 'object', 'properties': {}}}}],
        execute_tool_fn=lambda name, args, **kw: 'ok',
        console=Console(file=io.StringIO()),
        display_fn=lambda text, start_time: text,
        stream=False, max_iterations=2,
    )
    messages = [{'role': 'user', 'content': 'hi'}]
    if mode == 'async':
        result = await client.achat_completion_with_tools(messages=messages, **kwargs)
    else:
        result = OpenAIAdapter(client).chat_completion(messages, **kwargs)

    assert len(requests) == 1, 'an empty-choices chunk must not trigger a second, billed call'
    assert requests[0]['stream'] is True
    assert requests[0].get('stream_options') == {'include_usage': True}
    assert result.usage.prompt_tokens == 7
    assert result.usage.completion_tokens == 3
