"""Sync and async Responses streaming share one event dispatch and agree on results."""

from types import SimpleNamespace

import pytest

from praisonaiagents.llm.llm import LLM


def _events(shape):
    events = [
        {'type': 'response.reasoning_summary_text.delta', 'delta': 'think'},
        {'type': 'response.output_text.delta', 'delta': 'Hel'},
        {'type': 'response.output_text.delta', 'delta': ''},
        {'type': 'response.output_text.delta', 'delta': 'lo'},
        # Tool at index 2 streams args, then its done event supplies id/name.
        {'type': 'response.function_call_arguments.delta', 'output_index': 2, 'item_id': 'it_2', 'delta': '{"a":'},
        {'type': 'response.function_call_arguments.delta', 'output_index': 2, 'delta': '1}'},
        {'type': 'response.output_item.done', 'output_index': 2,
         'item': {'type': 'function_call', 'call_id': 'call_2', 'name': 'second', 'arguments': '{"ignored":1}'}},
        # Tool at index 1 only arrives through its done event.
        {'type': 'response.output_item.done', 'output_index': 1,
         'item': {'type': 'function_call', 'call_id': 'call_1', 'name': 'first', 'arguments': '{}'}},
        {'type': 'response.output_item.done', 'output_index': 0, 'item': {'type': 'message'}},
        {'type': 'response.completed', 'response': {'id': 'resp_1'}},
    ]
    if shape == 'sdk':
        def ns(event):
            out = dict(event)
            if isinstance(out.get('item'), dict):
                out['item'] = SimpleNamespace(**out['item'])
            return SimpleNamespace(**out)
        events = [ns(e) for e in events]
    return events


EXPECTED_TOOLS = [
    {'id': 'call_1', 'type': 'function', 'function': {'name': 'first', 'arguments': '{}'}},
    {'id': 'call_2', 'type': 'function', 'function': {'name': 'second', 'arguments': '{"a":1}'}},
]


@pytest.mark.asyncio
@pytest.mark.parametrize('shape', ['sdk', 'dict'])
async def test_sync_and_async_stream_dispatch_agree(shape, monkeypatch):
    import litellm

    monkeypatch.delenv('OPENAI_API_BASE', raising=False)
    monkeypatch.delenv('OPENAI_BASE_URL', raising=False)
    monkeypatch.setattr('praisonaiagents.llm.llm.check_model_request', lambda *args: None)
    events = _events(shape)

    def stream(**kwargs):
        return iter(events)

    async def astream(**kwargs):
        async def iterate():
            for event in events:
                yield event
        return iterate()

    monkeypatch.setattr(litellm, 'responses', stream)
    monkeypatch.setattr(litellm, 'aresponses', astream)

    sync_seen, async_seen, notified = [], [], []
    llm = LLM(model='gpt-4o-mini')
    gen = llm._responses_stream_events(
        {'model': 'gpt-4o-mini', 'input': 'q'}, stream_callback=sync_seen.append,
        emit_events=True, on_text_delta=lambda: notified.append(1))
    yielded = []
    while True:
        try:
            yielded.append(next(gen))
        except StopIteration as stop:
            sync_result = stop.value
            break

    async_result = await LLM(model='gpt-4o-mini')._stream_responses_api_async_impl(
        {'model': 'gpt-4o-mini', 'input': 'q'}, stream_callback=async_seen.append, emit_events=True)

    assert yielded == ['Hel', 'lo']
    assert len(notified) == 2
    assert sync_result == ('Hello', EXPECTED_TOOLS, {'id': 'resp_1'})
    assert async_result == sync_result
    describe = lambda seen: [(e.content, e.is_reasoning) for e in seen]
    assert describe(sync_seen) == describe(async_seen) == [('think', True), ('Hel', False), ('lo', False)]
