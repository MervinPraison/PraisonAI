"""Provider failures cannot become successful Responses answers."""

from types import SimpleNamespace

import pytest
from openai.types.responses import ResponseError

from praisonaiagents.llm.llm import LLM, LLMResponseError


@pytest.mark.asyncio
@pytest.mark.parametrize('entry', ['sync', 'async', 'stream', 'astream'])
@pytest.mark.parametrize('shape', ['sdk', 'dict'])
@pytest.mark.parametrize('profile', ['failed', 'missing_error', 'completed'])
async def test_public_responses_failure(entry, shape, profile, monkeypatch):
    error = ResponseError(code='server_error', message='Provider failed.') if profile == 'failed' else None
    status = 'completed' if profile == 'completed' else 'failed'
    fields = {
        'status': status,
        'error': error if shape == 'sdk' or error is None else error.model_dump(),
        'output': [{'type': 'message', 'content': [{'type': 'output_text', 'text': 'partial'}]}],
    }
    response = SimpleNamespace(**fields) if shape == 'sdk' else fields
    llm = LLM(model='gpt-4o-mini')
    requests = []

    def respond(**kwargs):
        requests.append(kwargs)
        return response

    async def arespond(**kwargs):
        return respond(**kwargs)

    llm._call_responses_api = respond
    llm._call_responses_api_async = arespond
    if entry in ('stream', 'astream'):
        import litellm
        monkeypatch.setattr('praisonaiagents.llm.llm.check_model_request', lambda *args: None)
        events = [
            {'type': 'response.output_text.delta', 'delta': 'partial'},
            {'type': 'response.' + status, 'response': response},
        ]
        if shape == 'sdk':
            events = [SimpleNamespace(**event) for event in events]

        def stream(**kwargs):
            requests.append(kwargs)
            return iter(events)

        async def astream(**kwargs):
            requests.append(kwargs)

            async def iterate():
                for event in events:
                    yield event

            return iterate()

        monkeypatch.setattr(litellm, 'responses', stream)
        monkeypatch.setattr(litellm, 'aresponses', astream)

    async def invoke():
        kwargs = dict(stream=entry in ('stream', 'astream'), verbose=False)
        return await llm.get_response_async('question', **kwargs) if entry in ('async', 'astream') else llm.get_response('question', **kwargs)

    if profile == 'completed':
        assert await invoke() == 'partial'
        assert llm._last_stop_reason == 'completed'
    else:
        with pytest.raises(LLMResponseError, match='Responses API failed') as caught:
            await invoke()
        assert llm._last_stop_reason == 'error'
        if error:
            assert 'server_error' in str(caught.value)
            assert 'Provider failed.' in str(caught.value)
    assert len(requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['sync', 'async'])
@pytest.mark.parametrize('shape', ['sdk', 'dict'])
async def test_stream_error_event_prevents_pending_tool_execution(mode, shape, monkeypatch):
    import litellm
    llm = LLM(model='gpt-4o-mini')
    effects = []
    requests = []

    def lookup() -> str:
        """Return a lookup result."""
        effects.append('executed')
        return 'found'

    events = [
        {'type': 'response.output_item.done', 'output_index': 0, 'item': {
            'type': 'function_call', 'call_id': 'call_1', 'name': 'lookup', 'arguments': '{}',
        }},
        {'type': 'error', 'code': 'server_error', 'message': 'Stream failed.'},
    ]
    if shape == 'sdk':
        events = [SimpleNamespace(**event) for event in events]
    monkeypatch.setattr('praisonaiagents.llm.llm.check_model_request', lambda *args: None)

    def stream(**kwargs):
        requests.append(kwargs)
        return iter(events)

    async def astream(**kwargs):
        requests.append(kwargs)

        async def iterate():
            for event in events:
                yield event

        return iterate()

    monkeypatch.setattr(litellm, 'responses', stream)
    monkeypatch.setattr(litellm, 'aresponses', astream)
    with pytest.raises(LLMResponseError, match='Stream failed.'):
        kwargs = dict(stream=True, verbose=False, tools=[lookup], max_iterations=1)
        if mode == 'sync':
            llm.get_response('question', **kwargs)
        else:
            await llm.get_response_async('question', **kwargs)
    assert effects == []
    assert len(requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize('is_async', [False, True], ids=['sync', 'async'])
@pytest.mark.parametrize('status, text, fails', [
    ('cancelled', 'partial', True),
    ('in_progress', '', True),
    ('in_progress', 'whole answer', False),  # a gateway that never updates the status
    (None, 'partial', True),  # the stream was cut: no last event at all
    (None, '', True),
])
async def test_the_last_stream_event_decides_by_its_status(is_async, status, text, fails, monkeypatch):
    import litellm
    monkeypatch.setattr('praisonaiagents.llm.llm.check_model_request', lambda *args: None)
    events = [{'type': 'response.output_text.delta', 'delta': text}] if text else []
    if status:
        events.append({'type': 'response.completed', 'response': {'status': status, 'output': []}})

    async def aevents(**kwargs):
        async def iterate():
            for event in events:
                yield event
        return iterate()

    monkeypatch.setattr(litellm, 'responses', lambda **kwargs: iter(events))
    monkeypatch.setattr(litellm, 'aresponses', aevents)
    llm = LLM(model='gpt-4o-mini')

    async def answer():
        if is_async:
            return (await llm._stream_responses_api_async({}))[0]
        return ''.join(llm._stream_responses_api_events({}))

    if fails:
        with pytest.raises(LLMResponseError):
            await answer()
    else:
        assert await answer() == text


def test_only_the_answer_items_decide_whether_an_in_progress_response_is_usable():
    from praisonaiagents.llm.openai_client import response_failed
    reasoning = {'type': 'reasoning', 'status': 'in_progress'}
    message = {'type': 'message', 'status': 'completed', 'content': [{'type': 'output_text', 'text': 'hi'}]}
    assert not response_failed({'status': 'in_progress', 'output': [reasoning, message]})
    assert response_failed({'status': 'in_progress', 'output': [reasoning]})
    assert response_failed({'status': 'in_progress', 'output': [reasoning, {**message, 'status': 'in_progress'}]})


@pytest.mark.parametrize('base_url, raises', [
    (None, True),
    ('https://api.openai.com/v1', True),
    ('https://eu.api.openai.com/v1', True),
    ('https://API.OPENAI.COM/v1', True),
    ('https://api.openai.com.example.test/v1', False),
    ('http://127.0.0.1:8000/v1', False),
])
def test_a_cut_stream_is_an_error_only_on_openai_hosts(base_url, raises):
    from praisonaiagents.llm.openai_client import check_stream_end
    cut = [SimpleNamespace(choices=[SimpleNamespace(finish_reason=None)], usage=None)]
    client = SimpleNamespace(base_url=base_url)
    if raises:
        with pytest.raises(LLMResponseError):
            check_stream_end(cut, client)
    else:
        check_stream_end(cut, client)
