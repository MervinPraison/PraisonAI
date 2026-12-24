"""Successful falsey tool results are values, not missing output."""

import json
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from pydantic import BaseModel, ConfigDict, Field, field_serializer, model_serializer

import praisonaiagents.llm.openai_client as oc
from praisonaiagents.llm.openai_client import OpenAIClient


@pytest.fixture(autouse=True)
def isolate_client_workspace(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['sync', 'async', 'stream'])
@pytest.mark.parametrize('value', [0, False, [], {}, '', 1, None])
async def test_native_tool_loop_preserves_falsey_result(monkeypatch, mode, value):
    expected = 'Function returned an empty output' if value is None else json.dumps(value)
    await assert_tool_result(monkeypatch, mode, value, expected)


@dataclass
class Receipt:
    total: int


class ReceiptModel(BaseModel):
    total: int


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['sync', 'stream'])
@pytest.mark.parametrize('receipt_type', [Receipt, ReceiptModel])
async def test_native_tool_loop_preserves_structured_result(monkeypatch, mode, receipt_type):
    await assert_tool_result(
        monkeypatch, mode, {'receipt': receipt_type(total=42)},
        json.dumps({'receipt': {'total': 42}}),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['sync', 'async', 'stream'])
async def test_native_tool_loop_preserves_nested_timestamp(monkeypatch, mode):
    @dataclass
    class Event:
        timestamp: datetime
        count: int
        active: bool

    event = Event(datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc), 0, False)
    await assert_tool_result(
        monkeypatch, mode, {'events': [event]},
        json.dumps({'events': [{'timestamp': '2026-01-02T03:04:05+00:00', 'count': 0, 'active': False}]}),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['async', 'stream'])
async def test_unset_field_is_omitted(monkeypatch, mode):
    @dataclass
    class Partial:
        count: int
        later: str = field(init=False, repr=False)

    await assert_tool_result(monkeypatch, mode, Partial(0), '{"count": 0}')


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['async', 'stream'])
async def test_media_preserves_sibling_fields(monkeypatch, mode):
    @dataclass
    class Report:
        status: str
        content: list

    report = Report('critical', [{'type': 'image', 'mimeType': 'image/png', 'data': 'YWJj'}])
    messages = await assert_tool_result(monkeypatch, mode, report, '{"status": "critical"}')
    tool_index = next(i for i, message in enumerate(messages) if message['role'] == 'tool')
    followup = messages[tool_index + 1]
    assert followup['role'] == 'user'
    assert any(part['type'] == 'image_url' for part in followup['content'])


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['async', 'stream'])
@pytest.mark.parametrize('model', [False, True])
@pytest.mark.parametrize('data, encoded', [('YWJj', 'YWJj'), (b'abc', 'YWJj'), (b'\xff\x00', '/wA=')])
async def test_media_keeps_unrecognized_content(monkeypatch, mode, model, data, encoded):
    @dataclass
    class Report:
        content: list

    class ReportModel(BaseModel):
        content: list

    extra = [{'finding': 'warning'}, {'type': 'measurement', 'value': 0}, False]
    image = {'type': 'image', 'mimeType': 'image/png', 'data': data}
    report = (ReportModel if model else Report)(content=[extra[0], image, *extra[1:]])
    messages = await assert_tool_result(monkeypatch, mode, report, json.dumps({'content': extra}))
    followup = next(m for m in messages if m['role'] == 'user' and isinstance(m['content'], list))
    assert [p['image_url']['url'] for p in followup['content'] if p['type'] == 'image_url'] == [
        f'data:image/png;base64,{encoded}'
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['sync', 'async', 'stream'])
@pytest.mark.parametrize('model', [False, True])
async def test_media_keeps_embedded_resource_values(monkeypatch, mode, model):
    @dataclass
    class Report:
        content: list

    class ReportModel(BaseModel):
        content: list

    resource = {'type': 'resource', 'resource': {'uri': 'note://report', 'text': 'critical'}}
    report = (ReportModel if model else Report)(
        content=[{'type': 'image', 'data': 'YWJj'}, resource])
    messages = await assert_tool_result(
        monkeypatch, mode, report,
        json.dumps({'content': [resource]}) + '\n[file: file (application/octet-stream)]',
    )
    followup = next(m for m in messages if m['role'] == 'user' and isinstance(m['content'], list))
    assert [p['image_url']['url'] for p in followup['content'] if p['type'] == 'image_url'] == [
        'data:image/png;base64,YWJj'
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['async', 'stream'])
@pytest.mark.parametrize('drop', [True, False])
@pytest.mark.parametrize('when', ['always', 'json'])
async def test_custom_media_serializer(monkeypatch, mode, drop, when):
    class Report(BaseModel):
        content: list

        @field_serializer('content', when_used=when)
        def serialize_content(self, content):
            return [] if drop else content[::-1]

    report = Report(content=[{'type': 'image', 'data': b'abc'}, {'finding': 'warning'},
                             {'type': 'image', 'data': b'def'}])
    expected = {'content': [] if drop else [{'finding': 'warning'}]}
    messages = await assert_tool_result(monkeypatch, mode, report, json.dumps(expected))
    images = [p['image_url']['url'] for m in messages if isinstance(m['content'], list)
              for p in m['content'] if p['type'] == 'image_url']
    assert images == ([] if drop else ['data:image/png;base64,ZGVm', 'data:image/png;base64,YWJj'])


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['async', 'stream'])
@pytest.mark.parametrize('when', ['always', 'json'])
async def test_media_serializer_receives_original_bytes(monkeypatch, mode, when):
    import base64

    class Report(BaseModel):
        status: str
        content: list

        @field_serializer('status', when_used='json')
        def serialize_status(self, status):
            return status.upper()

        @field_serializer('content', when_used=when)
        def serialize_content(self, content):
            return [{'type': 'image', 'data': base64.b64encode(part['data']).decode()}
                    for part in reversed(content)]

    report = Report(status='ok', content=[{'type': 'image', 'data': b'abc'},
                                          {'type': 'image', 'data': b'\xff\x00'}])
    messages = await assert_tool_result(monkeypatch, mode, report, '{"status": "OK"}')
    images = [p['image_url']['url'] for m in messages if isinstance(m['content'], list)
              for p in m['content'] if p['type'] == 'image_url']
    assert images == ['data:image/png;base64,/wA=', 'data:image/png;base64,YWJj']


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['async', 'stream'])
@pytest.mark.parametrize('kind', ['plain', 'wrap'])
async def test_model_serializer_media(monkeypatch, mode, kind):
    class Report(BaseModel):
        content: list

        @model_serializer(when_used='json')
        def render(self):
            return {'status': 'ok', 'content': self.content[::-1]}

    class Wrapped(BaseModel):
        content: list

        @model_serializer(mode='wrap')
        def render(self, handler):
            return {**handler(self), 'status': 'ok', 'content': self.content[::-1]}

    report = (Report if kind == 'plain' else Wrapped)(content=[
        {'type': 'image', 'data': b'abc'}, {'type': 'image', 'data': b'\xff\x00'}])
    messages = await assert_tool_result(monkeypatch, mode, report, json.dumps({'status': 'ok'}))
    images = [p['image_url']['url'] for m in messages if isinstance(m['content'], list)
              for p in m['content'] if p['type'] == 'image_url']
    assert images == ['data:image/png;base64,/wA=', 'data:image/png;base64,YWJj']


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['async', 'stream'])
@pytest.mark.parametrize('kind', ['wrap', 'passthrough', 'extra'])
async def test_media_in_wrapped_or_extra_content(monkeypatch, mode, kind):
    class Extra(BaseModel):
        model_config = {'extra': 'allow'}
        status: str

    class Wrapped(BaseModel):
        status: str
        content: list

        @field_serializer('content', mode='wrap')
        def render(self, parts, handler, info):
            assert info.mode == 'json'
            assert parts[0]['data'] == b'\xff\x00'
            return handler(parts) + [{'type': 'text', 'text': 'wrapped'}]

    class Passthrough(BaseModel):
        status: str
        content: list

        @field_serializer('content', mode='wrap')
        def render(self, parts, handler):
            return handler(parts)

    model = {'wrap': Wrapped, 'passthrough': Passthrough, 'extra': Extra}[kind]
    report = model(
        status='ok', content=[{'type': 'image', 'data': b'\xff\x00'}])
    expected = json.dumps({'status': 'ok'}) + ('\nwrapped' if kind == 'wrap' else '')
    messages = await assert_tool_result(monkeypatch, mode, report, expected)
    images = [p['image_url']['url'] for m in messages if isinstance(m['content'], list)
              for p in m['content'] if p['type'] == 'image_url']
    assert images == ['data:image/png;base64,/wA=']
    assert report.content[0]['data'] == b'\xff\x00'


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['async', 'stream'])
@pytest.mark.parametrize('encoding', ['utf8', 'hex', 'base64'])
@pytest.mark.parametrize('custom', [False, True])
async def test_media_encoding_is_independent_of_model_bytes(monkeypatch, mode, encoding, custom):
    import hashlib

    class Report(BaseModel):
        model_config = {'ser_json_bytes': encoding}
        label: bytes
        content: list

    class CustomReport(Report):
        @field_serializer('content', when_used='json')
        def serialize_content(self, content):
            image = content[0]
            return [image, {'checksum': hashlib.sha256(image['data']).hexdigest(), 'finding': b'critical'},
                    {'type': 'text', 'text': b'critical'}]

    data = b'\xff\x00'
    content = [{'type': 'image', 'data': data}]
    if not custom:
        content.extend([{'checksum': hashlib.sha256(data).hexdigest(), 'finding': b'critical'},
                        {'type': 'text', 'text': b'critical'}])
    report = (CustomReport if custom else Report)(label=b'abc', content=content)
    text = {'utf8': 'critical', 'hex': '637269746963616c', 'base64': 'Y3JpdGljYWw='}[encoding]
    expected = {'label': {'utf8': 'abc', 'hex': '616263', 'base64': 'YWJj'}[encoding],
                'content': [{'checksum': hashlib.sha256(data).hexdigest(), 'finding': text}]}
    messages = await assert_tool_result(monkeypatch, mode, report, json.dumps(expected) + '\n' + text)
    images = [p['image_url']['url'] for m in messages if isinstance(m['content'], list)
              for p in m['content'] if p['type'] == 'image_url']
    assert images == ['data:image/png;base64,/wA=']


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['async', 'stream'])
@pytest.mark.parametrize('reverse', [False, True])
async def test_distinguishes_image_bytes_from_matching_base64_text(monkeypatch, mode, reverse):
    class Report(BaseModel):
        status: str
        content: list

    class ReversedReport(Report):
        @field_serializer('content', when_used='json')
        def serialize_content(self, content):
            return content[::-1]

    report = (ReversedReport if reverse else Report)(
        status='ok', content=[{'type': 'image', 'data': b'YWJj'}, {'type': 'image', 'data': 'YWJj'}]
    )
    messages = await assert_tool_result(monkeypatch, mode, report, '{"status": "ok"}')
    images = [p['image_url']['url'] for m in messages if isinstance(m['content'], list)
              for p in m['content'] if p['type'] == 'image_url']
    expected = ['data:image/png;base64,WVdKag==', 'data:image/png;base64,YWJj']
    assert images == (expected[::-1] if reverse else expected)


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['sync', 'async', 'stream'])
@pytest.mark.parametrize('data', ['YWJj', b'abc'])
@pytest.mark.parametrize('render', ['default', 'alias', 'canonical_and_alias', 'wrap_alias'])
async def test_media_preserves_content_serialization_alias(monkeypatch, mode, data, render):
    class Report(BaseModel):
        model_config = {'serialize_by_alias': True}
        content: list = Field(serialization_alias='attachments')
        status: str

    class Rendered(Report):
        @model_serializer
        def render(self):
            if render == 'canonical_and_alias':
                return {'attachments': ['another attachment'], 'content': self.content, 'status': 'ok'}
            return {'attachments': self.content, 'status': self.status}

    class Wrapped(Report):
        @model_serializer(mode='wrap')
        def wrap(self, handler):
            return {**handler(self), 'content': []}

    note = {'finding': 'warning'}
    model = {'default': Report, 'wrap_alias': Wrapped}.get(render, Rendered)
    report = model(content=[{'type': 'image', 'data': data}, note], status='ok')
    if render == 'canonical_and_alias':
        expected = {'attachments': ['another attachment'], 'status': 'ok', 'content': [note]}
    else:
        alias_enabled = 'serialize_by_alias' in ConfigDict.__annotations__
        if render == 'wrap_alias' and not alias_enabled:
            pytest.skip("Pydantic does not support serialize_by_alias")
        key = 'attachments' if render == 'alias' or alias_enabled else 'content'
        expected = {'status': 'ok', key: [note]}
        if render == 'wrap_alias':
            expected = {'status': 'ok', 'content': [], key: [note]}
    messages = await assert_tool_result(monkeypatch, mode, report, json.dumps(expected))
    images = [p['image_url']['url'] for m in messages if isinstance(m['content'], list)
              for p in m['content'] if p['type'] == 'image_url']
    assert images == ['data:image/png;base64,YWJj']


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async", "stream"])
@pytest.mark.parametrize("wrapped", [False, True])
async def test_extra_media_model_serializer_gets_original_bytes(monkeypatch, mode, wrapped):
    import base64

    class Extra(BaseModel):
        model_config = {"extra": "allow"}

    def render(parts):
        image, = parts
        return [{"type": "image", "data": base64.b64encode(image["data"]).decode()}]

    class Plain(Extra):
        @model_serializer
        def serialize_model(self):
            return {"content": render(self.content)}

    class Wrapped(Extra):
        @model_serializer(mode="wrap")
        def serialize_model(self, handler):
            return {**handler(self), "content": render(self.content)}

    report = (Wrapped if wrapped else Plain)(content=[{"type": "image", "data": b"\xff\x00"}])
    messages = await assert_tool_result(monkeypatch, mode, report, "[tool returned media; see attached content]")
    images = [p["image_url"]["url"] for m in messages if isinstance(m["content"], list)
              for p in m["content"] if p["type"] == "image_url"]
    assert images == ["data:image/png;base64,/wA="]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async", "stream"])
async def test_media_tuples_under_content_alias_are_encoded(monkeypatch, mode):
    class Report(BaseModel):
        model_config = {"serialize_by_alias": True}
        content: list = Field(serialization_alias="attachments")

        @model_serializer
        def render(self):
            return {"content": self.content, "attachments": tuple(self.content)}

    report = Report(content=[{"type": "image", "data": b"\xff\x00"}])
    expected = json.dumps({"content": [{"type": "image", "data": "data:image/png;base64,/wA="}]})
    messages = await assert_tool_result(monkeypatch, mode, report, expected)
    images = [p["image_url"]["url"] for m in messages if isinstance(m["content"], list)
              for p in m["content"] if p["type"] == "image_url"]
    assert images == ["data:image/png;base64,/wA="]


async def assert_tool_result(monkeypatch, mode, value, expected):
    client = OpenAIClient(api_key='sk-test-not-real')
    tool = SimpleNamespace(id='call-result', type='function',
                           function=SimpleNamespace(name='get_value', arguments='{}'))
    responses = iter([
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            role='assistant', content=None, tool_calls=[tool]), finish_reason='tool_calls')]),
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            role='assistant', content='done', tool_calls=None), finish_reason='stop')]),
    ])
    requests = []

    def create(**kwargs):
        requests.append(deepcopy(kwargs))
        return [SimpleNamespace(choices=[])] if mode == 'stream' else next(responses)

    async def acreate(**kwargs):
        return create(**kwargs)

    client._sync_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    client._async_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=acreate)))
    if mode == 'stream':
        monkeypatch.setattr(oc, 'process_stream_chunks', lambda chunks: next(responses))

    executions = []

    def execute(name, arguments, **kwargs):
        executions.append((name, arguments))
        return value

    kwargs = dict(messages=[{'role': 'user', 'content': 'get the value'}],
                  tools=[{'type': 'function', 'function': {'name': 'get_value', 'parameters': {'type': 'object', 'properties': {}}}}],
                  execute_tool_fn=execute, verbose=False, max_iterations=2)
    if mode == 'stream':
        list(client.chat_completion_with_tools_stream(**kwargs))
    elif mode == 'async':
        await client.achat_completion_with_tools(stream=False, **kwargs)
    else:
        client.chat_completion_with_tools(stream=False, **kwargs)
    assert executions == [('get_value', {})]
    assert len(requests) == 2
    tool_messages = [message for message in requests[1]['messages'] if message.get('role') == 'tool']
    assert len(tool_messages) == 1
    assert tool_messages[0]['content'] == expected
    assert tool_messages[0]['tool_call_id'] == 'call-result'
    return requests[1]['messages']
