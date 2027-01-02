"""The four native Chat Completions stream loops turn the same chunks into the same events.

Sync and async, each with and without a live display. With a display the events
of one chunk are text, tool calls, reasoning; without one they are reasoning,
text, tool calls. Nothing else about the events differs.
"""
import asyncio
from io import StringIO
from types import SimpleNamespace as NS

import pytest
from rich.console import Console

from praisonaiagents.llm import openai_client as oc
from praisonaiagents.llm.llm import LLMResponseError

LOOPS = ["sync-shown", "sync-quiet", "async-shown", "async-quiet"]
CALLBACKS = [(loop, "plain") for loop in LOOPS] + [(loop, "coroutine") for loop in LOOPS if loop[0] == "a"]
LOCAL, OPENAI = "http://127.0.0.1:9/v1", "https://api.openai.com/v1"


def _chunk(finish=None, **delta):
    return NS(choices=[NS(index=0, delta=NS(**{"content": None, **delta}), finish_reason=finish)])


def _call(index, call_id, name, arguments):
    return NS(index=index, id=call_id, function=NS(name=name, arguments=arguments))


def _usage():
    return NS(choices=[], usage=NS(prompt_tokens=3, completion_tokens=2, total_tokens=5))


CHUNKS = {
    "text": [_chunk(content="Hel"), _chunk(content="lo"), _chunk("stop")],
    "reasoning-and-text": [_chunk(content="A", reasoning_content="r1"),
                           _chunk("stop", content="B", reasoning_content="r2")],
    "tool-pieces": [_chunk(tool_calls=[_call(0, "c1", "f", '{"a":')]),
                    _chunk(tool_calls=[_call(0, None, None, "1}"), NS(index=1, id="c2", function=None)]),
                    _chunk("tool_calls", tool_calls=None)],
    "all-in-one": [_chunk("stop", content="A", reasoning_content="r", tool_calls=[_call(0, "c1", "f", "{}")])],
    "no-choices": [NS(choices=[]), _chunk("stop", content="ok")],
    "usage-last": [_chunk("stop", content="ok"), _usage()],
    "no-finish": [_chunk(content="half")],
}

_NONE = (None, False, None, None)


def _request():
    return ("request_start", None, False, None, {"model": "m", "message_count": 1})


def _headers():
    return ("headers_received", *_NONE)


def _first(text):
    return ("first_token", text, False, None, None)


def _text(text):
    return ("delta_text", text, False, None, None)


def _think(text):
    return ("delta_text", text, True, None, None)


def _tool(index, call_id, name, arguments):
    return ("delta_tool_call", None, False,
            {"index": index, "id": call_id, "name": name, "arguments": arguments}, None)


def _last():
    return ("last_token", *_NONE)


def _end(count):
    return ("stream_end", None, False, None, {"chunk_count": count})


TOOL_PIECES = [_tool(0, "c1", "f", '{"a":'), _tool(0, None, None, "1}"), _tool(1, "c2", None, None), _end(3)]
# name: (events with a display, events without one)
EVENTS = {
    "text": 2 * [[_first("Hel"), _text("lo"), _last(), _end(3)]],
    "reasoning-and-text": [[_first("A"), _think("r1"), _text("B"), _think("r2"), _last(), _end(2)],
                           [_think("r1"), _first("A"), _think("r2"), _text("B"), _last(), _end(2)]],
    "tool-pieces": 2 * [TOOL_PIECES],
    "all-in-one": [[_first("A"), _tool(0, "c1", "f", "{}"), _think("r"), _last(), _end(1)],
                   [_think("r"), _first("A"), _tool(0, "c1", "f", "{}"), _last(), _end(1)]],
    "no-choices": 2 * [[_first("ok"), _last(), _end(2)]],
    "usage-last": 2 * [[_first("ok"), _last(), _end(2)]],
    "no-finish": 2 * [[_first("half"), _last(), _end(1)]],
}
ANSWERS = {"text": "Hello", "reasoning-and-text": "AB", "tool-pieces": "", "all-in-one": "A",
           "no-choices": "ok", "usage-last": "ok", "no-finish": "half"}


def _expected(loop, case):
    return [_request(), _headers()] + EVENTS[case][loop.endswith("quiet")]


def _run(loop, chunks, callback="plain", base_url=LOCAL, events=None, pulled=None, **kwargs):
    events = [] if events is None else events

    def stream():
        for chunk in chunks:
            if pulled is not None:
                pulled.append(len(events))
            yield chunk

    async def astream():
        for chunk in stream():
            yield chunk

    async def acreate(**params):
        return astream()

    def record(event):
        events.append((event.type.value, event.content, event.is_reasoning, event.tool_call, event.metadata))

    async def arecord(event):
        await asyncio.sleep(0)
        record(event)

    client = oc.OpenAIClient(api_key="sk-test-not-real", base_url=base_url)
    client._sync_client = NS(chat=NS(completions=NS(create=lambda **params: stream())))
    client._async_client = NS(chat=NS(completions=NS(create=acreate)))
    call = dict(messages=[{"role": "user", "content": "q"}], model="m", emit_events=True,
                stream_callback=arecord if callback == "coroutine" else record,
                console=Console(file=StringIO()))
    if loop.endswith("shown"):
        call["display_fn"] = lambda text, start: text
    call.update(kwargs)
    if loop.startswith("sync"):
        return client.process_stream_response(**call), events
    return asyncio.run(client.process_stream_response_async(**call)), events


@pytest.mark.parametrize("case", CHUNKS)
@pytest.mark.parametrize("loop,callback", CALLBACKS)
def test_events(loop, callback, case):
    response, events = _run(loop, CHUNKS[case], callback)
    assert events == _expected(loop, case)
    assert response.choices[0].message.content == ANSWERS[case]


@pytest.mark.parametrize("case", CHUNKS)
@pytest.mark.parametrize("loop,callback", CALLBACKS)
def test_events_off(loop, callback, case):
    response, events = _run(loop, CHUNKS[case], callback, emit_events=False)
    assert events == []
    assert response.choices[0].message.content == ANSWERS[case]


@pytest.mark.parametrize("loop", LOOPS)
def test_events_of_a_chunk_are_sent_before_the_next_is_read(loop):
    pulled = []
    _run(loop, CHUNKS["text"], pulled=pulled)
    assert pulled == [2, 3, 4]


@pytest.mark.parametrize("loop", LOOPS)
def test_a_cut_stream_sends_no_end_events(loop):
    events = []
    with pytest.raises(LLMResponseError, match="cut before it finished"):
        _run(loop, CHUNKS["no-finish"], base_url=OPENAI, events=events)
    assert events == [_request(), _headers(), _first("half")]


@pytest.mark.parametrize("reasoning_steps", [False, True])
@pytest.mark.parametrize("loop", ["sync-shown", "async-shown"])
def test_live_display_text(monkeypatch, loop, reasoning_steps):
    shown = []
    monkeypatch.setattr(oc, "_live_update", lambda live, fn, text, start: shown.append(text))
    _run(loop, CHUNKS["reasoning-and-text"], reasoning_steps=reasoning_steps)
    assert shown == (["A", "A\n[Reasoning: r1]", "AB", "AB\n[Reasoning: r1r2]"]
                     if reasoning_steps else ["A", "AB"])


@pytest.mark.parametrize("emit_events", [False, True])
@pytest.mark.parametrize("loop", LOOPS)
def test_only_the_sync_loops_log_time_to_first_token(monkeypatch, loop, emit_events):
    lines = []
    monkeypatch.setattr(oc.logger, "debug", lambda message, *args, **kw: lines.append(message))
    _run(loop, CHUNKS["text"], emit_events=emit_events)
    assert sum("Time To First Token" in str(line) for line in lines) == loop.startswith("sync")
