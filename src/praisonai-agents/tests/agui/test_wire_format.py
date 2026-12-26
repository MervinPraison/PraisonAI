"""The JSON on the wire, against the AG-UI 1.0 schema (camelCase names, event order)."""

import asyncio
import json

import pytest

from praisonaiagents.streaming.events import StreamEvent, StreamEventEmitter, StreamEventType
from praisonaiagents.ui.agui import AGUI
from praisonaiagents.ui.agui.conversion import agui_messages_to_praisonai, extract_user_input
from praisonaiagents.ui.agui.encoder import EventEncoder
from praisonaiagents.ui.agui.types import RunAgentInput

T = StreamEventType
# What the official JavaScript client (@ag-ui/client 1.0) posts.
RUN_INPUT = {
    "threadId": "t1",
    "runId": "r1",
    "protocolVersion": "1.0",
    "state": {},
    "messages": [{"id": "m1", "role": "user", "content": "hi"}],
    "tools": [],
    "context": [],
    "forwardedProps": {},
}


def _call(event_type, call_id="c1", **extra):
    tool_call = {"id": call_id, "name": "weather", "arguments": {"a": 1}, **extra}
    return StreamEvent(type=event_type, tool_call=tool_call)


def _run(events, answer="done", body=RUN_INPUT, error=None):
    """Run a scripted agent and return the decoded events."""

    class Agent:
        name = "a"
        role = "r"

        def __init__(self):
            self.stream_emitter = StreamEventEmitter()

        async def achat(self, prompt, stream=True):
            for event in events:
                self.stream_emitter.emit(event)
            if error:
                raise error
            return answer

    async def collect():
        encoder = EventEncoder()
        run_input = RunAgentInput.model_validate(body)
        return [encoder.encode(e) async for e in AGUI(agent=Agent())._run_agent(run_input)]

    return [json.loads(line[len("data: "):]) for line in asyncio.run(collect())]


def _types(events):
    return [e["type"] for e in events]


def _one_tool_round(call_id="c1"):
    # The engine's own order: start, result, end.
    return [
        _call(T.TOOL_CALL_START, call_id),
        _call(T.TOOL_CALL_RESULT, call_id, result="sun"),
        _call(T.TOOL_CALL_END, call_id, result="sun"),
    ]


def test_events_use_camel_case_names():
    events = _run(_one_tool_round() + [StreamEvent(type=T.DELTA_TEXT, content="Sunny.")])
    assert events[0] == {"type": "RUN_STARTED", "threadId": "t1", "runId": "r1"}
    start = next(e for e in events if e["type"] == "TOOL_CALL_START")
    assert (start["toolCallId"], start["toolCallName"]) == ("c1", "weather")
    assert start["parentMessageId"]
    assert not [key for e in events for key in e if "_" in key]


def test_python_names_are_still_accepted():
    old = RunAgentInput.model_validate(
        {"thread_id": "t1", "messages": [{"role": "tool", "content": "x", "tool_call_id": "c"}]}
    )
    assert (old.thread_id, old.messages[0].tool_call_id) == ("t1", "c")


def test_tool_call_end_is_sent_once():
    events = _run(_one_tool_round())
    assert _types(events)[1:5] == [
        "TOOL_CALL_START", "TOOL_CALL_ARGS", "TOOL_CALL_END", "TOOL_CALL_RESULT",
    ]
    assert _types(events).count("TOOL_CALL_END") == 1


def test_every_message_of_a_run_has_its_own_id():
    events = _run(
        [StreamEvent(type=T.DELTA_TEXT, content="Let me look.")]
        + _one_tool_round("c1") + _one_tool_round("c2")
        + [StreamEvent(type=T.DELTA_TEXT, content="Sunny.")]
    )
    texts = [e["messageId"] for e in events if e["type"] == "TEXT_MESSAGE_START"]
    parents = [e["parentMessageId"] for e in events if e["type"] == "TOOL_CALL_START"]
    results = [e["messageId"] for e in events if e["type"] == "TOOL_CALL_RESULT"]
    # The first call belongs to the text before it, the second is a new turn.
    assert parents[0] == texts[0] and parents[1] not in texts
    assert len({*texts, *parents, *results}) == 5


def test_parallel_streamed_calls_share_one_assistant_message():
    deltas = [
        StreamEvent(type=T.DELTA_TOOL_CALL, tool_call={"index": i, "id": c, "name": "w", "arguments": "{}"})
        for i, c in enumerate(("c1", "c2"))
    ]
    events = _run(deltas + _one_tool_round("c1") + _one_tool_round("c2"))
    parents = {e["parentMessageId"] for e in events if e["type"] == "TOOL_CALL_START"}
    assert len(parents) == 1


def test_a_streamed_call_that_never_ran_is_closed_before_the_run_ends():
    events = _run([StreamEvent(
        type=T.DELTA_TOOL_CALL, tool_call={"index": 0, "id": "c1", "name": "w", "arguments": "{}"},
    )])
    assert _types(events)[-5:] == [
        "TOOL_CALL_END", "TEXT_MESSAGE_START", "TEXT_MESSAGE_CONTENT", "TEXT_MESSAGE_END", "RUN_FINISHED",
    ]


def _delta(call_id):
    tool_call = {"index": 0, "id": call_id, "name": "w", "arguments": "{}"}
    return StreamEvent(type=T.DELTA_TOOL_CALL, tool_call=tool_call)


def test_a_call_streamed_without_an_id_is_opened_by_its_execution():
    calls = [e for e in _run([_delta(None)] + _one_tool_round()) if "toolCallId" in e]
    assert _types(calls) == ["TOOL_CALL_START", "TOOL_CALL_ARGS", "TOOL_CALL_END", "TOOL_CALL_RESULT"]
    assert {e["toolCallId"] for e in calls} == {"c1"}


@pytest.mark.parametrize("second_id", ["c1", None])
def test_a_second_turn_with_the_same_id_or_index_is_a_new_call(second_id):
    one_round = ["TOOL_CALL_START", "TOOL_CALL_ARGS", "TOOL_CALL_END", "TOOL_CALL_RESULT"]
    events = _run([_delta("c1")] + _one_tool_round() + [_delta(second_id)] + _one_tool_round())
    calls = [e for e in events if "toolCallId" in e]
    assert _types(calls) == one_round * 2
    # A client puts a call with a known id on the message that first had it.
    ids = [e["toolCallId"] for e in calls]
    assert ids[:4] == ["c1"] * 4 and len(set(ids[4:])) == 1 and ids[4] != "c1"


def test_a_call_id_of_an_earlier_run_is_not_sent_again():
    history = [
        {"id": "m2", "role": "assistant", "toolCalls": [
            {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
        {"id": "m3", "role": "tool", "toolCallId": "c1", "content": "ok"},
        *RUN_INPUT["messages"],
    ]
    events = _run([_delta("c1")] + _one_tool_round(), body={**RUN_INPUT, "messages": history})
    ids = {e["toolCallId"] for e in events if "toolCallId" in e}
    assert len(ids) == 1 and "c1" not in ids


@pytest.mark.parametrize("error", [None, RuntimeError("boom")])
def test_nothing_follows_run_error(error):
    events = _run([
        StreamEvent(type=T.ERROR, error="boom"),
        StreamEvent(type=T.DELTA_TEXT, content="late"),
    ], error=error)
    assert _types(events) == ["RUN_STARTED", "RUN_ERROR"]


@pytest.mark.parametrize("events, error", [
    ([], RuntimeError("boom")),
    ([StreamEvent(type=T.ERROR, error="boom")], None),
])
def test_the_cause_of_a_failed_run_stays_in_the_log(caplog, events, error):
    sent = _run(events, error=error)
    assert sent[-1]["message"] == "The agent could not finish this run."
    assert "boom" not in json.dumps(sent)
    assert "boom" in caplog.text


def test_a_retry_event_leaves_out_the_text_of_the_error():
    retry = StreamEvent(type=T.RETRY, error="boom", metadata={"attempt": 1, "delay": 2, "reason": "boom"})
    sent = next(e for e in _run([retry]) if e["type"] == "CUSTOM")
    assert sent["value"] == {"message": "", "metadata": {"attempt": 1, "delay": 2}}


def test_content_parts_and_the_other_message_roles_are_accepted():
    run_input = RunAgentInput.model_validate({**RUN_INPUT, "messages": [
        {"id": "1", "role": "developer", "content": "be kind"},
        {"id": "2", "role": "reasoning", "content": "hm"},
        {"id": "3", "role": "activity", "activityType": "PLAN", "content": {"step": 1}},
        {"id": "4", "role": "assistant", "toolCalls": [
            {"id": "c", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
        {"id": "5", "role": "tool", "toolCallId": "c", "content": "ok"},
        {"id": "6", "role": "user", "content": [
            {"type": "text", "text": "What is "},
            {"type": "text", "text": "this?"},
            {"type": "image", "source": {"type": "url", "value": "https://example.com/a.png"}},
            {"type": "document", "source": {"type": "data", "value": "QUJD", "mimeType": "application/pdf"}},
        ]},
    ]})
    text = "What is this? [image: https://example.com/a.png] [document: application/pdf]"
    assert extract_user_input(run_input.messages) == text
    converted = agui_messages_to_praisonai(run_input.messages)
    assert [m["role"] for m in converted] == ["assistant", "tool", "user"]
    assert converted[0]["tool_calls"][0]["id"] == converted[1]["tool_call_id"] == "c"


@pytest.mark.parametrize("state", [[1, 2], "text", 3])
def test_any_json_state_is_accepted(state):
    assert _types(_run([], body={**RUN_INPUT, "state": state}))[-1] == "RUN_FINISHED"
