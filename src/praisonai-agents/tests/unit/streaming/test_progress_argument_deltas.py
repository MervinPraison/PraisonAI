"""Argument-only tool-call deltas do not add lines to the progress feed."""

from praisonaiagents.streaming.events import StreamEvent, StreamEventType
from praisonaiagents.streaming.progress import (
    STATE_DONE,
    merge_progress_line,
    render_progress,
)


def _delta(**tool_call):
    return StreamEvent(type=StreamEventType.DELTA_TOOL_CALL, tool_call=tool_call)


def test_argument_chunks_stay_on_the_call_line():
    lines = []
    for tc in (
        {"index": 0, "id": "call_1", "name": "web_search", "arguments": ""},
        {"index": 0, "id": None, "name": None, "arguments": '{"query": '},
        {"index": 0, "id": None, "name": None, "arguments": '"paris"}'},
    ):
        lines = merge_progress_line(lines, _delta(**tc))
    lines = merge_progress_line(
        lines,
        StreamEvent(
            type=StreamEventType.TOOL_CALL_RESULT,
            tool_call={"id": "call_1", "name": "web_search"},
        ),
    )

    assert [(line.id, line.state) for line in lines] == [("call_1", STATE_DONE)]
    assert render_progress(lines) == "✓ web_search"


def test_two_streamed_calls_give_two_lines():
    lines = []
    for tc in (
        {"index": 0, "id": "call_1", "name": "web_search", "arguments": ""},
        {"index": 0, "id": None, "name": None, "arguments": "{}"},
        {"index": 1, "id": "call_2", "name": "read_file", "arguments": ""},
        {"index": 1, "id": None, "name": None, "arguments": "{}"},
    ):
        lines = merge_progress_line(lines, _delta(**tc))

    assert [line.id for line in lines] == ["call_1", "call_2"]
