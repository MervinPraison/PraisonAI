"""Argument-only tool-call deltas keep the running tool's progress line."""

from praisonaiagents.streaming.events import StreamEvent, StreamEventType

from praisonai_bot.bots._streaming import DraftStreamer, StreamingConfig, StreamingMode


def _streamer() -> DraftStreamer:
    class _Adapter:
        def __init__(self):
            self.capabilities = {"live_edit": True}

    s = DraftStreamer(
        _Adapter(),
        "chan",
        StreamingConfig(mode=StreamingMode.PROGRESS),
        platform="telegram",
    )
    s._message_id = "m1"
    return s


async def test_argument_chunks_keep_the_tool_name():
    s = _streamer()
    for tc in (
        {"index": 0, "id": "call_1", "name": "web_search", "arguments": ""},
        {"index": 0, "id": None, "name": None, "arguments": '{"query": '},
        {"index": 0, "id": None, "name": None, "arguments": '"paris"}'},
    ):
        await s.on_event(
            StreamEvent(type=StreamEventType.DELTA_TOOL_CALL, tool_call=tc)
        )

    assert s._current_tool == "web_search"
    assert s._render_content() == s._activity_line("web_search")


async def test_next_named_call_replaces_the_line():
    s = _streamer()
    for tc in (
        {"index": 0, "id": "call_1", "name": "web_search", "arguments": "{}"},
        {"index": 1, "id": "call_2", "name": "read_file", "arguments": ""},
        {"index": 1, "id": None, "name": None, "arguments": "{}"},
    ):
        await s.on_event(
            StreamEvent(type=StreamEventType.DELTA_TOOL_CALL, tool_call=tc)
        )

    assert s._render_content() == s._activity_line("read_file")
