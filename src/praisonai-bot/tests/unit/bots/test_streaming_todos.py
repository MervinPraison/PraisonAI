import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from praisonaiagents.streaming.events import StreamEvent, StreamEventType
from praisonai_bot.bots._streaming import AppendTodoStreamer, DraftStreamer, StreamingConfig, StreamingMode


def test_show_todos_can_be_disabled_in_yaml_and_python():
    from praisonai_bot.bots._config_schema import StreamingConfigSchema

    data = StreamingConfigSchema(mode="draft", show_todos=False).model_dump()
    assert StreamingConfig.from_dict(data).show_todos is False
    assert StreamingConfig(show_todos=False).show_todos is False

    streamer = DraftStreamer(
        Adapter(), "channel", StreamingConfig(mode=StreamingMode.DRAFT, show_todos=False)
    )
    streamer._message_id = "message"
    asyncio.run(
        streamer.on_event(
            StreamEvent(
                type=StreamEventType.TODO_UPDATED,
                metadata={"todos": [{"task": "hidden", "status": "pending"}]},
            )
        )
    )
    assert not streamer._todo_lines

class Adapter:
    capabilities = {"live_edit": True}


@pytest.mark.asyncio
async def test_append_only_coalesces_and_respects_privacy():
    send = AsyncMock()
    streamer = AppendTodoStreamer(Adapter(), send, StreamingConfig(mode=StreamingMode.PROGRESS, min_interval=0))
    for status in ("pending", "completed"):
        await streamer.on_event(StreamEvent(type=StreamEventType.TODO_UPDATED, metadata={
            "todos": [{"task": "Gather", "status": status}],
        }))
    await streamer.close()
    send.assert_awaited_once_with("✅ Gather")

    for config in (
        StreamingConfig(show_todos=False),
        StreamingConfig(activity_phrases={"default": "Working"}),
    ):
        send.reset_mock()
        streamer = AppendTodoStreamer(Adapter(), send, config)
        await streamer.on_event(StreamEvent(type=StreamEventType.TODO_UPDATED, metadata={
            "todos": [{"task": "private", "status": "pending"}],
        }))
        await streamer.close()
        send.assert_not_awaited()


def test_todo_snapshots_replace_previous_list_and_keep_reply():
    streamer = DraftStreamer(
        Adapter(), "channel", StreamingConfig(mode=StreamingMode.DRAFT)
    )
    streamer._message_id = "message"
    streamer._progressive = False
    asyncio.run(
        streamer.on_event(
            StreamEvent(type=StreamEventType.DELTA_TEXT, content="Answer")
        )
    )
    asyncio.run(
        streamer.on_event(
            StreamEvent(
                type=StreamEventType.TODO_UPDATED,
                metadata={
                    "todos": [
                        {"task": "Gather", "status": "completed"},
                        {"task": "Write", "status": "in_progress"},
                    ]
                },
            )
        )
    )
    assert streamer._render_content() == "✅ Gather\n⏳ Write\n\nAnswer"
    asyncio.run(
        streamer.on_event(
            StreamEvent(type=StreamEventType.TODO_UPDATED, metadata={"todos": []})
        )
    )
    assert streamer._render_content() == "Answer"


def test_privacy_catalogue_does_not_expose_todo_text():
    config = StreamingConfig(
        mode=StreamingMode.PROGRESS, activity_phrases={"default": "Working"}
    )
    streamer = DraftStreamer(Adapter(), "channel", config)
    streamer._message_id = "message"
    streamer._progressive = False
    asyncio.run(
        streamer.on_event(
            StreamEvent(
                type=StreamEventType.TODO_UPDATED,
                metadata={
                    "todos": [
                        {"task": "private task", "status": "pending"},
                    ]
                },
            )
        )
    )
    assert "private task" not in streamer._render_content()


@pytest.mark.asyncio
async def test_todo_change_during_edit_is_delivered():
    adapter = Adapter()
    entered = asyncio.Event()
    release = asyncio.Event()
    sent = []

    async def edit(channel, message, content):
        sent.append(content)
        if len(sent) == 1:
            entered.set()
            await release.wait()

    adapter.edit_message = AsyncMock(side_effect=edit)
    streamer = DraftStreamer(
        adapter, "channel", StreamingConfig(mode=StreamingMode.DRAFT, min_interval=0)
    )
    streamer._message_id = "message"
    await streamer.on_event(
        StreamEvent(
            type=StreamEventType.TODO_UPDATED,
            metadata={
                "todos": [
                    {"task": "Gather", "status": "pending"},
                ]
            },
        )
    )
    await entered.wait()
    await streamer.on_event(
        StreamEvent(
            type=StreamEventType.TODO_UPDATED,
            metadata={
                "todos": [
                    {"task": "Gather", "status": "completed"},
                ]
            },
        )
    )
    release.set()
    await asyncio.wait_for(streamer._update_task, timeout=1)
    await asyncio.wait_for(streamer._update_task, timeout=1)
    assert len(sent) == 2
    assert "✅ Gather" in sent[-1]


@pytest.mark.asyncio
async def test_status_only_channel_receives_todo_update():
    adapter = Adapter()
    adapter.capabilities = {"live_edit": False}
    adapter.platform_capabilities = SimpleNamespace(supports_status_text=True)
    adapter.set_status_text = AsyncMock()
    streamer = DraftStreamer(
        adapter, "channel", StreamingConfig(mode=StreamingMode.AUTO, min_interval=0)
    )
    await streamer.start()
    await streamer.on_event(
        StreamEvent(
            type=StreamEventType.TODO_UPDATED,
            metadata={
                "todos": [
                    {"task": "Gather", "status": "in_progress"},
                ]
            },
        )
    )
    await asyncio.wait_for(streamer._update_task, timeout=1)
    assert "⏳ Gather" in str(adapter.set_status_text.await_args)
