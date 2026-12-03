import asyncio
import contextvars
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from praisonaiagents.streaming.events import StreamEvent, StreamEventType
from praisonai_bot.bots._streaming import DraftStreamer, StreamingConfig, StreamingMode


def todo_event(task=None, status="pending", tool_name="todo_add"):
    todos = [] if task is None else [{"id": 1, "task": task, "status": status}]
    return StreamEvent(
        type=StreamEventType.TODO_UPDATED,
        tool_call={"name": tool_name},
        metadata={"todos": todos},
    )


@pytest.mark.asyncio
async def test_todo_snapshots_replace_previous_list_and_keep_reply():
    adapter = SimpleNamespace(capabilities={"live_edit": True, "text_limit": 40})
    streamer = DraftStreamer(
        adapter, "channel", StreamingConfig(StreamingMode.DRAFT, show_todos=True)
    )
    streamer._message_id = "message"
    streamer._progressive = False

    await streamer.on_event(StreamEvent(type=StreamEventType.DELTA_TEXT, content="Answer"))
    await streamer.on_event(todo_event("Gather", "completed"))
    assert streamer._render_content() == "✅ Gather\n\nAnswer"
    await streamer.on_event(todo_event("New status " * 100))
    assert streamer._render_content().endswith("\n\nAnswer")
    assert len(streamer._render_content()) <= 40
    await streamer.on_event(todo_event())
    assert streamer._render_content() == "Answer"


@pytest.mark.asyncio
@pytest.mark.parametrize("options", [{}, {"show_todos": True, "activity_phrases": {"default": "Working"}}])
async def test_todo_labels_require_opt_in_and_respect_curated_activities(options):
    config = StreamingConfig(StreamingMode.PROGRESS, 0.7, **options)
    streamer = DraftStreamer(SimpleNamespace(capabilities={"live_edit": True}), "channel", config)
    streamer._message_id = "message"
    await streamer.on_event(todo_event("private task"))
    assert "private task" not in streamer._render_content()
    assert config.min_interval == 0.7
    assert streamer._update_task is None


@pytest.mark.asyncio
@pytest.mark.parametrize("first_edit_fails", [False, True])
async def test_todo_change_during_edit_is_delivered(first_edit_fails):
    entered = asyncio.Event()
    release = asyncio.Event()
    sent = []

    async def edit(channel, message, content):
        sent.append(content)
        if len(sent) == 1:
            entered.set()
            await release.wait()
            if first_edit_fails:
                raise RuntimeError("temporary adapter error")

    adapter = SimpleNamespace(capabilities={"live_edit": True}, edit_message=edit)
    streamer = DraftStreamer(
        adapter, "channel", StreamingConfig(StreamingMode.DRAFT, 0, show_todos=True)
    )
    streamer._message_id = "message"
    await streamer.on_event(todo_event("Gather"))
    await asyncio.wait_for(entered.wait(), timeout=1)
    await streamer.on_event(todo_event("Gather", "completed"))
    release.set()
    await asyncio.wait_for(streamer._update_task, timeout=1)
    await asyncio.wait_for(streamer._update_task, timeout=1)
    await streamer.on_event(todo_event("Gather", "completed"))
    assert len(sent) == 2
    assert "✅ Gather" in sent[-1]
    await streamer.finalize("Final answer")
    assert sent[-1] == "Final answer"


@pytest.mark.asyncio
async def test_status_only_channel_receives_todo_update():
    adapter = SimpleNamespace(
        capabilities={"live_edit": False},
        platform_capabilities=SimpleNamespace(supports_status_text=True),
        set_status_text=AsyncMock(),
    )
    streamer = DraftStreamer(
        adapter, "channel", StreamingConfig(StreamingMode.AUTO, 0, show_todos=True)
    )
    await streamer.start()
    await streamer.on_event(todo_event("Gather", "in_progress"))
    await asyncio.wait_for(streamer._update_task, timeout=1)
    assert "⏳ Gather" in str(adapter.set_status_text.await_args)


@pytest.mark.asyncio
@pytest.mark.parametrize("stopped", ["inactive", "finalized", "off"])
async def test_pending_todos_do_not_reschedule_after_stream_stops(stopped):
    adapter = SimpleNamespace(capabilities={"live_edit": True}, edit_message=AsyncMock())
    config = StreamingConfig(StreamingMode.DRAFT, 0, show_todos=True)
    streamer = DraftStreamer(adapter, "channel", config)
    streamer._message_id = "message"
    await streamer.on_event(todo_event("Gather"))
    scheduled = streamer._update_task
    if stopped == "inactive":
        streamer._message_id = None
    elif stopped == "finalized":
        streamer._is_finalized = True
    else:
        config.mode = StreamingMode.OFF

    await asyncio.wait_for(scheduled, timeout=1)
    assert streamer._update_task is scheduled
    adapter.edit_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_bot_session_renders_todo_from_native_tool_worker(tmp_path, monkeypatch):
    import json

    from praisonaiagents import Agent
    from praisonaiagents.tools.todo_tools import TodoTools
    from praisonai_bot.bots._session import BotSessionManager

    monkeypatch.setenv("PRAISONAI_AUTO_APPROVE", "true")
    todos = TodoTools(workspace=SimpleNamespace(root=tmp_path))
    assert json.loads(todos.todo_add("Previous task"))["success"]
    agent = Agent(name="Todo bot", tools=[todos.todo_add, todos.todo_update], llm="gpt-4o-mini")
    draft_edited = asyncio.Event()
    edits = []

    async def edit(channel_id, message_id, text):
        edits.append(text)
        draft_edited.set()

    first_task_id = None

    def tool_result(result):
        # The native executor can append loop-guard advisory text after the JSON.
        return json.JSONDecoder().raw_decode(result)[0]

    async def start_agent(prompt, **kwargs):
        nonlocal first_task_id
        first_turn = first_task_id is None
        if not first_turn:
            result = await agent.execute_tool_async("todo_update", {
                "todo_id": first_task_id, "status": "in_progress", "task": "Other turn's task",
            })
            assert tool_result(result)["success"]
        result = await agent.execute_tool_async("todo_add", {"task": prompt})
        added = tool_result(result)
        assert added["success"]
        if first_task_id is None:
            first_task_id = added["todo"]["id"]
        await asyncio.wait_for(draft_edited.wait(), timeout=1)
        if first_turn:
            # This tool shares the Agent and todo store but runs outside the bot turn.
            competing_edit = contextvars.Context().run(
                asyncio.create_task,
                agent.execute_tool_async("todo_update", {
                    "todo_id": first_task_id, "task": "Other worker's label",
                }),
            )
            assert tool_result(await competing_edit)["success"]
            draft_edited.clear()
            result = await agent.execute_tool_async("todo_update", {
                "todo_id": added["todo"]["id"], "status": "completed",
            })
            assert tool_result(result)["success"]
            await asyncio.wait_for(draft_edited.wait(), timeout=1)
            draft_edited.clear()
            result = await agent.execute_tool_async("todo_update", {
                "todo_id": first_task_id, "task": "Verify inventory totals",
            })
            assert tool_result(result)["success"]
            await asyncio.wait_for(draft_edited.wait(), timeout=1)
        return "Answer"

    monkeypatch.setattr(agent, "astart", start_agent)
    adapter = SimpleNamespace(
        capabilities={"live_edit": True},
        send_message=AsyncMock(return_value=SimpleNamespace(message_id="message")),
        edit_message=edit,
    )
    manager = BotSessionManager(platform="telegram")
    for user_id, task in [("first-user", "Check inventory"), ("second-user", "Schedule delivery")]:
        streamer = DraftStreamer(adapter, "channel", StreamingConfig(StreamingMode.DRAFT, 0, show_todos=True))
        await streamer.start()
        reply = await manager.chat(agent, user_id, task, stream_callback=streamer.on_event)
        await streamer.finalize(reply)
        expected_edits = [f"◻️ {task}\n\n🤔 Thinking..."]
        if user_id == "first-user":
            expected_edits.extend([
                f"✅ {task}\n\n🤔 Thinking...",
                "✅ Verify inventory totals\n\n🤔 Thinking...",
            ])
        assert edits == [*expected_edits, "Answer"]
        edits.clear()
        draft_edited.clear()
