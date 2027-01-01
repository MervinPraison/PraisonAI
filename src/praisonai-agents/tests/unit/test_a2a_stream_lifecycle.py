"""Tests for A2A message/stream lifecycle (issue #6151)."""
import asyncio
import threading
import time

import pytest

from praisonaiagents.ui.a2a.streaming import stream_agent_response
from praisonaiagents.ui.a2a.task_store import TaskStore
from praisonaiagents.ui.a2a.types import Message, Role, TaskState, TextPart


@pytest.fixture(autouse=True)
def _restore_event_loop():
    # asyncio.run() leaves no current loop; later tests using
    # get_event_loop() would break.
    yield
    asyncio.set_event_loop(asyncio.new_event_loop())


def _new_task(store):
    msg = Message(message_id="m1", role=Role.USER, parts=[TextPart(text="hi")])
    return store.create_task(msg)


async def _consume(agen):
    return [e async for e in agen]


class _Slow:
    def chat(self, x):
        time.sleep(0.5)
        return "done"


class _Team:
    def start(self, x):
        return f"team:{x}"


class _Boom:
    def chat(self, x):
        raise ValueError("kaboom")


def test_stream_does_not_block_event_loop():
    """Both agents run at the same time, and the loop goes on while they do."""
    together, looped = threading.Barrier(2), threading.Event()

    class _Waits:
        def chat(self, x):
            together.wait(30)
            return "the loop went on" if looped.wait(30) else "the loop was blocked"

    async def main():
        streams = [asyncio.create_task(_consume(stream_agent_response(_Waits(), "hi", name))) for name in "ab"]
        await asyncio.sleep(0.02)
        looped.set()
        return await asyncio.gather(*streams)

    for events in asyncio.run(main()):
        assert any("the loop went on" in e for e in events), events


def test_stream_updates_task_store_and_supports_team():
    store = TaskStore()
    task = _new_task(store)
    running = {}
    events = asyncio.run(_consume(stream_agent_response(
        _Team(), "x", task.id, task_store=store, running=running)))
    assert any("team:x" in e for e in events)
    assert any('"completed"' in e for e in events)
    t = store.get_task(task.id)
    assert t.status.state == TaskState.COMPLETED
    assert t.artifacts and running == {}
    assert task.id not in store._pinned


def test_stream_failure_keeps_the_cause_in_the_log(caplog):
    store = TaskStore()
    task = _new_task(store)
    events = asyncio.run(_consume(stream_agent_response(
        _Boom(), "x", task.id, task_store=store)))
    final = [e for e in events if '"failed"' in e]
    assert final and "could not finish this task" in final[0]
    status = store.get_task(task.id).status
    assert status.state == TaskState.FAILED
    assert "kaboom" not in "".join(events) + str(status)
    assert "kaboom" in caplog.text


def test_stream_cancel_via_running_handle():
    store = TaskStore()
    task = _new_task(store)
    running = {}

    async def main():
        consumer = asyncio.create_task(_consume(stream_agent_response(
            _Slow(), "x", task.id, task_store=store, running=running)))
        while task.id not in running:
            await asyncio.sleep(0.01)
        # Mirrors tasks/cancel: mark cancelled, then cancel the handle
        store.cancel_task(task.id)
        running[task.id].cancel()
        return await consumer

    events = asyncio.run(main())
    assert any('"canceled"' in e or '"cancelled"' in e for e in events)
    assert store.get_task(task.id).status.state == TaskState.CANCELLED
    assert running == {}


def test_cancel_after_call_finishes_before_stream_resumes():
    store = TaskStore()
    task = _new_task(store)

    def cancel(future):
        store.cancel_task(task.id)
        future.cancel()

    class CancelOnDone(dict):
        def __setitem__(self, task_id, future):
            super().__setitem__(task_id, future)
            future.add_done_callback(cancel)

    events = asyncio.run(_consume(stream_agent_response(
        _Team(), "x", task.id, task_store=store, running=CancelOnDone())))
    assert any('"cancelled"' in event for event in events)
    assert not any('"completed"' in event or "task.artifact" in event for event in events)


class _Counting:
    calls = 0

    def chat(self, x):
        _Counting.calls += 1
        return "ran"


def test_cancel_before_call_registered_skips_agent():
    store = TaskStore()
    task = _new_task(store)
    running = {}

    async def main():
        agen = stream_agent_response(
            _Counting(), "x", task.id, task_store=store, running=running)
        first = await agen.__anext__()
        assert '"working"' in first
        # tasks/cancel arrives before the call is registered
        store.cancel_task(task.id)
        return [first] + [e async for e in agen]

    events = asyncio.run(main())
    assert _Counting.calls == 0
    assert not any('"completed"' in e for e in events)
    assert store.get_task(task.id).status.state == TaskState.CANCELLED
    assert running == {} and task.id not in store._pinned


def test_early_close_leaves_terminal_state_and_unpins():
    store = TaskStore()
    task = _new_task(store)

    async def main():
        agen = stream_agent_response(_Team(), "x", task.id, task_store=store)
        await agen.__anext__()
        await agen.aclose()

    asyncio.run(main())
    assert store.get_task(task.id).status.state == TaskState.CANCELLED
    assert task.id not in store._pinned
