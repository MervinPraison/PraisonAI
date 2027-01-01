"""tasks/cancel must stop background work and stay final (issue #5990)."""

import asyncio
import threading
from contextlib import asynccontextmanager

import pytest

from praisonaiagents.ui.a2a.task_store import TaskStore
from praisonaiagents.ui.a2a.types import Message, Role, TextPart, TaskState


def _msg():
    return Message(message_id="m1", role=Role.USER, parts=[TextPart(text="hi")])


def test_terminal_states_are_final():
    store = TaskStore()
    t = store.create_task(_msg())
    store.update_status(t.id, TaskState.WORKING)
    store.cancel_task(t.id)
    store.update_status(t.id, TaskState.COMPLETED)
    assert store.get_task(t.id).status.state == TaskState.CANCELLED

    t2 = store.create_task(_msg())
    store.update_status(t2.id, TaskState.COMPLETED)
    store.cancel_task(t2.id)
    assert store.get_task(t2.id).status.state == TaskState.COMPLETED


def test_store_evicts_oldest_terminal_tasks(monkeypatch):
    from praisonaiagents.ui.a2a import task_store as ts
    monkeypatch.setattr(ts, "_MAX_TASKS", 3)
    store = TaskStore()
    done = store.create_task(_msg())
    store.update_status(done.id, TaskState.COMPLETED)
    live = [store.create_task(_msg()) for _ in range(3)]
    assert store.get_task(done.id) is None
    assert all(store.get_task(t.id) for t in live)


@pytest.mark.asyncio
async def test_cancel_stops_background_task_and_is_not_overwritten():
    from praisonaiagents import Agent
    from praisonaiagents.ui.a2a import A2A

    release = threading.Event()
    agent = Agent(name="Cancel Test", role="Tester", goal="Test")
    agent.chat = lambda _text: (release.wait(5), "late result")[1]
    a2a = A2A(agent=agent, url="http://localhost:8000/a2a")

    resp = await a2a._handle_message_send("1", {
        "message": {"messageId": "m1", "role": "user", "parts": [{"text": "Hi"}]},
        "configuration": {"returnImmediately": True},
    })
    import json
    task_id = json.loads(resp.body)["result"]["id"]
    await asyncio.sleep(0.05)
    running = a2a._running[task_id]

    a2a._handle_tasks_cancel("2", {"id": task_id})
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await running

    task = a2a.task_store.get_task(task_id)
    assert task.status.state == TaskState.CANCELLED
    assert not task.artifacts
    assert task_id not in a2a._running


def test_store_evicts_when_tasks_finish(monkeypatch):
    from praisonaiagents.ui.a2a import task_store as ts
    monkeypatch.setattr(ts, "_MAX_TASKS", 2)
    store = TaskStore()
    live = [store.create_task(_msg()) for _ in range(4)]
    for t in live:
        store.update_status(t.id, TaskState.COMPLETED)
    assert len(store.list_tasks()) == 2
    # The task that just finished is kept for the caller's response.
    assert store.get_task(live[-1].id) is not None


async def _send(a2a, mode, prompt):
    params = {
        "message": {"messageId": prompt, "contextId": "same", "role": "user", "parts": [{"text": prompt}]},
        "configuration": {"returnImmediately": mode == "background"},
    }
    if mode == "stream":
        response = await a2a._handle_message_stream(prompt, params)
        return "".join([event async for event in response.body_iterator])
    return (await a2a._handle_message_send(prompt, params)).body.decode()


@asynccontextmanager
async def _queued_turn(mode):
    from praisonaiagents.ui.a2a import A2A

    lock = threading.Lock()
    waiting, finished = threading.Event(), threading.Event()

    class WatchedLock:
        def __enter__(self):
            waiting.set()
            lock.acquire()

        def __exit__(self, *args):
            lock.release()
            finished.set()

    class Recorder:
        def __init__(self):
            self._turn_lock = WatchedLock()
            self.calls = []

        def chat(self, prompt):
            self.calls.append(prompt)
            return prompt

    a2a = A2A(agent=Recorder())
    with lock:
        request = asyncio.create_task(_send(a2a, mode, "queued"))
        assert await asyncio.to_thread(waiting.wait, 5)
        (task,) = a2a.task_store.list_tasks()
        assert task.status.state == TaskState.WORKING
        yield a2a, task, request
    assert await asyncio.to_thread(finished.wait, 5)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["send", "background", "stream"])
async def test_cancel_queued_turn_skips_chat(mode):
    import json

    async with _queued_turn(mode) as (a2a, task, request):
        reply = a2a._handle_tasks_cancel("cancel", {"id": task.id})
        assert json.loads(reply.body)["result"]["status"]["state"] == "cancelled"

    response = await request
    if mode != "background":
        assert '"cancelled"' in response and '"completed"' not in response
    assert a2a.agent.calls == []
    cancelled = a2a.task_store.get_task(task.id)
    assert cancelled.status.state == TaskState.CANCELLED
    assert not cancelled.artifacts and len(cancelled.history) == 1
    assert '"completed"' in await _send(a2a, "send", "next")
    assert a2a.agent.calls == ["next"]


@pytest.mark.asyncio
async def test_queued_turn_runs_when_not_cancelled():
    async with _queued_turn("send") as (a2a, task, request):
        assert a2a.agent.calls == []

    assert '"completed"' in await request
    assert a2a.task_store.get_task(task.id).status.state == TaskState.COMPLETED
    assert a2a.agent.calls == ["queued"]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["background", "stream"])
async def test_evicted_cancelled_turn_skips_chat(mode, monkeypatch):
    from praisonaiagents.ui.a2a import task_store

    monkeypatch.setattr(task_store, "_MAX_TASKS", 1)
    async with _queued_turn(mode) as (a2a, task, request):
        a2a._handle_tasks_cancel("cancel", {"id": task.id})
        await request
        a2a.task_store.create_task(_msg())
        assert a2a.task_store.get_task(task.id) is None

    assert a2a.agent.calls == []


@pytest.mark.asyncio
async def test_cancel_during_sync_send_discards_late_result():
    import json
    from praisonaiagents import Agent
    from praisonaiagents.ui.a2a import A2A

    started, release = threading.Event(), threading.Event()
    agent = Agent(name="Cancel Test", role="Tester", goal="Test")
    agent.chat = lambda _text: (started.set(), release.wait(5), "late result")[2]
    a2a = A2A(agent=agent, url="http://localhost:8000/a2a")

    send = asyncio.create_task(a2a._handle_message_send("1", {
        "message": {"messageId": "m1", "role": "user", "parts": [{"text": "Hi"}]},
    }))
    await asyncio.to_thread(started.wait, 5)
    task_id = a2a.task_store.list_tasks()[0].id
    a2a._handle_tasks_cancel("2", {"id": task_id})
    release.set()
    result = json.loads((await send).body)["result"]

    task = a2a.task_store.get_task(task_id)
    assert result["status"]["state"] == TaskState.CANCELLED.value
    assert task.status.state == TaskState.CANCELLED
    assert not task.artifacts
    assert all(m.role == Role.USER for m in task.history or [])


@pytest.mark.asyncio
async def test_cancelled_sync_send_survives_eviction(monkeypatch):
    import json
    from praisonaiagents import Agent
    from praisonaiagents.ui.a2a import A2A
    from praisonaiagents.ui.a2a import task_store as ts

    monkeypatch.setattr(ts, "_MAX_TASKS", 2)
    started, release = threading.Event(), threading.Event()
    agent = Agent(name="Cancel Test", role="Tester", goal="Test")
    agent.chat = lambda _text: (started.set(), release.wait(5), "late result")[2]
    a2a = A2A(agent=agent, url="http://localhost:8000/a2a")

    send = asyncio.create_task(a2a._handle_message_send("1", {
        "message": {"messageId": "m1", "role": "user", "parts": [{"text": "Hi"}]},
    }))
    await asyncio.to_thread(started.wait, 5)
    task_id = a2a.task_store.list_tasks()[0].id
    a2a._handle_tasks_cancel("2", {"id": task_id})
    # Other tasks finish and push the store over the cap while we wait.
    for _ in range(3):
        other = a2a.task_store.create_task(_msg())
        a2a.task_store.update_status(other.id, TaskState.COMPLETED)
    assert a2a.task_store.get_task(task_id) is not None
    release.set()
    result = json.loads((await send).body)["result"]

    assert result["id"] == task_id
    assert result["status"]["state"] == TaskState.CANCELLED.value
    assert task_id not in a2a.task_store._pinned
