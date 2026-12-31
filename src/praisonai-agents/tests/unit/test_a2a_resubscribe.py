"""A second client can follow a running A2A task."""
import asyncio

import pytest

pytest.importorskip("litellm")
pytest.importorskip("fastapi")

from praisonaiagents.ui.a2a import A2A  # noqa: E402
from praisonaiagents.ui.a2a.streaming import subscribe_task  # noqa: E402
from praisonaiagents.ui.a2a.types import Message, Role, TaskState, TextPart  # noqa: E402
from praisonaiagents.ui.a2a.wire import A2AWireEncoder  # noqa: E402

from .agent.test_turn_time_limit import _own_home, server  # noqa: E402,F401
from .test_served_conversations import make, rpc, serve  # noqa: E402


def running_task(ui):
    task = ui.task_store.create_task(Message(message_id="m", role=Role.USER, parts=[TextPart(text="hi")]))
    ui.task_store.update_status(task.id, TaskState.WORKING)
    return task


@pytest.mark.parametrize("encoder", [None, A2AWireEncoder(1)])
def test_a_subscriber_sees_the_end_of_the_task(server, encoder):
    from praisonaiagents.ui.a2a.streaming import create_artifact_event

    ui = A2A(agent=make())
    task = running_task(ui)

    async def run():
        async def finish():
            await asyncio.sleep(0.3)
            ui.task_store.add_artifact(task.id, create_artifact_event(task.id, "THE-ANSWER").artifact)
            ui.task_store.update_status(task.id, TaskState.COMPLETED)

        finishing = asyncio.create_task(finish())
        events = [e async for e in subscribe_task(task.id, ui.task_store, encoder)]
        await finishing
        return "".join(events)

    loop = asyncio.new_event_loop()  # asyncio.run would unset the loop of later tests
    try:
        text = loop.run_until_complete(run())
    finally:
        loop.close()
    assert "THE-ANSWER" in text and ("COMPLETED" in text or "completed" in text)


@pytest.mark.parametrize("method", ["SubscribeToTask", "tasks/resubscribe"])
def test_an_unknown_and_an_ended_task_are_errors(server, method):
    ui = A2A(agent=make())
    task = running_task(ui)
    ui.task_store.update_status(task.id, TaskState.COMPLETED)
    with serve(ui) as client:
        assert rpc(client, method, {"id": "nope"}).json()["error"]["code"] == -32001
        assert rpc(client, method, {"id": task.id}).json()["error"]["code"] == -32004


@pytest.mark.parametrize("encoder", [None, A2AWireEncoder(1)])
def test_subscribe_task_evicted_before_first_lookup_ends_cleanly(server, encoder):
    ui = A2A(agent=make())

    async def run():
        return [e async for e in subscribe_task("evicted-task", ui.task_store, encoder)]

    loop = asyncio.new_event_loop()
    try:
        events = loop.run_until_complete(run())
    finally:
        loop.close()
    expected = [d] if (d := (encoder or __import__("praisonaiagents.ui.a2a.streaming", fromlist=["A2AEventEncoder"]).A2AEventEncoder()).encode_done()) else []
    assert events == expected
