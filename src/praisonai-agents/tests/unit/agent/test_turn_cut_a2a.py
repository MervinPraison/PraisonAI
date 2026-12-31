"""The A2A server marks a turn that a limit or a cancel cut as failed on every model route.

LiteLLM replies to such a turn with a notice, where the OpenAI-native route raises.
Uses the local server of ``test_turn_time_limit``; nothing leaves the machine.
"""
import asyncio
import json

import pytest

pytest.importorskip("litellm")
pytest.importorskip("fastapi")

from praisonaiagents.ui.a2a import A2A  # noqa: E402

from .test_turn_time_limit import LIMIT, ROUTES, _own_home, make, server  # noqa: E402,F401

NOTICE = "Task interrupted: timeout"


async def _ask(a2a, way):
    """Send one message; return the task as it ended and all that the client was sent."""
    params = {"message": {"messageId": "m", "role": "user", "parts": [{"text": "go"}]}}
    if way == "stream":
        response = await a2a._handle_message_stream("1", params)
        sent = "".join([event async for event in response.body_iterator])
    else:
        params["configuration"] = {"returnImmediately": way == "background"}
        response = await a2a._handle_message_send("1", params)
        sent = response.body.decode()
        task_id = json.loads(sent)["result"]["id"]
        if task_id in a2a._running:
            await a2a._running[task_id]
    return a2a.task_store.list_tasks()[-1], sent


@pytest.mark.parametrize("way", ["send", "background", "stream"])
@pytest.mark.parametrize("route", ROUTES)
def test_a_turn_out_of_time_is_a_failed_task(server, route, way):
    agent = make(server, route)
    a2a = A2A(agent=agent)
    server.mode, agent.max_execution_time = "silent", LIMIT
    task, sent = asyncio.run(_ask(a2a, way))
    assert task.status.state.value == "failed"
    assert not task.artifacts and len(task.history) == 1  # only the question
    assert '"completed"' not in sent

    server.mode, agent.max_execution_time = "ok", None
    task, _ = asyncio.run(_ask(a2a, way))
    assert task.status.state.value == "completed"
    assert task.artifacts[0].parts[0].text == "late"


@pytest.mark.parametrize("way", ["send", "background", "stream"])
def test_an_answer_that_reads_like_the_notice_is_an_answer(server, monkeypatch, way):
    agent = make(server, "litellm")
    monkeypatch.setattr(type(agent.llm_instance), "get_response", lambda self, **kwargs: NOTICE)
    agent.max_execution_time = 60
    task, _ = asyncio.run(_ask(A2A(agent=agent), way))
    assert task.status.state.value == "completed"
    assert task.artifacts[0].parts[0].text == NOTICE
