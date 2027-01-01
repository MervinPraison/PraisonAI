"""The JSON of A2A 1.0 (JSON-RPC binding), and that the earlier format still answers."""

import json
from unittest.mock import MagicMock

import pytest

pytest.importorskip("fastapi")


def _app(answer="Hi there", **kwargs):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from praisonaiagents.ui.a2a import A2A

    agent = MagicMock(spec=["chat"])
    agent.configure_mock(name="Helper", role="Assistant", goal="Help", instructions=None, tools=None, chat_history=None)
    agent.chat = MagicMock(side_effect=answer if isinstance(answer, Exception) else None, return_value=answer)
    a2a = A2A(agent=agent, url="http://example.com/a2a", **kwargs)
    app = FastAPI()
    app.include_router(a2a.get_router())
    return TestClient(app), a2a


def _call(client, method, params=None, headers=None):
    response = client.post("/a2a", headers={"A2A-Version": "1.0", **(headers or {})}, json={
        "jsonrpc": "2.0", "id": 1, "method": method, **({} if params is None else {"params": params}),
    })
    assert response.status_code == 200
    return response


# SendMessageRequest as in section 6 of the specification.
SEND = {"message": {"role": "ROLE_USER", "parts": [{"text": "What is the weather today?"}], "messageId": "msg-uuid"}}


def test_agent_card_has_the_required_1_0_fields():
    client, _ = _app(auth_token="secret")
    card = client.get("/.well-known/agent-card.json").json()
    assert card["supportedInterfaces"] == [
        {"url": "http://example.com/a2a", "protocolBinding": "JSONRPC", "protocolVersion": "1.0"},
    ]
    for field in ("name", "description", "version", "capabilities"):
        assert card[field]
    assert card["defaultInputModes"] == card["defaultOutputModes"] == ["text/plain"]
    assert all(card["skills"][0][field] for field in ("id", "name", "description", "tags"))
    assert card["provider"]["organization"] and card["provider"]["url"]
    assert card["securitySchemes"]["bearer"]["httpAuthSecurityScheme"]["scheme"] == "bearer"
    assert card["securityRequirements"] == [{"schemes": {"bearer": {"list": []}}}]
    # The earlier path and fields stay.
    assert client.get("/.well-known/agent.json").json() == card
    assert card["url"] == "http://example.com/a2a" and card["security"] == [{"bearer": []}]


def test_send_message_and_get_task():
    client, _ = _app()
    task = _call(client, "SendMessage", SEND).json()["result"]["task"]
    assert task["contextId"]
    assert task["status"]["state"] == "TASK_STATE_COMPLETED"
    assert task["status"]["timestamp"].endswith("Z")
    assert task["artifacts"][0]["parts"] == [{"text": "Hi there"}]
    assert [m["role"] for m in task["history"]] == ["ROLE_USER", "ROLE_AGENT"]
    assert all(m["contextId"] == task["contextId"] for m in task["history"])

    assert _call(client, "GetTask", {"id": task["id"]}).json()["result"] == task
    last = _call(client, "GetTask", {"id": task["id"], "historyLength": 1}).json()["result"]
    assert [m["role"] for m in last["history"]] == ["ROLE_AGENT"]
    assert "history" not in _call(client, "GetTask", {"id": task["id"], "historyLength": 0}).json()["result"]


@pytest.mark.parametrize("answer, last", [
    ("Hi there", "TASK_STATE_COMPLETED"), (RuntimeError("boom"), "TASK_STATE_FAILED"),
])
def test_send_streaming_message(answer, last):
    client, _ = _app(answer)
    lines = [x for x in _call(client, "SendStreamingMessage", SEND).text.split("\n") if x]
    assert all(line.startswith("data: ") for line in lines)
    bodies = [json.loads(line[len("data: "):]) for line in lines]
    assert all(b["jsonrpc"] == "2.0" and b["id"] == 1 for b in bodies)
    results = [b["result"] for b in bodies]
    task_id = results[0]["task"]["id"]
    assert all(e["taskId"] == task_id and e["contextId"] for r in results[1:] for e in r.values())
    assert results[1]["statusUpdate"]["status"]["state"] == "TASK_STATE_WORKING"
    assert results[-1]["statusUpdate"]["status"]["state"] == last
    texts = [r["artifactUpdate"]["artifact"]["parts"] for r in results if "artifactUpdate" in r]
    assert texts == ([[{"text": "Hi there"}]] if last == "TASK_STATE_COMPLETED" else [])
    if last == "TASK_STATE_FAILED":  # the reason is a message of the server
        update = results[-1]["statusUpdate"]
        assert update["status"]["message"]["contextId"] == update["contextId"]


@pytest.mark.parametrize("length, messages", [(None, 1), (1, 1), (0, 0)])
def test_the_opening_task_of_a_stream_respects_history_length(length, messages):
    client, _ = _app()
    params = {**SEND, "configuration": {"historyLength": length}}
    first = _call(client, "SendStreamingMessage", params).text.split("\n")[0]
    assert len(json.loads(first[len("data: "):])["result"]["task"].get("history", [])) == messages


def test_a_stream_cancelled_after_its_first_event_does_not_report_work():
    import asyncio

    from praisonaiagents.ui.a2a.streaming import stream_agent_response
    from praisonaiagents.ui.a2a.types import Message, TextPart
    from praisonaiagents.ui.a2a.wire import A2AWireEncoder

    _, a2a = _app()
    store = a2a.task_store
    task = store.create_task(Message(message_id="m", role="user", parts=[TextPart(text="x")]))

    async def run():
        stream = stream_agent_response(
            a2a.agent, "x", task.id, task.context_id, task_store=store, encoder=A2AWireEncoder(1))
        await stream.__anext__()
        store.cancel_task(task.id)
        return [json.loads(line[len("data: "):])["result"] async for line in stream]

    loop = asyncio.new_event_loop()  # asyncio.run() would take the current loop away from other tests
    try:
        states = [r["statusUpdate"]["status"]["state"] for r in loop.run_until_complete(run())]
    finally:
        loop.close()
    assert states == ["TASK_STATE_CANCELED"]
    a2a.agent.chat.assert_not_called()


def test_list_tasks_is_paged_newest_first():
    client, _ = _app(auth_token="secret")
    client.headers["Authorization"] = "Bearer secret"
    ids = [_call(client, "SendMessage", SEND).json()["result"]["task"]["id"] for _ in range(3)]
    first = _call(client, "ListTasks", {"pageSize": 2, "status": "TASK_STATE_COMPLETED"}).json()["result"]
    assert (first["pageSize"], first["totalSize"]) == (2, 3)
    assert "artifacts" not in first["tasks"][0]
    second = _call(client, "ListTasks", {
        "pageSize": 2, "pageToken": first["nextPageToken"], "includeArtifacts": True,
        "statusTimestampAfter": "2020-01-01T00:00:00Z",
    }).json()["result"]
    assert second["nextPageToken"] == "" and second["tasks"][0]["artifacts"]
    assert sorted(t["id"] for t in first["tasks"] + second["tasks"]) == sorted(ids)
    assert _call(client, "ListTasks", {"status": "TASK_STATE_WORKING"}).json()["result"]["tasks"] == []
    assert _call(client, "ListTasks", {"pageSize": 0}).json()["error"]["code"] == -32602


def test_cancel_uses_the_spelling_of_the_specification():
    from praisonaiagents.ui.a2a.types import Message, TextPart

    client, a2a = _app()
    task = a2a.task_store.create_task(Message(message_id="m", role="user", parts=[TextPart(text="x")]))
    result = _call(client, "CancelTask", {"id": task.id}).json()["result"]
    assert result["status"]["state"] == "TASK_STATE_CANCELED"
    assert _call(client, "CancelTask", {"id": task.id}).json()["error"]["code"] == -32002


@pytest.mark.parametrize("method, params, headers, code", [
    ("GetTask", {"id": "nope"}, {}, -32001),
    ("SendMessage", {"message": {**SEND["message"], "taskId": "nope"}}, {}, -32001),
    ("GetTaskPushNotificationConfig", {"taskId": "t", "id": "c"}, {}, -32003),
    ("SendMessage", {"message": {**SEND["message"], "parts": [{"raw": "QUJD", "mediaType": "image/png"}]}}, {}, -32005),
    ("SendMessage", SEND, {"A2A-Version": "2.0"}, -32009),
    ("SendMessage", {**SEND, "configuration": {"historyLength": "1"}}, {}, -32602),
    ("SendMessage", {**SEND, "configuration": {"historyLength": True}}, {}, -32602),
    ("SendMessage", {**SEND, "configuration": [1]}, {}, -32602),
    ("GetTask", {"id": "nope", "historyLength": -5}, {}, -32602),
    ("SendMessage", [1], {}, -32602),
    (["SendMessage"], {}, {}, -32600),
    ("NoSuchMethod", {}, {}, -32601),
])
def test_error_codes(method, params, headers, code):
    client, a2a = _app()
    assert _call(client, method, params, headers).json()["error"]["code"] == code
    a2a.agent.chat.assert_not_called()


def test_a_message_for_a_finished_task_is_refused():
    client, _ = _app()
    task = _call(client, "SendMessage", SEND).json()["result"]["task"]
    again = _call(client, "SendMessage", {"message": {**SEND["message"], "taskId": task["id"]}}).json()
    assert again["error"]["code"] == -32004


def test_a_batch_is_answered_with_an_error():
    client, _ = _app()
    assert client.post("/a2a", json=[]).json()["error"]["code"] == -32600


def test_earlier_method_names_get_the_earlier_format():
    client, _ = _app()
    old = {"message": {"role": "user", "parts": [{"kind": "text", "text": "Hi"}], "messageId": "m"}}
    result = _call(client, "message/send", old, {"A2A-Version": ""}).json()["result"]
    assert result["status"]["state"] == "completed"
    assert result["history"][0]["role"] == "user"
    stream = _call(client, "message/stream", old, {"A2A-Version": "0.3"}).text
    assert stream.startswith("event: task.status\n") and stream.endswith("event: done\ndata: {}\n\n")


def test_a_list_is_valid_data():
    client, a2a = _app()
    message = {**SEND["message"], "parts": [{"data": [{"action": {"name": "ok"}}], "mediaType": "application/json"}]}
    assert "result" in _call(client, "SendMessage", {"message": message}).json()
    a2a.agent.chat.assert_called_once_with('[{"action": {"name": "ok"}}]')


def test_null_is_valid_data_and_stays_in_the_history():
    client, _ = _app()
    message = {**SEND["message"], "parts": [{"data": None}]}
    task = _call(client, "SendMessage", {"message": message}).json()["result"]["task"]
    assert task["history"][0]["parts"] == [{"data": None}]


@pytest.mark.parametrize("method, version, config", [
    ("SendMessage", "1.0", {}),
    ("SendMessage", "1.0", {"returnImmediately": True}),
    ("SendStreamingMessage", "1.0", {}),
    ("message/send", "0.3", {}),
    ("message/stream", "0.3", {}),
])
@pytest.mark.parametrize("role", ["agent", "ROLE_AGENT"])
def test_a2a_rejects_agent_role_before_task_creation(method, version, config, role):
    client, a2a = _app()
    result = _call(client, method, {**SEND, "message": {**SEND["message"], "role": role}, "configuration": config},
                   {"A2A-Version": version}).json()
    assert result["error"]["code"] == -32602
    assert a2a.task_store.list_tasks() == []
    a2a.agent.chat.assert_not_called()


@pytest.mark.parametrize("method", ["SendMessage", "SendStreamingMessage"])
@pytest.mark.parametrize("parts", [[{"text": ""}], [{"text": ""}, {"text": ""}], [{"text": " \t\n"}]])
def test_a2a_rejects_empty_prompt_before_task_creation(method, parts):
    client, a2a = _app()
    message = {**SEND["message"], "parts": parts}
    result = _call(client, method, {"message": message}).json()
    assert result["error"]["code"] == -32602
    assert a2a.task_store.list_tasks() == []
    a2a.agent.chat.assert_not_called()


@pytest.mark.parametrize("role", ["user", "ROLE_USER", None])
def test_a2a_accepts_user_role_and_default(role):
    client, a2a = _app()
    message = {"parts": [{"text": "payload"}], "messageId": "m"}
    if role is not None:
        message["role"] = role
    assert "result" in _call(client, "SendMessage", {"message": message}).json()
    a2a.agent.chat.assert_called_once_with("payload")


def test_a2a_file_reference_is_not_an_empty_prompt():
    client, a2a = _app()
    message = {**SEND["message"], "parts": [{"url": "https://example.com/report.pdf"}]}
    assert "result" in _call(client, "SendMessage", {"message": message}).json()
    a2a.agent.chat.assert_called_once_with("[file: https://example.com/report.pdf]")


@pytest.mark.parametrize("method, version, submitted, completed, config", [
    ("SendMessage", "1.0", "TASK_STATE_SUBMITTED", "TASK_STATE_COMPLETED", {"blocking": False}),
    ("SendMessage", "1.0", "TASK_STATE_SUBMITTED", "TASK_STATE_COMPLETED", {"returnImmediately": True}),
    ("message/send", "0.3", "submitted", "completed", {"blocking": False}),
    ("message/send", "0.3", "submitted", "completed", {"return_immediately": True}),
])
def test_send_message_non_blocking_returns_submitted_and_completes_in_background(
    method, version, submitted, completed, config
):
    import threading
    import time

    started = threading.Event()
    release = threading.Event()

    def slow_answer(_prompt):
        started.set()
        release.wait(5)
        return "Done later"

    client, a2a = _app()
    a2a.agent.chat = MagicMock(side_effect=slow_answer)

    payload = (
        SEND
        if version == "1.0"
        else {"message": {"role": "user", "parts": [{"kind": "text", "text": "Hi"}], "messageId": "m"}}
    )
    with client:
        resp = _call(client, method, {**payload, "configuration": config}, {"A2A-Version": version}).json()
        result = resp["result"]
        task = result["task"] if version == "1.0" else result
        assert task["status"]["state"] == submitted

        try:
            release.set()
            get_method = "GetTask" if version == "1.0" else "tasks/get"
            deadline = time.monotonic() + 5
            state = task["status"]["state"]
            while state != completed and time.monotonic() < deadline:
                fetched = _call(client, get_method, {"id": task["id"]}, {"A2A-Version": version}).json()["result"]
                state = fetched["status"]["state"]
                if state != completed:
                    time.sleep(0.01)
            assert state == completed
        finally:
            release.set()


@pytest.mark.parametrize("method, version, completed", [
    ("SendMessage", "1.0", "TASK_STATE_COMPLETED"),
    ("message/send", "0.3", "completed"),
])
def test_send_message_blocking_true_waits_for_completion(method, version, completed):
    client, _ = _app("Immediate answer")
    payload = (
        SEND
        if version == "1.0"
        else {"message": {"role": "user", "parts": [{"kind": "text", "text": "Hi"}], "messageId": "m"}}
    )
    resp = _call(client, method, {**payload, "configuration": {"blocking": True}}, {"A2A-Version": version}).json()
    task = resp["result"]["task"] if version == "1.0" else resp["result"]
    assert task["status"]["state"] == completed


@pytest.mark.parametrize("method, version", [
    ("SendMessage", "1.0"),
    ("message/send", "0.3"),
])
@pytest.mark.parametrize("config", [
    {"blocking": "false"},
    {"blocking": 0},
    {"returnImmediately": "true"},
    {"return_immediately": 1},
    [1],
])
def test_send_message_rejects_non_bool_blocking_flags_before_task_creation(method, version, config):
    client, a2a = _app()
    payload = (
        SEND
        if version == "1.0"
        else {"message": {"role": "user", "parts": [{"kind": "text", "text": "Hi"}], "messageId": "m"}}
    )
    resp = _call(client, method, {**payload, "configuration": config}, {"A2A-Version": version}).json()
    assert resp["error"]["code"] == -32602
    assert a2a.task_store.list_tasks() == []
    a2a.agent.chat.assert_not_called()
