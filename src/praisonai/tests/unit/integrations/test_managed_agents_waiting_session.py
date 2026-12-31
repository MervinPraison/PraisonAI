"""Hosted sessions pause for a tool reply and then go on.

Event order and fields follow the anthropic SDK's session event types: a pause is
``session.status_idle`` with ``stop_reason.type == "requires_action"``.
"""

import asyncio
from types import SimpleNamespace as Event
from unittest.mock import MagicMock

import pytest

from praisonai.integrations.managed_agents import AnthropicManagedAgent


def _message(text):
    return Event(type="agent.message", content=[Event(text=text)])


def _tool(type_="agent.tool_use", **fields):
    return Event(type=type_, id="tool_1", name="deploy", input={"to": "prod"}, **fields)


def _idle(reason, *event_ids):
    return Event(type="session.status_idle", stop_reason=Event(type=reason, event_ids=list(event_ids)))


def _run(how, events, **callbacks):
    managed = AnthropicManagedAgent(api_key="test-key", **callbacks)
    managed.agent_id, managed.environment_id, managed._session_id = "agent", "env", "session"
    managed._client = MagicMock()
    managed._client.beta.sessions.events.stream.return_value.__enter__.return_value = iter(events)

    async def collect():
        return "".join([chunk async for chunk in managed.stream("go")])

    text = managed._execute_sync("go") if how == "execute" else asyncio.run(collect())
    sent = [event for call in managed._client.beta.sessions.events.send.call_args_list
            for event in call.kwargs["events"]]
    return text, sent[1:]  # the first one is the prompt


both = pytest.mark.parametrize("how", ["execute", "stream"])


@both
def test_answer_after_a_custom_tool_is_returned(how):
    text, sent = _run(how, [
        _tool("agent.custom_tool_use"), _idle("requires_action", "tool_1"),
        _message("Deployed."), _idle("end_turn"),
    ], on_custom_tool=lambda name, tool_input: f"{name} {tool_input['to']} ok")
    assert text == "Deployed."
    assert sent == [{
        "type": "user.custom_tool_result", "custom_tool_use_id": "tool_1",
        "content": [{"type": "text", "text": "deploy prod ok"}],
    }]


@both
@pytest.mark.parametrize("tool_type", ["agent.tool_use", "agent.mcp_tool_use"])
@pytest.mark.parametrize("allowed, result", [(True, "allow"), (False, "deny")])
def test_tool_that_needs_approval_gets_the_decision(how, tool_type, allowed, result):
    asked = []
    text, sent = _run(how, [
        _tool(tool_type, evaluated_permission="ask"), _idle("requires_action", "tool_1"),
        _message("Done."), _idle("end_turn"),
    ], on_tool_confirmation=lambda info: asked.append(info["name"]) or allowed)
    assert (text, asked) == ("Done.", ["deploy"])
    assert sent == [{"type": "user.tool_confirmation", "tool_use_id": "tool_1", "result": result}]


@both
def test_tool_that_needs_approval_is_denied_when_nobody_can_answer(how, caplog):
    called = []
    _, sent = _run(how, [
        _tool("agent.custom_tool_use", evaluated_permission="ask"), _idle("requires_action", "tool_1"),
        _idle("end_turn"),
    ], on_custom_tool=lambda *a: called.append(a))
    assert [event.get("result") for event in sent] == ["deny"]
    assert not called
    assert "Denied the tool 'deploy'" in caplog.text and "on_tool_confirmation" in caplog.text


@both
def test_custom_tool_that_the_service_denied_is_not_run(how):
    called = []
    text, sent = _run(how, [
        _tool("agent.custom_tool_use", evaluated_permission="deny"), _message("Not allowed."), _idle("end_turn"),
    ], on_custom_tool=lambda *a: called.append(a))
    assert (text, sent, called) == ("Not allowed.", [], [])


@both
def test_allowed_tool_needs_no_reply(how):
    text, sent = _run(how, [_tool(evaluated_permission="allow"), _message("ok"), _idle("end_turn")])
    assert (text, sent) == ("ok", [])


@both
@pytest.mark.parametrize("stop", [
    _idle("requires_action", "something_else"), _idle("budget_reached"),
    Event(type="session.status_terminated"),
    Event(type="session.error", error=Event(message="no", retry_status=Event(type="terminal"))),
])
def test_run_ends_when_the_session_does_not_go_on(how, stop):
    text, _ = _run(how, [_message("so far"), stop, _message(" never read")])
    assert text == "so far"


@both
def test_error_the_service_retries_does_not_end_the_run(how):
    retrying = Event(type="session.error", error=Event(message="busy", retry_status=Event(type="retrying")))
    text, _ = _run(how, [retrying, _message("done"), _idle("end_turn")])
    assert text == "done"


@both
def test_an_async_confirmation_function_does_not_run_the_tool(how, caplog):
    async def confirm(info):
        return True

    _, sent = _run(how, [
        _tool(evaluated_permission="ask"), _idle("requires_action", "tool_1"), _idle("end_turn"),
    ], on_tool_confirmation=confirm)
    assert [event["result"] for event in sent] == ["deny"]
    assert "must be a plain function" in caplog.text


@both
def test_async_custom_tool_is_awaited(how):
    async def tool(name, tool_input):
        await asyncio.sleep(0)
        return f"{name} {tool_input['to']} ok"

    _, sent = _run(how, [
        _tool("agent.custom_tool_use"), _idle("requires_action", "tool_1"), _idle("end_turn"),
    ], on_custom_tool=tool)
    assert sent[0]["content"] == [{"type": "text", "text": "deploy prod ok"}]


@both
def test_error_of_an_async_custom_tool_reaches_the_model(how):
    async def tool(name, tool_input):
        raise RuntimeError("boom")

    _, sent = _run(how, [
        _tool("agent.custom_tool_use"), _idle("requires_action", "tool_1"), _idle("end_turn"),
    ], on_custom_tool=tool)
    assert sent[0]["content"] == [{"type": "text", "text": "Error: boom"}]


def test_async_custom_tool_from_a_running_loop():
    async def tool(name, tool_input):
        return "ok"

    async def main():
        return _run("execute", [
            _tool("agent.custom_tool_use"), _idle("requires_action", "tool_1"), _idle("end_turn"),
        ], on_custom_tool=tool)

    _, sent = asyncio.run(main())
    assert sent[0]["content"] == [{"type": "text", "text": "ok"}]
