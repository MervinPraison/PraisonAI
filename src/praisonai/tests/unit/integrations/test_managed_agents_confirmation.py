"""Unit tests for AnthropicManagedAgent tool confirmation checks."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace as Event
from unittest.mock import MagicMock

import pytest

from praisonai.integrations.managed_agents import AnthropicManagedAgent


def _message(text: str):
    return Event(type="agent.message", content=[Event(text=text)])


def _tool(type_: str = "agent.tool_use", tool_id: str = "tool_1", **fields):
    return Event(type=type_, id=tool_id, name="deploy", input={"to": "prod"}, **fields)


def _idle(reason: str, *event_ids: str):
    return Event(
        type="session.status_idle",
        stop_reason=Event(type=reason, event_ids=list(event_ids)),
    )


def _run(how: str, events, **callbacks):
    managed = AnthropicManagedAgent(api_key="test-key", **callbacks)
    managed.agent_id = "agent"
    managed.environment_id = "env"
    managed._session_id = "session"
    managed._client = MagicMock()
    managed._client.beta.sessions.events.stream.return_value.__enter__.return_value = iter(events)

    async def collect():
        return "".join([chunk async for chunk in managed.stream("go")])

    text = managed._execute_sync("go") if how == "execute" else asyncio.run(collect())
    sent = [
        event
        for call in managed._client.beta.sessions.events.send.call_args_list
        for event in call.kwargs["events"]
    ]
    return text, sent[1:]


both = pytest.mark.parametrize("how", ["execute", "stream"])


@both
@pytest.mark.parametrize("answer", ["yes", "deny", 1, {"allow": True}, [True]])
def test_non_bool_truthy_confirmation_result_is_denied(how, answer, caplog):
    custom_called = []
    text, sent = _run(
        how,
        [
            _tool("agent.custom_tool_use", evaluated_permission="ask"),
            _idle("requires_action", "tool_1"),
            _message("Done."),
            _idle("end_turn"),
        ],
        on_tool_confirmation=lambda info: answer,
        on_custom_tool=lambda *args: custom_called.append(args) or "ran",
    )
    assert text == "Done."
    assert sent == [
        {"type": "user.tool_confirmation", "tool_use_id": "tool_1", "result": "deny"}
    ]
    assert custom_called == []
    assert "must return True or False" in caplog.text


@both
def test_confirmation_callback_exception_sends_deny_and_continues(how, caplog):
    custom_called = []

    def fail_confirm(info):
        raise RuntimeError("dialog error")

    text, sent = _run(
        how,
        [
            _tool("agent.custom_tool_use", evaluated_permission="ask"),
            _idle("requires_action", "tool_1"),
            _message("Continued."),
            _idle("end_turn"),
        ],
        on_tool_confirmation=fail_confirm,
        on_custom_tool=lambda *args: custom_called.append(args) or "ran",
    )
    assert text == "Continued."
    assert sent == [
        {"type": "user.tool_confirmation", "tool_use_id": "tool_1", "result": "deny"}
    ]
    assert custom_called == []
    assert "on_tool_confirmation failed" in caplog.text


@both
@pytest.mark.parametrize("tool_type", ["agent.tool_use", "agent.mcp_tool_use", "agent.custom_tool_use"])
def test_duplicate_tool_use_id_is_not_reconfirmed_or_resent(how, tool_type):
    confirm_calls = []
    custom_calls = []

    def confirm(info):
        confirm_calls.append(info["tool_use_id"])
        return True

    def run_custom(name, tool_input):
        custom_calls.append((name, tool_input))
        return "ok"

    text, sent = _run(
        how,
        [
            _tool(tool_type, tool_id="tool_1", evaluated_permission="ask"),
            _tool(tool_type, tool_id="tool_1", evaluated_permission="ask"),
            _tool(tool_type, tool_id="tool_2", evaluated_permission="ask"),
            _idle("requires_action", "tool_1", "tool_2"),
            _message("Finished."),
            _idle("end_turn"),
        ],
        on_tool_confirmation=confirm,
        on_custom_tool=run_custom,
    )
    assert text == "Finished."
    assert confirm_calls == ["tool_1", "tool_2"]
    confirm_replies = [e for e in sent if e.get("type") == "user.tool_confirmation"]
    assert [e["tool_use_id"] for e in confirm_replies] == ["tool_1", "tool_2"]
    if tool_type == "agent.custom_tool_use":
        assert len(custom_calls) == 2
        result_replies = [e for e in sent if e.get("type") == "user.custom_tool_result"]
        assert [e["custom_tool_use_id"] for e in result_replies] == ["tool_1", "tool_2"]
