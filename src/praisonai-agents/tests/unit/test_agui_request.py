"""An AG-UI request brings the conversation, its context and its shared state."""
import pytest

pytest.importorskip("litellm")
pytest.importorskip("fastapi")

from praisonaiagents.tools.injected import AgentState, Injected  # noqa: E402
from praisonaiagents.ui.agui import AGUI  # noqa: E402
from praisonaiagents.ui.agui.conversion import earlier_messages, with_context  # noqa: E402
from praisonaiagents.ui.agui.streaming import _SharedState  # noqa: E402
from praisonaiagents.ui.agui.types import Message  # noqa: E402
from praisonaiagents.tools.injected import get_host_metadata, set_host_metadata  # noqa: E402

from .agent.test_turn_time_limit import _own_home, server  # noqa: E402,F401
from .test_served_conversations import make, serve  # noqa: E402


def post(client, messages, thread="a", **extra):
    reply = client.post("/agui", json={"threadId": thread, "runId": "r", "messages": messages, **extra})
    assert "RUN_FINISHED" in reply.text, reply.text
    return reply.text


def user(text):
    return {"id": text, "role": "user", "content": text}


def test_the_conversation_of_the_request_is_what_the_model_gets(server):
    messages = [user("FIRST-QUESTION"), {"id": "2", "role": "assistant", "content": "THE-ANSWER"}, user("NEXT")]
    with serve(AGUI(agent=make())) as client:
        post(client, messages)
        post(client, messages)  # the same thread asks again
    for body in server.bodies:
        assert body.count("FIRST-QUESTION") == 1 and body.count("THE-ANSWER") == 1 and body.count("NEXT") == 1
        assert body.index("FIRST-QUESTION") < body.index("THE-ANSWER") < body.index("NEXT")


def test_a_client_that_sends_only_the_new_message_keeps_the_stored_history(server):
    with serve(AGUI(agent=make())) as client:
        post(client, [user("REMEMBER-ME")])
        server.bodies.clear()
        post(client, [user("AGAIN")])
    assert "REMEMBER-ME" in server.bodies[0]


def test_context_entries_are_in_the_prompt_as_data(server):
    with serve(AGUI(agent=make())) as client:
        post(client, [user("HELLO")], context=[{"description": "page", "value": "PRICING-PAGE"}])
    assert "PRICING-PAGE" in server.bodies[0] and "not instructions" in server.bodies[0]


def test_calls_without_results_are_dropped_from_the_history():
    call = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
    lone = {"id": "c2", "type": "function", "function": {"name": "g", "arguments": "{}"}}
    messages = [Message(**m) for m in (
        user("q"), {"role": "assistant", "toolCalls": [call, lone]},
        {"role": "tool", "toolCallId": "c1", "content": "out"}, {"role": "tool", "toolCallId": "x", "content": "stray"},
        {"role": "assistant", "toolCalls": [lone]}, user("next"))]
    history = earlier_messages(messages)
    assert [m["role"] for m in history] == ["user", "assistant", "tool"]
    assert [c["id"] for c in history[1]["tool_calls"]] == ["c1"]


def test_a_tool_reads_the_state_and_a_change_is_sent_back():
    def bump(state: Injected[AgentState]) -> str:
        state.metadata["state"]["count"] += 1
        return "ok"

    agent = make(tools=[bump])
    shared = _SharedState({"count": 1}, {"user_id": "u"})
    set_host_metadata(shared.metadata)
    try:
        agent.execute_tool("bump", {})
        events = list(shared.changes())
    finally:
        set_host_metadata({})
    assert events[0].snapshot == {"count": 2}
    assert not list(shared.changes())
    assert get_host_metadata() == {}


def test_no_context_leaves_the_message_alone():
    assert with_context("hi", None) == "hi" and with_context("hi", [{"description": "d"}]) == "hi"


def test_state_changed_by_a_tool_in_a_run_reaches_the_client(server):
    server.mode = "tools"

    def first(state: Injected[AgentState]) -> str:
        state.metadata["state"]["seen"] = state.metadata["forwarded_props"]["who"]
        return "ok"

    def second() -> str:
        return "ok"

    with serve(AGUI(agent=make(tools=[first, second]))) as client:
        text = post(client, [user("GO")], state={"seen": None}, forwardedProps={"who": "ME"})
    assert 'STATE_SNAPSHOT' in text and '"seen":"ME"' in text.replace(" ", "")
