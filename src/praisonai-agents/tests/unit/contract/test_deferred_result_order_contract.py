"""A deferred tool result leaves a history that a model API accepts, on every path and whenever it comes.

The stub refuses a request whose tool messages are out of order, as the real APIs do.
"""

import asyncio
import json

import pytest

from praisonaiagents import MemoryConfig
from praisonaiagents.agent.turn_history import chat_with_transcript_filter
from praisonaiagents.tools.call_executor import DeferredToolResult, get_deferred_resolver
from tests.unit.contract.test_chat_path_contract import (  # noqa: F401  (fixture)
    MODES, REQUESTS, ROUTES, STATE, _agent, _order_error, _Recorder, _turn, stub,
)

RESULT = "[deferred:lookup] ready"
WHEN = ["at_once", "same_round", "next_round", "after_the_turn"]


def _deferring_agent(route, base, handle, when="after_the_turn", on_second_call=lambda: None, **kwargs):
    """An agent whose first tool call returns a handle that resolves at the given time."""
    get_deferred_resolver().cancel(handle)
    STATE.update(tool_batch=2 if when == "same_round" else 1, tool_rounds=2 if when == "next_round" else 1)
    runs = []

    def lookup(query: str):
        """Look something up."""
        runs.append(query)
        if len(runs) == (1 if when == "at_once" else 2):
            get_deferred_resolver().resolve(handle, "ready")
        if len(runs) == 1:
            return DeferredToolResult(handle_id=handle, note="started")
        on_second_call()
        return "found it"

    return _agent(route, base, tools=[lookup], **kwargs)


def _assert_next_turn_works(agent, mode):
    """The next request is accepted and carries the result."""
    assert _order_error({"messages": agent.chat_history}) is None
    assert str(agent.chat_history).count(RESULT) == 1
    STATE["tool_rounds"] = 0
    REQUESTS.clear()
    assert _turn(agent, mode, "next") == "hello"
    assert RESULT in str(REQUESTS[0][1])


@pytest.mark.parametrize("when", WHEN)
@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("mode", MODES)
def test_a_deferred_result_keeps_the_history_valid(stub, mode, route, when):  # noqa: F811
    handle = f"order-{mode}-{route}-{when}"
    agent = _deferring_agent(route, stub, handle, when)
    assert _turn(agent, mode) == "hello"
    if when == "after_the_turn":
        assert get_deferred_resolver().resolve(handle, "ready")
    _assert_next_turn_works(agent, mode)


@pytest.mark.parametrize("mode", MODES)
def test_the_native_loop_sends_a_result_of_an_earlier_round_in_the_same_turn(stub, mode):  # noqa: F811
    agent = _deferring_agent("openai_client", stub, f"same-turn-{mode}", "next_round")
    assert _turn(agent, mode) == "hello"
    assert RESULT in str(REQUESTS[-1][1])


@pytest.mark.parametrize("route", ROUTES)
def test_a_step_that_fails_after_a_stored_reply_keeps_the_history_valid(stub, route):  # noqa: F811
    """The result resolves in a tool that had its own agent store a whole turn, and then exits."""
    handle, rounds = f"failed-step-{route}", []

    def ask_and_exit():
        rounds.append(STATE["tool_rounds"])
        STATE["tool_rounds"] = 0
        assert agent.chat("inner question") == "hello"
        raise KeyboardInterrupt()

    agent = _deferring_agent(route, stub, handle, "next_round", ask_and_exit)
    with pytest.raises(KeyboardInterrupt):
        _turn(agent, "stream")
    assert rounds
    _assert_next_turn_works(agent, "chat")


@pytest.mark.parametrize("route", ["openai_client", "litellm_chat"])
def test_a_stream_whose_last_step_fails_keeps_the_history_valid(stub, route):  # noqa: F811
    handle = f"last-step-{route}"
    agent = _deferring_agent(route, stub, handle)
    agent._finalize_assistant_turn = lambda text: 1 / 0
    with pytest.raises(ZeroDivisionError):
        _turn(agent, "stream")
    del agent._finalize_assistant_turn
    assert get_deferred_resolver().resolve(handle, "ready")
    _assert_next_turn_works(agent, "chat")


@pytest.mark.parametrize("when", ["next_round", "after_the_turn"])
@pytest.mark.parametrize("route", ["openai_client", "litellm_chat"])
def test_a_filtered_turn_keeps_its_deferred_result(stub, route, when):  # noqa: F811
    handle = f"filtered-{route}-{when}"
    agent = _deferring_agent(route, stub, handle, when)
    assert chat_with_transcript_filter(agent, "go", should_commit=lambda reply: True) == "hello"
    if when == "after_the_turn":
        assert get_deferred_resolver().resolve(handle, "ready")
    _assert_next_turn_works(agent, "chat")


def test_a_failed_achat_leaves_no_deferred_result(stub):  # noqa: F811
    agent = _deferring_agent("openai_client", stub, "failed-achat", "same_round")

    async def reject(*args, **kwargs):
        raise ValueError("rejected")

    agent._aapply_guardrail_with_retry = reject
    asyncio.run(agent.achat("go"))
    assert agent.chat_history == []


@pytest.mark.parametrize("route", ROUTES)
def test_a_result_that_comes_while_the_turn_is_saved_keeps_the_history_valid(stub, route):  # noqa: F811
    """achat() waits for an async database between the messages of its turn."""
    class Database(_Recorder):
        async def on_assistant_message(self, session_id, content, *, tool_calls):
            get_deferred_resolver().resolve("while-saving", "ready")

    get_deferred_resolver().cancel("while-saving")
    STATE["tool_batch"], runs = 2, []

    def lookup(query: str):
        """Look something up."""
        runs.append(query)
        return DeferredToolResult(handle_id="while-saving", note="started") if len(runs) == 1 else "found it"

    agent = _agent(route, stub, tools=[lookup], memory=MemoryConfig(db=Database()))
    assert _turn(agent, "achat") == "hello"
    _assert_next_turn_works(agent, "achat")


def test_a_server_that_repeats_call_ids_keeps_each_result(stub):  # noqa: F811
    agent = _agent("openai_client", stub)
    reply = {"role": "tool", "tool_call_id": "call_1", "content": "started"}
    agent.chat_history = [dict(reply), dict(reply)]
    for value in ("second", "first"):
        agent._append_deferred_tool_message(dict(reply, content=f"[deferred:lookup] {value}"), "started")
    assert [m["content"] for m in agent.chat_history] == ["[deferred:lookup] first", "[deferred:lookup] second"]


def test_a_result_is_stored_next_to_an_equal_one_with_the_same_id(stub):  # noqa: F811
    """A LiteLLM route: another call got the same id from the server and the same answer from the tool."""
    agent = _deferring_agent("litellm_chat", stub, "equal-result")
    agent.chat_history.extend(_call("call_2", RESULT))
    STATE["tool_rounds"] = 2  # the stub counts the reply above
    assert _turn(agent, "chat") == "hello"
    assert get_deferred_resolver().resolve("equal-result", "ready")
    assert str(agent.chat_history).count(RESULT) == 2
    assert _order_error({"messages": agent.chat_history}) is None


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("note", [None, "wird später fertig", 'a "quoted"\nnote'], ids=["none", "umlaut", "quotes"])
def test_a_result_finds_its_note_whatever_the_note_says(stub, mode, note):  # noqa: F811
    handle = f"note-{mode}"
    get_deferred_resolver().cancel(handle)

    def lookup(query: str):
        """Look something up."""
        return DeferredToolResult(handle_id=handle, note=note)

    agent = _agent("openai_client", stub, tools=[lookup])
    assert _turn(agent, mode) == "hello"
    assert get_deferred_resolver().resolve(handle, "ready")
    _assert_next_turn_works(agent, mode)


def _call(call_id, content):
    """A call and its reply, as a server that uses the id again leaves them in the history."""
    return [
        {"role": "assistant", "content": "", "tool_calls": [{
            "id": call_id, "type": "function", "function": {"name": "lookup", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": call_id, "content": content},
    ]


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("mode", MODES)
def test_a_late_result_leaves_the_reply_of_another_call_with_the_same_id(stub, mode, route):  # noqa: F811
    handle = f"same-id-{mode}-{route}"
    agent = _deferring_agent(route, stub, handle)
    assert _turn(agent, mode) == "hello"
    agent.chat_history.extend(_call("call_1", "ordinary result"))
    assert get_deferred_resolver().resolve(handle, "ready")
    assert str(agent.chat_history).count("ordinary result") == 1
    _assert_next_turn_works(agent, mode)


@pytest.mark.parametrize("mode", MODES)
def test_a_result_that_is_there_at_once_leaves_an_older_note_with_the_same_id(stub, mode):  # noqa: F811
    agent = _deferring_agent("openai_client", stub, f"older-note-{mode}", "at_once")
    note = json.dumps("started")
    agent.chat_history.extend(_call("call_2", note))
    STATE["tool_rounds"] = 2  # the stub counts the reply above, so its one call is call_2 again
    assert _turn(agent, mode) == "hello"
    replies = [m["content"] for m in agent.chat_history if m["role"] == "tool"]
    assert len(replies) == 2 and replies[0] == note and RESULT in replies[1]


@pytest.mark.parametrize("when", ["next_round", "after_the_turn"])
@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("mode", ["start", "arun"])
def test_auto_save_stores_each_message_once(stub, mode, route, when):  # noqa: F811
    """The session file of the turns is also the auto-save session."""
    from praisonaiagents.session import get_default_session_store

    def turn(prompt):
        if mode == "arun" and prompt != prompts[-1]:  # arun() does not auto-save by itself, start() does
            return asyncio.run(agent.arun(prompt))
        return agent.start(prompt)

    handle = session = f"saved-once-{mode}-{route}-{when}"
    agent = _deferring_agent(route, stub, handle, when, memory=MemoryConfig(session_id=session, auto_save=session))
    prompts = ["first question", "second question", "third question"]
    for number, prompt in enumerate(prompts):
        assert turn(prompt) == "hello"
        if number == 0 and when == "after_the_turn":
            assert get_deferred_resolver().resolve(handle, "ready")
        STATE["tool_rounds"] = 0
    stored = get_default_session_store().get_chat_history(session)
    assert [m["content"] for m in stored if m["role"] == "user"] == prompts
    assert sum(m["role"] == "assistant" and m["content"] == "hello" for m in stored) == 3
    assert _order_error({"messages": stored}) is None
    if route != "openai_client":
        assert str(stored).count(RESULT) == 1


@pytest.mark.parametrize("when", WHEN)
@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("mode", MODES)
def test_a_new_process_sees_the_result(stub, mode, route, when):  # noqa: F811
    """The session is saved without ``auto_save``, and no further turn follows before the restart."""
    from praisonaiagents.session import get_default_session_store

    handle = session = f"restart-{mode}-{route}-{when}"
    agent = _deferring_agent(route, stub, handle, when, memory=MemoryConfig(session_id=session))
    assert _turn(agent, mode) == "hello"
    if when == "after_the_turn":
        assert get_deferred_resolver().resolve(handle, "ready")
    stored = get_default_session_store().get_chat_history(session)
    assert str(stored).count(RESULT) == 1
    assert _order_error({"messages": stored}) is None
    STATE["tool_rounds"] = 0
    REQUESTS.clear()
    assert _turn(_agent(route, stub, memory=MemoryConfig(session_id=session)), mode, "next") == "hello"
    assert RESULT in str(REQUESTS[0][1])


@pytest.mark.parametrize("when", ["next_round", "in_the_block", "after_the_block"])
@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("mode", [*MODES, "filtered"])
def test_an_ephemeral_turn_leaves_no_deferred_result(stub, mode, route, when):  # noqa: F811
    handle = f"ephemeral-{mode}-{route}-{when}"
    agent = _deferring_agent(route, stub, handle, when)
    agent.chat_history.extend(_call("call_1", "started"))  # an older note with the same id stays
    STATE["tool_rounds"] += 1  # the stub counts the reply above
    before = json.dumps(agent.chat_history)
    with agent.ephemeral():
        if mode == "filtered":
            assert chat_with_transcript_filter(agent, "go", should_commit=lambda reply: True) == "hello"
        else:
            assert _turn(agent, mode) == "hello"
        if when == "in_the_block":
            assert get_deferred_resolver().resolve(handle, "ready")
            assert RESULT in str(agent.chat_history)
    if when == "after_the_block":
        assert get_deferred_resolver().resolve(handle, "ready")
    assert json.dumps(agent.chat_history) == before


@pytest.mark.parametrize("route", [r for r in ROUTES if r != "openai_client"])
def test_a_result_cleared_from_the_history_is_not_saved_later(stub, route):  # noqa: F811
    from praisonaiagents.session import get_default_session_store

    handle = session = f"cleared-{route}"
    agent = _deferring_agent(route, stub, handle, memory=MemoryConfig(session_id=session, auto_save=session))
    assert agent.start("first question") == "hello"
    assert get_deferred_resolver().resolve(handle, "ready")
    agent.clear_history()
    STATE["tool_rounds"] = 0
    assert "".join(agent.iter_stream("second question")) == "hello"
    assert RESULT not in str(get_default_session_store().get_chat_history(session))


def test_an_ephemeral_result_stays_out_of_the_session_file(stub):  # noqa: F811
    from praisonaiagents.session import get_default_session_store

    handle = session = "ephemeral-file"
    agent = _deferring_agent("openai_client", stub, handle,
                             memory=MemoryConfig(session_id=session, auto_save=session))
    get_default_session_store().add_message(session, "tool", "started", tool_call_id="call_1")
    with agent.ephemeral():
        assert agent.chat("go") == "hello"
        assert get_deferred_resolver().resolve(handle, "ready")
    assert RESULT not in str(get_default_session_store().get_chat_history(session))
