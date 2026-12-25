"""Steering, the tool-call cap and the llm callbacks on the native OpenAI route."""

import asyncio
import threading

import pytest

from praisonaiagents.config.feature_configs import ExecutionConfig
from tests.unit.contract.test_chat_path_contract import (  # noqa: F401  (fixture)
    MODES, REQUESTS, STATE, USAGE_IN, USAGE_OUT, _agent, _turn, stub,
)

ROUTE = "openai_client"
modes = pytest.mark.parametrize("mode", MODES)


def _messages(n):
    return REQUESTS[n][1]["messages"]


def _with(text, messages):
    return [i for i, m in enumerate(messages) if text in str(m.get("content"))]


def _steering_tool(notes, before=lambda: None):
    """A tool that steers its own agent (set as ``.agent``) while it runs."""
    def lookup(query: str) -> str:
        """Look something up."""
        before()
        for note in notes:
            lookup.agent.steer(note)
        return "found it"
    return lookup


def _steered_agent(stub, notes, before=lambda: None, **kwargs):
    tool = _steering_tool(notes, before)
    tool.agent = _agent(ROUTE, stub, tools=[tool], message_steering=True, **kwargs)
    return tool.agent


def _assert_every_call_answered(messages):
    called = [c["id"] for m in messages for c in m.get("tool_calls") or ()]
    assert called and called == [m["tool_call_id"] for m in messages if m["role"] == "tool"]


# --- steering ---------------------------------------------------------------------

@modes
def test_steering_sent_before_the_turn_reaches_the_first_request(stub, mode):
    """chat() folds the first waiting note into the prompt; the rest follow as messages."""
    agent = _agent(ROUTE, stub, message_steering=True)
    agent.steer("focus on cost")
    agent.steer("use euros")
    assert _turn(agent, mode) == "hello"
    for messages in (_messages(0), agent.chat_history):
        assert str(messages).count("focus on cost") == str(messages).count("use euros") == 1
    assert [m["role"] for m in agent.chat_history][-1] == "assistant"


@modes
def test_queued_notes_follow_the_tool_result_and_are_kept_once(stub, mode):
    """Several notes, over two tool rounds and into the next turn."""
    STATE["tool_rounds"] = 2
    notes = ["focus on cost", "use euros"]
    agent = _steered_agent(stub, notes)
    assert _turn(agent, mode) == "hello"
    second = _messages(1)
    assert [m["role"] for m in second[-4:]] == ["assistant", "tool", "user", "user"]
    assert _with("focus on cost", second) and _with("use euros", second)
    # Each of the two tool runs queued both notes; none is lost or repeated.
    assert len(_with("focus on cost", _messages(2))) == len(_with("use euros", _messages(2))) == 2
    assert [m["role"] for m in agent.chat_history] == [
        "user", "assistant", "tool", "user", "user", "assistant", "tool", "user", "user", "assistant"]
    REQUESTS.clear()
    assert _turn(agent, mode, "next") == "hello"
    assert len(_with("focus on cost", _messages(0))) == 2


@modes
def test_steering_in_the_last_round_is_not_lost(stub, mode):
    """It reaches this turn's closing request if there is one, else the next turn."""
    STATE["tool_rounds"] = 3
    agent = _steered_agent(stub, ["focus on cost"], execution=ExecutionConfig(max_steps=1))
    _turn(agent, mode)
    STATE["tool_rounds"] = 1
    _turn(agent, mode, "next")
    assert any(_with("focus on cost", r["messages"]) for _, r in REQUESTS)


@modes
def test_steering_is_kept_when_the_turn_is_cancelled(stub, mode):
    """A stop wins: no further request, and the unsent note waits for the next turn."""
    from praisonaiagents.agent.interrupt import InterruptController
    token = InterruptController()
    agent = _steered_agent(stub, ["focus on cost"], before=lambda: token.request("stop"))
    try:
        _turn(agent, mode, cancel_token=token)
    except InterruptedError:
        pass
    assert len(REQUESTS) == 1
    assert agent.get_steering_status()["pending_count"] == 1


def test_streamed_steering_passes_the_before_llm_gate(stub):
    """A hook that redacts the messages also sees a steering note."""
    from praisonaiagents.hooks import HookEvent, HookResult
    from praisonaiagents.hooks.registry import HookRegistry

    def redact(event):
        for message in event.messages:
            if isinstance(message.get("content"), str):
                message.update(content=message["content"].replace("s3cret", "[redacted]"))
        return HookResult.allow()

    agent = _steered_agent(stub, ["the key is s3cret"], hooks=HookRegistry())
    agent.steer("also s3cret")
    agent._hook_runner.registry.register_function(event=HookEvent.BEFORE_LLM, func=redact)
    assert _turn(agent, "stream") == "hello"
    assert "s3cret" not in str(REQUESTS)
    assert "[redacted]" in str(_messages(0)) and "the key is [redacted]" in str(_messages(1))


def test_steering_survives_the_fallback_to_a_plain_request(stub):
    """A server that rejects streaming gets the turn again without it, notes included."""
    STATE["reject_stream"] = True
    agent = _agent(ROUTE, stub, message_steering=True)
    agent.steer("focus on cost")
    assert _turn(agent, "stream").strip() == "hello"
    assert not REQUESTS[-1][1].get("stream")
    assert str(_messages(-1)).count("focus on cost") == str(agent.chat_history).count("focus on cost") == 1


@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_a_note_sent_with_a_failed_request_is_sent_again(stub, monkeypatch, mode):
    """The agent's own retry starts the loop again, after the note has left the queue."""
    from praisonaiagents.agent.retry_utils import RetryBackoffConfig
    from praisonaiagents.llm.openai_client import OpenAIClient
    create, sent = OpenAIClient.acreate_completion, []

    class RateLimited(Exception):
        status_code = 429

    async def flaky(self, *args, **kwargs):
        sent.append(str(kwargs["messages"]))
        if len(sent) == 1:
            raise RateLimited("rate limit exceeded")
        return await create(self, *args, **kwargs)

    monkeypatch.setattr(OpenAIClient, "acreate_completion", flaky)
    agent = _steered_agent(stub, ["use euros"], retry=RetryBackoffConfig(max_retries=2, base_delay=0.001, max_delay=0.002))
    agent.steer("first")  # chat() folds this one into the prompt
    agent.steer("focus on cost")
    assert _turn(agent, mode) == "hello"
    assert [s.count("focus on cost") for s in sent] == [1, 1, 1]
    for note in ("focus on cost", "use euros"):
        assert str(agent.chat_history).count(note) == 1
    # Delivered: the next turn has it from the history only.
    _turn(agent, mode, "next")
    assert sent[-1].count("focus on cost") == 1


@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_a_note_stays_with_its_own_agent(stub, monkeypatch, mode):
    """An agent called by a tool sends more requests of its own, here to improve its answer."""
    from tests.unit.contract import test_chat_path_contract as server
    reply = server._chat_reply

    def never_satisfied(req):
        if "Reflect on your previous response" in str(req["messages"][-1]["content"]):
            return {"role": "assistant", "content": '{"reflection": "x", "satisfactory": "no"}'}, "stop"
        return reply(req)

    monkeypatch.setattr(server, "_chat_reply", never_satisfied)
    helper = _agent(ROUTE, stub, message_steering=True, reflection=True)

    def ask(query: str) -> str:
        """Ask the helper."""
        return str(helper.chat("helper question"))

    agent = _agent(ROUTE, stub, tools=[ask], message_steering=True)
    agent.steer("first")  # chat() folds this one into the prompt
    agent.steer("focus on cost")
    assert _turn(agent, mode) == "hello"
    helped = [str(r["messages"]) for _, r in REQUESTS if "helper question" in str(r["messages"])]
    assert any("regenerate your response" in sent for sent in helped)
    assert not any("focus on cost" in sent for sent in helped)


def test_streamed_image_prompt_keeps_a_note_in_the_fallback(stub):
    STATE["reject_stream"] = True
    agent = _agent(ROUTE, stub, message_steering=True)
    agent.steer("focus on cost")
    prompt = [{"type": "text", "text": "look"},
              {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]
    assert _turn(agent, "stream", prompt) == "hello"
    sent = str(REQUESTS[-1][1])
    assert "focus on cost" in sent and "image_url" in sent


def test_a_note_taken_by_a_blocked_stream_reaches_the_next_turn(stub):
    from praisonaiagents.hooks import HookEvent, HookRegistry, HookResult
    blocked = [True]
    hooks = HookRegistry()

    @hooks.on(HookEvent.BEFORE_LLM)
    def gate(event):
        return HookResult.deny("no") if blocked[0] else HookResult.allow()

    agent = _agent(ROUTE, stub, message_steering=True, hooks=hooks)
    agent.steer("focus on cost")
    _turn(agent, "stream")
    assert not REQUESTS
    blocked[0] = False
    assert _turn(agent, "stream") == "hello"
    assert str(REQUESTS[-1][1]).count("focus on cost") == 1


def test_a_stream_without_a_reply_leaves_no_note_behind(stub, monkeypatch):
    from tests.unit.contract import test_chat_path_contract as server
    monkeypatch.setattr(server, "_chat_reply", lambda req: ({"role": "assistant", "content": ""}, "stop"))
    agent = _agent(ROUTE, stub, message_steering=True)
    agent.steer("focus on cost")
    _turn(agent, "stream")
    assert agent.chat_history == []


@modes
def test_parallel_turns_deliver_a_note_once(stub, mode):
    agent = _agent(ROUTE, stub, message_steering=True)
    agent.steer("focus on cost")
    results = []
    if mode == "achat":
        async def both():
            return await asyncio.gather(agent.achat("a"), agent.achat("b"))
        results = asyncio.run(both())
    else:
        threads = [threading.Thread(target=lambda p=p: results.append(_turn(agent, mode, p))) for p in "ab"]
        [t.start() for t in threads]
        [t.join(30) for t in threads]
    assert list(results) == ["hello", "hello"]
    assert len(_with("focus on cost", agent.chat_history)) == 1
    assert all(len(_with("focus on cost", r["messages"])) <= 1 for _, r in REQUESTS)


@modes
def test_steering_note_is_persisted_once_in_order(stub, mode):
    from praisonaiagents import MemoryConfig
    from tests.unit.contract.test_chat_path_contract import _Recorder
    db = _Recorder()
    agent = _steered_agent(stub, ["focus on cost"], memory=MemoryConfig(db=db, user_id="u"))
    assert _turn(agent, mode) == "hello"
    users = [text for role, text in db.rows if role == "user"]
    assert users[0] == "go" and len(users) == 2 and "focus on cost" in users[1]
    assert db.rows[-1] == ("assistant", "hello")


# --- tool-call cap ------------------------------------------------------------------

@modes
def test_calls_over_the_cap_are_answered_but_not_run(stub, mode):
    STATE["tool_batch"] = 4
    calls = []

    def lookup(query: str) -> str:
        """Look something up."""
        calls.append(query)
        return "found it"

    agent = _agent(ROUTE, stub, tools=[lookup], execution=ExecutionConfig(max_tool_calls_per_turn=2))
    assert _turn(agent, mode) == "hello"
    assert len(calls) == 2
    _assert_every_call_answered(_messages(1))
    outputs = [m["content"] for m in _messages(1) if m["role"] == "tool"]
    assert ["Tool call limit reached (2 calls)" in o for o in outputs] == [False, False, True, True]
    assert REQUESTS[1][1]["tool_choice"] == "none"
    _assert_every_call_answered(agent.chat_history)
    assert agent.last_stop_reason == "max_steps"
    # The cap is per turn: the next turn starts with a full budget.
    REQUESTS.clear()
    agent.clear_history()
    assert _turn(agent, mode, "again") == "hello"
    assert len(calls) == 4


@modes
def test_a_turn_within_the_cap_is_unchanged(stub, mode):
    STATE["tool_batch"] = 2
    agent = _agent(ROUTE, stub, tools=[_steering_tool([])], execution=ExecutionConfig(max_tool_calls_per_turn=3))
    assert _turn(agent, mode) == "hello"
    assert "tool_choice" not in REQUESTS[1][1] or REQUESTS[1][1]["tool_choice"] != "none"
    assert "limit reached" not in str(REQUESTS)
    assert agent.last_stop_reason == "completed"


def test_streamed_turn_ends_when_the_server_ignores_the_cap(stub):
    """A server that keeps calling tools past the cap cannot run them or loop for ever."""
    STATE.update(tool_rounds=50, ignore_tools=True)
    calls = []

    def lookup(query: str) -> str:
        """Look something up."""
        calls.append(query)
        return "found it"

    agent = _agent(ROUTE, stub, tools=[lookup],
                   execution=ExecutionConfig(max_tool_calls_per_turn=1, max_steps=3))
    events = []
    agent.stream_emitter.add_callback(events.append)
    assert _turn(agent, "stream") == "Reached the step limit before finishing this task."
    assert "".join(e.content or "" for e in events) == "Reached the step limit before finishing this task."
    assert len(calls) == 1
    assert len(REQUESTS) == 4  # the first request and one per allowed round


@pytest.mark.parametrize("stop", [KeyboardInterrupt, SystemExit, asyncio.CancelledError])
def test_an_interrupt_inside_a_streamed_tool_leaves_a_valid_history(stub, stop):
    STATE["tool_batch"] = 3
    calls = []

    def lookup(query: str) -> str:
        """Look something up."""
        calls.append(query)
        if len(calls) == 2:
            raise stop
        return "found it"

    agent = _agent(ROUTE, stub, tools=[lookup])
    with pytest.raises(stop):
        _turn(agent, "stream")
    asked = [c["id"] for m in agent.chat_history for c in m.get("tool_calls") or ()]
    assert asked == [m["tool_call_id"] for m in agent.chat_history if m["role"] == "tool"]
    assert _turn(agent, "stream", "next") == "hello"


def test_an_interrupt_after_a_streamed_tool_round_keeps_the_round(stub, monkeypatch):
    """Ctrl-C while the next request is on its way: the tool has run, and the next turn knows it."""
    agent = _agent(ROUTE, stub, tools=[_steering_tool([])])
    gate = agent._before_llm_gate

    def interrupted(messages, *args):
        if messages[-1]["role"] == "tool":
            raise KeyboardInterrupt
        return gate(messages, *args)

    monkeypatch.setattr(agent, "_before_llm_gate", interrupted)
    with pytest.raises(KeyboardInterrupt):
        _turn(agent, "stream")
    assert [m["role"] for m in agent.chat_history] == ["user", "assistant", "tool"]
    _assert_every_call_answered(agent.chat_history)


# --- display callbacks ----------------------------------------------------------------

@modes
def test_llm_callbacks_are_paired_and_carry_usage(stub, mode, monkeypatch):
    from praisonaiagents import main
    events = []
    for kind in ("llm_start", "llm_end"):
        monkeypatch.setitem(main.sync_display_callbacks, kind,
                            lambda _kind=kind, **kwargs: events.append((_kind, kwargs)))
    assert _turn(_agent(ROUTE, stub, tools=[_steering_tool([])]), mode) == "hello"
    assert [k for k, _ in events] == ["llm_start", "llm_end"] * 2
    assert all(kw["model"] == "gpt-4o-mini" for _, kw in events)
    ends = [kw for k, kw in events if k == "llm_end"]
    assert [(e["tokens_in"], e["tokens_out"]) for e in ends] == [(USAGE_IN, USAGE_OUT)] * 2
    assert all(e["latency_ms"] >= 0 for e in ends)


def test_a_failing_llm_callback_does_not_break_the_stream(stub, monkeypatch):
    from praisonaiagents import main

    def broken(**kwargs):
        raise RuntimeError("display down")

    monkeypatch.setitem(main.sync_display_callbacks, "llm_start", broken)
    assert _turn(_agent(ROUTE, stub), "stream") == "hello"
    assert len(REQUESTS) == 1


@pytest.mark.parametrize("route", ["openai_client", "litellm_chat"])
def test_a_streamed_tool_without_output_reads_as_finished(stub, monkeypatch, route):
    """The status display shows a tool whose ``tool_output`` is None as still running."""
    from praisonaiagents import main
    outputs = []
    monkeypatch.setitem(main.sync_display_callbacks, "tool_call", lambda **kw: outputs.append(kw["tool_output"]))

    def lookup(query: str):
        """Look something up."""

    assert _turn(_agent(route, stub, tools=[lookup]), "stream") == "hello"
    assert outputs == ["empty"]
