"""Agents that call each other from a parallel batch of tool calls must not wait for ever.

Every path and route: the call that would close the cycle is refused, as in a sequential
batch, and a batch that would finish on its own is left alone.
"""
import asyncio
import json
import threading
import time

import pytest

pytest.importorskip("litellm")

from praisonaiagents import Agent  # noqa: E402
from praisonaiagents.agent import turn_lock  # noqa: E402
from praisonaiagents.config.feature_configs import ExecutionConfig  # noqa: E402
from praisonaiagents.tools.call_executor import ParallelToolCallExecutor, ToolCall  # noqa: E402
from tests.unit.agent.test_turn_deadlock import LIMIT, REFUSED, Bot, _pause, _run_async, _start  # noqa: E402
from tests.unit.agent.test_turn_time_limit import server  # noqa: E402,F401  (fixture)

ROUTES = {"native": "gpt-4o-mini", "litellm": "openai/local-model"}


def _answer(self, mode, body):
    """Answer "top" with two tool calls, and everything else with a text."""
    last, message = body["messages"][-1], {"role": "assistant", "content": "done"}
    if last["role"] == "user" and last["content"] == "top":
        message = {"role": "assistant", "content": None, "tool_calls": [
            {"index": i, "id": f"c{i}", "type": "function", "function": {"name": name, "arguments": "{}"}}
            for i, name in enumerate(("ask_other", "quick"))]}
    finish = "tool_calls" if "tool_calls" in message else "stop"
    base = {"id": "r", "created": 1, "model": body["model"]}
    if not body.get("stream"):
        return self.send(200, json.dumps({
            **base, "object": "chat.completion", "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}).encode())
    self.send(200, b"", "text/event-stream")
    for delta, end in ((message, None), ({}, finish)):
        self.wfile.write(b"data: " + json.dumps({
            **base, "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": delta, "finish_reason": end}]}).encode() + b"\n\n")
    self.wfile.write(b"data: [DONE]\n\n")


@pytest.mark.parametrize("mode", ["chat", "achat", "stream"])
@pytest.mark.parametrize("route", ROUTES)
def test_agents_calling_each_other_from_a_parallel_batch_all_answer(server, monkeypatch, tmp_path, route, mode):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(server.http.RequestHandlerClass, "answer", _answer)
    agents, outcomes, busy, both_busy = [], [], [], threading.Barrier(2)

    def quick() -> str:
        """Quick."""
        return "quick"

    async def aquick() -> str:
        """Quick."""
        return "quick"

    def make_tools(other):
        def ask_other() -> str:
            """Ask the other agent."""
            both_busy.wait(LIMIT)
            try:
                outcomes.append(str(agents[other].chat("nested")))
            except turn_lock.AgentTurnDeadlockError as e:
                outcomes.append(str(e))
            return outcomes[-1]

        async def ask_other_async() -> str:
            """Ask the other agent."""
            busy.append(other)
            while len(busy) < 2:
                await asyncio.sleep(0)
            try:
                outcomes.append(str(await agents[other].achat("nested")))
            except turn_lock.AgentTurnDeadlockError as e:
                outcomes.append(str(e))
            return outcomes[-1]

        ask_other_async.__name__, aquick.__name__ = "ask_other", "quick"
        return [ask_other_async, aquick] if mode == "achat" else [ask_other, quick]

    options = {} if route == "native" else {"base_url": server.url}
    agents += [Agent(
        name=f"agent{i}", instructions="x", llm=ROUTES[route], tools=make_tools(1 - i), output="silent",
        execution=ExecutionConfig(parallel_tool_calls=True), **options) for i in range(2)]

    async def both():
        return await asyncio.gather(*(a.achat("top") for a in agents))

    if mode == "achat":
        answers = _run_async(both)
    elif mode == "chat":
        answers = _start(*(lambda a=a: a.chat("top") for a in agents))()
    else:
        answers = _start(*(lambda a=a: "".join(a.iter_stream("top")) for a in agents))()
    assert answers == ["done", "done"]
    assert sum(REFUSED in outcome for outcome in outcomes) == 1, outcomes
    assert outcomes.count("done") == 1


def _batch(*works, timeout_ms=None):
    """Run the functions as one parallel batch of tool calls; return their results."""
    calls = [ToolCall(function_name=str(i), arguments={}, tool_call_id=str(i)) for i in range(len(works))]
    results = ParallelToolCallExecutor().execute_batch(
        calls, lambda name, args, call_id: works[int(name)](), timeout_ms=timeout_ms)
    return [r.result for r in results]


@pytest.mark.parametrize("first", [0, 1])
def test_a_cycle_through_either_call_of_a_batch_is_refused(first):
    """a's batch waits for idle-soon b and for c; c's turn calls a."""
    a, b, c = Bot("a"), Bot("b"), Bot("c")
    both_busy, b_held, release_b = threading.Barrier(2), threading.Event(), threading.Event()

    def hold_b():
        b_held.set()
        assert release_b.wait(LIMIT)

    def call_c():
        both_busy.wait(LIMIT)
        try:
            return c.chat()
        finally:
            release_b.set()

    def c_calls_a():
        both_busy.wait(LIMIT)
        _pause()  # both calls of the batch wait by now: neither may hide the other
        try:
            return a.chat()
        finally:
            release_b.set()

    calls = [call_c, b.chat]
    holder = _start(lambda: b.chat(hold_b))
    assert b_held.wait(LIMIT)
    batch, from_c = _start(
        lambda: a.chat(lambda: _batch(calls[first], calls[1 - first])), lambda: c.chat(c_calls_a))()
    holder()
    assert "b" in batch
    assert sum(REFUSED in str(r) for r in [*batch, from_c]) == 1, (batch, from_c)


def test_a_batch_that_waits_for_busy_agents_finishes():
    """Two calls for the same busy agent, and a sibling that uses another one: no cycle."""
    a, b, c = Bot("a"), Bot("b"), Bot("c")
    busy, release = threading.Event(), threading.Event()

    def hold():
        busy.set()
        assert release.wait(LIMIT)
        return "held"

    holder = _start(lambda: b.chat(hold))
    assert busy.wait(LIMIT)
    batch = _start(lambda: a.chat(lambda: _batch(b.chat, b.chat, lambda: c.chat(b.chat), c.chat, a.chat)))
    _pause()
    release.set()
    assert holder() == ["held"]
    assert batch() == [["b", "b", "b", "c", "a"]]


def test_a_batch_whose_calls_have_a_timeout_never_closes_a_cycle():
    """a gives up on c and goes on, so c's call to a is answered."""
    a, c, both_busy = Bot("a"), Bot("c"), threading.Barrier(2)

    def call_c():
        both_busy.wait(LIMIT)
        return c.chat()

    def c_calls_a():
        both_busy.wait(LIMIT)
        _pause()
        return a.chat()

    batch, from_c = _start(
        lambda: a.chat(lambda: _batch(call_c, lambda: "quick", timeout_ms=300)), lambda: c.chat(c_calls_a))()
    assert batch[0]["error"] == "timeout" and batch[1] == "quick"
    assert from_c == "a"


def test_work_left_behind_by_a_batch_does_not_count_for_its_turn():
    """A call of the batch starts a thread and returns; that thread may wait for anyone."""
    import contextvars
    a, b = Bot("a"), Bot("b")
    b_busy, waits, answers = threading.Event(), threading.Event(), []

    def b_calls_a():
        b_busy.set()
        assert waits.wait(LIMIT)
        _pause()
        return a.chat()

    def leave_work():
        run = contextvars.copy_context().run
        threads.append(threading.Thread(target=lambda: answers.append(run(b.chat)), daemon=True))
        threads[0].start()

    def turn():
        assert b_busy.wait(LIMIT)
        _batch(leave_work, lambda: None)
        _pause()
        waits.set()
        time.sleep(0.1)
        return "a went on"

    threads = []
    assert _start(lambda: a.chat(turn), lambda: b.chat(b_calls_a))() == ["a went on", "a"]
    threads[0].join(LIMIT)
    assert answers == ["b"]


def test_parallel_handoffs_that_close_a_cycle_are_refused(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    from praisonaiagents.agent.handoff import HandoffConfig, parallel_handoffs
    from praisonaiagents.model_harness import ScriptedModel

    def script(tool):
        def reply(request):
            message = request.messages[-1]
            top = message["role"] == "user" and message["content"] == "top"
            return ScriptedModel.tool_call(tool, {}) if top else "ok"
        return [reply] * 9

    async def fan_out():
        """Ask both."""
        both_busy.append(1)
        while len(both_busy) < 2:
            await asyncio.sleep(0)
        results = await parallel_handoffs(a, [(b, "sub"), (c, "sub")], config=HandoffConfig(
            timeout_seconds=0, allow_parallel=True))
        seen.extend(r.error for r in results if r.error)
        return "x"

    async def ask_back():
        """Ask the first agent."""
        both_busy.append(1)
        while len(both_busy) < 2 or not any(o.branches for o in list(turn_lock._owners.values())):
            await asyncio.sleep(0)
        try:
            await a.achat("sub")
        except turn_lock.AgentTurnDeadlockError as error:
            seen.append(str(error))
        return "y"

    both_busy, seen = [], []
    a = Agent(name="a", instructions="x", tools=[fan_out], llm=ScriptedModel(script("fan_out")))
    b = Agent(name="b", instructions="x", tools=[ask_back], llm=ScriptedModel(script("ask_back")))
    c = Agent(name="c", instructions="x", llm=ScriptedModel(["ok"] * 9))

    async def main():
        return await asyncio.gather(a.achat("top"), b.achat("top"))

    assert _run_async(main) == ["ok", "ok"]
    assert len(seen) == 1 and "could never finish" in seen[0]
