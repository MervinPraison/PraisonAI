"""A stream owns only the history entries it added: another turn may use the agent meanwhile."""

import pytest

from praisonaiagents.agent.interrupt import InterruptController
from praisonaiagents import MemoryConfig
from praisonaiagents.config.feature_configs import ExecutionConfig
from praisonaiagents.errors import BudgetExceededError
from praisonaiagents.hooks import before_model
from tests.unit.contract.test_chat_path_contract import (  # noqa: F401  (fixture)
    REQUESTS, STATE, _agent, _Recorder, _turn, stub,
)

BEFORE = [{"role": "user", "content": "before"}, {"role": "assistant", "content": "ok"}]
OTHER = [{"role": "user", "content": "other question"}, {"role": "assistant", "content": "other answer"}]


def _finish_other_turn(agent):
    for message in OTHER:
        agent._append_to_chat_history(dict(message))


def _with_history(agent):
    agent.chat_history = [dict(message) for message in BEFORE]
    return agent


def test_a_stream_cancelled_after_a_tool_keeps_the_other_turn(stub):  # noqa: F811
    cancel = InterruptController()

    def lookup(query: str) -> str:
        """Look something up."""
        _finish_other_turn(agent)
        cancel.request("stop")
        return "found it"

    agent = _with_history(_agent("openai_client", stub, tools=[lookup]))
    with pytest.raises(InterruptedError):
        list(agent.start("go", stream=True, cancel_token=cancel))
    assert agent.chat_history == BEFORE + OTHER


def test_a_stream_over_budget_keeps_the_other_turn(stub):  # noqa: F811
    agent = _with_history(_agent("openai_client", stub, execution=ExecutionConfig(max_budget=1e-9)))
    agent._estimate_min_call_cost = lambda *a, **k: 0.0
    stream = agent.start("go", stream=True)
    assert next(stream) == "hello"
    _finish_other_turn(agent)
    with pytest.raises(BudgetExceededError):
        list(stream)
    assert agent.chat_history == BEFORE + OTHER


def test_a_failed_stream_that_falls_back_keeps_the_other_turn(stub):  # noqa: F811
    STATE["reject_stream"] = True
    started = []

    @before_model
    def other_turn(request):
        if not started:
            started.append(1)
            _finish_other_turn(agent)
        return request

    agent = _with_history(_agent("openai_client", stub, hooks=[other_turn]))
    assert _turn(agent, "stream") == "hello"
    assert agent.chat_history == BEFORE + OTHER + [
        {"role": "user", "content": "go"}, {"role": "assistant", "content": "hello"}]


def test_a_follow_up_request_does_not_carry_the_other_turn(stub):  # noqa: F811
    def lookup(query: str) -> str:
        """Look something up."""
        _finish_other_turn(agent)
        return "found it"

    agent = _agent("openai_client", stub, tools=[lookup])
    assert _turn(agent, "stream") == "hello"
    assert len(REQUESTS) == 2 and "other question" not in str(REQUESTS)
    assert [m for m in agent.chat_history if m in OTHER] == OTHER


@pytest.mark.parametrize("cancelled", [False, True], ids=["answered", "cancelled"])
def test_a_deferred_result_that_is_ready_at_once_belongs_to_the_stream(stub, cancelled):  # noqa: F811
    from praisonaiagents.tools.call_executor import DeferredToolResult, get_deferred_resolver

    cancel = InterruptController()

    def lookup(query: str) -> DeferredToolResult:
        """Look something up."""
        return DeferredToolResult(handle_id="stream-history", note="started")

    def resolve(*args, **kwargs):
        resolver.resolve("stream-history", "ready")
        if cancelled:
            cancel.request("stop")

    resolver = get_deferred_resolver()
    agent = _with_history(_agent("openai_client", stub, tools=[lookup]))
    agent._notify_tool_call = resolve
    if cancelled:
        with pytest.raises(InterruptedError):
            list(agent.start("go", stream=True, cancel_token=cancel))
        assert agent.chat_history == BEFORE
    else:
        assert _turn(agent, "stream") == "hello"
        assert "[deferred:lookup] ready" in str(REQUESTS[-1])


@pytest.mark.parametrize("batch", [1, 2])
def test_a_turn_that_ends_while_a_stream_runs_its_tools_stays_out_of_the_tool_round(stub, batch):  # noqa: F811
    STATE["tool_batch"] = batch
    runs = []

    def lookup(query: str) -> str:
        """Look something up."""
        runs.append(query)
        if len(runs) == 1:
            _finish_other_turn(agent)
        return "found it"

    agent = _agent("openai_client", stub, tools=[lookup])
    assert _turn(agent, "stream") == "hello"
    roles = [m["role"] for m in agent.chat_history]
    assert roles == ["user", "user", "assistant", "assistant", *["tool"] * batch, "assistant"]


@pytest.mark.parametrize("inner", ["chat", "stream"])
def test_a_tool_that_asks_its_own_streaming_agent_sends_no_open_tool_call(stub, inner):  # noqa: F811
    runs = []

    def lookup(query: str) -> str:
        """Look something up."""
        runs.append(query)
        return _turn(agent, inner, "inner question") if len(runs) == 1 else "found it"

    agent = _agent("openai_client", stub, tools=[lookup])
    assert _turn(agent, "stream") == "hello"
    for messages in (*(request["messages"] for _, request in REQUESTS), agent.chat_history):
        for call, reply in zip(messages, messages[1:]):
            if call.get("tool_calls"):
                assert reply["role"] == "tool", [m["role"] for m in messages]


@pytest.mark.parametrize("error", [KeyboardInterrupt, SystemExit])
def test_an_exit_in_a_later_tool_round_keeps_the_finished_round(stub, error):  # noqa: F811
    STATE["tool_rounds"] = 2
    runs = []

    def lookup(query: str) -> str:
        """Look something up."""
        runs.append(query)
        if len(runs) == 2:
            _finish_other_turn(agent)
            raise error()
        return "found it"

    agent = _with_history(_agent("openai_client", stub, tools=[lookup]))
    with pytest.raises(error):
        _turn(agent, "stream")
    roles = [m["role"] for m in agent.chat_history]
    assert roles == ["user", "assistant", "user", "assistant", "tool", "user", "assistant"]
    assert agent.chat_history[-2:] == OTHER


def test_a_stream_that_falls_back_stores_its_prompt_and_steering_once(stub, monkeypatch):  # noqa: F811
    STATE["reject_stream"] = True
    stored = []

    def lookup(query: str) -> str:
        """Look something up."""
        return _turn(agent, "chat", "inner question") if len(REQUESTS) == 2 else "found it"

    agent = _agent("openai_client", stub, tools=[lookup], message_steering=True)
    monkeypatch.setattr(agent, "_persist_message",
                        lambda role, content, *a, **k: role == "user" and not stored.append(content))
    agent.steer("focus on cost")
    assert _turn(agent, "stream") == "hello"
    assert len(stored) == 3 and stored[0] == "go" and "focus on cost" in stored[1], stored
    assert stored[2] == "inner question" and "focus on cost" in str(REQUESTS[1])


@pytest.mark.parametrize("written", [True, False], ids=["stored", "store_failed"])
def test_a_fallback_stores_the_prompt_that_the_stream_could_not_store(stub, written):  # noqa: F811
    STATE["reject_stream"] = True

    class Store(_Recorder):
        failures = 0 if written else 1

        def on_user_message(self, session_id, content, *args, **kwargs):
            if self.failures:
                self.failures -= 1
                raise OSError("store is away")
            super().on_user_message(session_id, content)

    db = Store()
    agent = _agent("openai_client", stub, memory=MemoryConfig(db=db, user_id="u"))
    assert _turn(agent, "stream") == "hello"
    assert db.rows == [("user", "go"), ("assistant", "hello")]


def test_a_repeated_unanswered_prompt_stores_its_steering_once(stub):  # noqa: F811
    STATE["reject_stream"] = True
    db = _Recorder()
    agent = _agent("openai_client", stub, memory=MemoryConfig(db=db, user_id="u"), message_steering=True)
    agent.chat_history = [{"role": "user", "content": "go"}]  # its own turn stored it, but got no answer
    agent.steer("focus on cost")
    assert _turn(agent, "stream") == "hello"
    assert [role for role, _ in db.rows] == ["user", "assistant"] and "focus on cost" in db.rows[0][1]


def test_a_custom_llm_stream_that_falls_back_stores_its_steering_once(stub, monkeypatch):  # noqa: F811
    def broken(**kwargs):
        kwargs["steering_drain"]()
        raise RuntimeError("stream broke")
        yield

    db = _Recorder()
    agent = _agent("litellm_chat", stub, memory=MemoryConfig(db=db, user_id="u"), message_steering=True)
    monkeypatch.setattr(agent.llm_instance, "get_response_stream", broken)
    agent.steer("focus on cost")
    assert _turn(agent, "stream") == "hello"
    assert [role for role, _ in db.rows] == ["user", "user", "assistant"]
    assert db.rows[0][1] == "go" and "focus on cost" in db.rows[1][1]


@pytest.mark.parametrize("route", ["openai_client", "litellm_chat"])
def test_a_turn_inside_a_fallback_stores_its_own_prompt(stub, route, monkeypatch):  # noqa: F811
    """The inner turn runs before the fallback turn gets to its own prompt."""
    def broken(**kwargs):
        raise RuntimeError("stream broke")
        yield

    STATE["reject_stream"] = True
    db = _Recorder()
    agent = _agent(route, stub, memory=MemoryConfig(db=db, user_id="u"))
    if route != "openai_client":
        monkeypatch.setattr(agent.llm_instance, "get_response_stream", broken)
    reset, fallback, inner = agent._reset_turn_tools, agent._stream_fallback_chat, []

    def ask_first():
        reset()
        if inner:
            _turn(agent, "chat", inner.pop())

    def fall_back(*args):
        inner.append("inner question")
        return fallback(*args)

    monkeypatch.setattr(agent, "_reset_turn_tools", ask_first)
    monkeypatch.setattr(agent, "_stream_fallback_chat", fall_back)
    assert _turn(agent, "stream") == "hello"
    assert [text for role, text in db.rows if role == "user"] == ["go", "inner question"]


def _with_deferred_calls(stub, mode, **kwargs):  # noqa: F811
    """An agent whose second call resolves the handle that its first call returned."""
    from praisonaiagents.tools.call_executor import DeferredToolResult, get_deferred_resolver

    runs, handle = [], f"deferred-{mode}"

    def lookup(query: str):
        """Look something up."""
        runs.append(query)
        if len(runs) == 1:
            return DeferredToolResult(handle_id=handle, note="started")
        get_deferred_resolver().resolve(handle, "ready")
        return "found it"

    return _agent("openai_client", stub, tools=[lookup], **kwargs)


@pytest.mark.parametrize("batch,rounds", [(2, 1), (1, 2)], ids=["one_round", "two_rounds"])
@pytest.mark.parametrize("mode", ["chat", "stream"])
def test_a_deferred_result_is_stored_after_the_calls_it_belongs_to(stub, mode, batch, rounds):  # noqa: F811
    STATE["tool_batch"], STATE["tool_rounds"] = batch, rounds
    agent = _with_deferred_calls(stub, mode)
    assert _turn(agent, mode) == "hello"
    calls = ["assistant", *["tool"] * batch]
    # chat() stores its calls with the reply, a stream after each round.
    late = 1 if mode == "stream" else rounds
    expected = ["user", *calls * late, "tool", *calls * (rounds - late), "assistant"]
    assert [m["role"] for m in agent.chat_history] == expected
    assert agent.chat_history[1 + late * len(calls)]["content"] == "[deferred:lookup] ready"


@pytest.mark.parametrize("mode", ["chat", "stream"])
def test_a_deferred_result_that_comes_after_the_turn_is_still_stored(stub, mode):  # noqa: F811
    from praisonaiagents.tools.call_executor import DeferredToolResult, get_deferred_resolver

    def lookup(query: str) -> DeferredToolResult:
        """Look something up."""
        return DeferredToolResult(handle_id=f"late-{mode}", note="started")

    agent = _agent("openai_client", stub, tools=[lookup])
    assert _turn(agent, mode) == "hello"
    get_deferred_resolver().resolve(f"late-{mode}", "ready")
    assert agent.chat_history[-1]["content"] == "[deferred:lookup] ready"


def test_a_rejected_chat_reply_leaves_no_deferred_result_that_comes_later(stub):  # noqa: F811
    from praisonaiagents.tools.call_executor import DeferredToolResult, get_deferred_resolver

    def lookup(query: str) -> DeferredToolResult:
        """Look something up."""
        return DeferredToolResult(handle_id="late-rejected", note="started")

    agent = _agent("openai_client", stub, tools=[lookup])
    agent._apply_guardrail_with_retry = lambda *a, **k: 1 / 0
    agent.chat("go")
    get_deferred_resolver().resolve("late-rejected", "ready")
    assert agent.chat_history == []


def test_a_rejected_chat_reply_leaves_no_deferred_result(stub):  # noqa: F811
    STATE["tool_batch"] = 2
    agent = _with_deferred_calls(stub, "rejected")
    agent._apply_guardrail_with_retry = lambda *a, **k: 1 / 0
    agent.chat("go")
    assert agent.chat_history == []


def test_a_draft_that_reflection_replaced_leaves_no_deferred_result(stub):  # noqa: F811
    from praisonaiagents import ReflectionConfig
    from praisonaiagents.main import ReflectionOutput

    STATE["tool_batch"] = 2
    verdicts = ["yes", "no"]

    def reflect(messages, temperature):
        STATE["tool_rounds"] = 0  # the second draft calls no tool
        return ReflectionOutput(reflection="r", satisfactory=verdicts.pop())

    agent = _with_deferred_calls(stub, "draft", reflection=ReflectionConfig(min_iterations=1, max_iterations=3))
    agent._reflect_natively = reflect
    agent.chat("go")
    assert not verdicts and [m["role"] for m in agent.chat_history] == ["user", "assistant"]


def test_a_late_deferred_result_finds_its_call_among_sdk_objects(stub):  # noqa: F811
    from openai.types.chat import ChatCompletionMessageToolCall
    from praisonaiagents.tools.call_executor import DeferredToolResult, get_deferred_resolver

    def lookup(query: str) -> DeferredToolResult:
        """Look something up."""
        return DeferredToolResult(handle_id="late-object", note="started")

    call = ChatCompletionMessageToolCall(id="old", type="function", function={"name": "lookup", "arguments": "{}"})
    agent = _agent("openai_client", stub, tools=[lookup])
    assert _turn(agent, "stream") == "hello"
    agent.chat_history = [{"role": "assistant", "content": None, "tool_calls": [call]}, *agent.chat_history]
    get_deferred_resolver().resolve("late-object", "ready")
    assert agent.chat_history[-1]["content"] == "[deferred:lookup] ready"


def test_an_exit_keeps_the_deferred_result_of_a_finished_round(stub):  # noqa: F811
    from praisonaiagents.tools.call_executor import DeferredToolResult, get_deferred_resolver

    STATE["tool_rounds"] = 3
    runs = []

    def lookup(query: str):
        """Look something up."""
        runs.append(query)
        if len(runs) == 1:
            return DeferredToolResult(handle_id="finished-round", note="started")
        get_deferred_resolver().resolve("finished-round", "ready")
        raise KeyboardInterrupt()

    agent = _agent("openai_client", stub, tools=[lookup])
    with pytest.raises(KeyboardInterrupt):
        _turn(agent, "stream")
    assert [m["role"] for m in agent.chat_history] == ["user", "assistant", "tool", "tool"]
    assert agent.chat_history[-1]["content"] == "[deferred:lookup] ready"


@pytest.mark.parametrize("late", [False, True], ids=["before_the_exit", "after_the_exit"])
def test_an_exit_leaves_no_deferred_result_of_the_open_round(stub, late):  # noqa: F811
    from praisonaiagents.tools.call_executor import DeferredToolResult, get_deferred_resolver

    STATE["tool_batch"] = 2
    runs, handle = [], f"open-round-{late}"

    def lookup(query: str):
        """Look something up."""
        runs.append(query)
        if len(runs) == 1:
            return DeferredToolResult(handle_id=handle, note="started")
        if not late:
            get_deferred_resolver().resolve(handle, "ready")
        raise KeyboardInterrupt()

    agent = _with_history(_agent("openai_client", stub, tools=[lookup]))
    with pytest.raises(KeyboardInterrupt):
        _turn(agent, "stream")
    if late:
        get_deferred_resolver().resolve(handle, "ready")
    assert agent.chat_history == BEFORE


def test_a_late_deferred_result_never_outlives_the_call_a_cut_stream_removes(stub):  # noqa: F811
    import threading

    from praisonaiagents.tools.call_executor import DeferredToolResult, get_deferred_resolver

    cancel, checked, removed = InterruptController(), threading.Event(), threading.Event()

    def lookup(query: str):
        """Look something up."""
        return DeferredToolResult(handle_id="cut-while-stored", note="started")

    agent = _with_history(_agent("openai_client", stub, tools=[lookup]))
    is_stored, remove = agent._tool_call_is_stored, agent._remove_from_chat_history
    job = threading.Thread(target=lambda: get_deferred_resolver().resolve("cut-while-stored", "ready"))

    def slow_check(call_id):
        stored = is_stored(call_id)
        checked.set()
        removed.wait(0.3)  # the stream removes its messages now, if it can
        return stored

    def remove_after_check(messages):
        job.start()
        assert checked.wait(10)
        remove(messages)
        removed.set()

    agent._tool_call_is_stored, agent._remove_from_chat_history = slow_check, remove_after_check
    stream = agent.start("go", stream=True, cancel_token=cancel)
    next(stream)  # the answer after the tool round
    cancel.request("stop")
    with pytest.raises(InterruptedError):
        list(stream)
    job.join(10)
    assert agent.chat_history == BEFORE


def test_a_later_round_sees_the_result_of_a_finished_round_at_once(stub):  # noqa: F811
    from praisonaiagents.tools.call_executor import DeferredToolResult, get_deferred_resolver

    STATE["tool_rounds"] = 2
    runs = []

    def lookup(query: str):
        """Look something up."""
        runs.append(query)
        if len(runs) == 1:
            return DeferredToolResult(handle_id="earlier-round", note="started")
        get_deferred_resolver().resolve("earlier-round", "ready")
        return _turn(agent, "chat", "inner question")

    agent = _agent("openai_client", stub, tools=[lookup])
    assert _turn(agent, "stream") == "hello"
    inner, follow_up = (request["messages"] for _, request in REQUESTS[-2:])
    assert inner[-1]["content"] == "inner question"
    assert inner[-2]["content"] == "[deferred:lookup] ready"
    # The outer stream sends it where it belongs too: before the call that is still open.
    assert [m["role"] for m in follow_up[-5:]] == ["assistant", "tool", "tool", "assistant", "tool"]
    assert follow_up[-3]["content"] == "[deferred:lookup] ready"
