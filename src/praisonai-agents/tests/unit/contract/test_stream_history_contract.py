"""A stream owns only the history entries it added: another turn may use the agent meanwhile."""

import pytest

from praisonaiagents.agent.interrupt import InterruptController
from praisonaiagents.config.feature_configs import ExecutionConfig
from praisonaiagents.errors import BudgetExceededError
from praisonaiagents.hooks import before_model
from tests.unit.contract.test_chat_path_contract import (  # noqa: F401  (fixture)
    REQUESTS, STATE, _agent, _turn, stub,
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
                        lambda role, content, *a, **k: role == "user" and stored.append(content))
    agent.steer("focus on cost")
    assert _turn(agent, "stream") == "hello"
    assert len(stored) == 3 and stored[0] == "go" and "focus on cost" in stored[1], stored
    assert stored[2] == "inner question" and "focus on cost" in str(REQUESTS[1])
