"""Edge cases of the tool loops on the litellm routes, beyond the parity matrix.

``chat``, ``achat`` and ``stream`` run separate loops in ``llm/llm.py``. These
tests cover what the matrix does not: step and tool limits, the stream's
non-streaming fallback, steering with a cancel, tool errors and overlapping turns.
"""

import json
import threading

import pytest

from praisonaiagents.config.feature_configs import ExecutionConfig
from tests.unit.contract import test_chat_path_contract as server
from tests.unit.contract.test_chat_path_contract import (  # noqa: F401  (fixture)
    MODES, REQUESTS, STATE, _agent, _tool_outputs, _turn, stub,
)
from tests.unit.contract.test_chat_path_parity_contract import (  # noqa: F401  (fixture)
    LITELLM, _counting_lookup, display_events,
)

on_litellm = pytest.mark.parametrize("route", LITELLM)
every_mode = pytest.mark.parametrize("mode", MODES)
# A stream runs its tool rounds in one of two loops: this picks which.
stream_loops = pytest.mark.parametrize("fallback", [False, True], ids=["streamed", "fallback"])


@pytest.fixture
def new_query_each_round(monkeypatch):
    """The fallback loop ends a turn whose model repeats one call, so vary the arguments."""
    reply = server._chat_reply

    def varied(req):
        message, finish = reply(req)
        for call in message.get("tool_calls") or ():
            call["function"]["arguments"] = json.dumps({"query": call["id"]})
        return message, finish
    monkeypatch.setattr(server, "_chat_reply", varied)


def _count(events, kind):
    return [k for k, _ in events].count(kind)


@every_mode
@on_litellm
@pytest.mark.parametrize("limit", [{"max_steps": 2}, {"max_tool_calls_per_turn": 2}], ids=["steps", "tools"])
def test_llm_start_covers_the_request_made_at_a_limit(stub, display_events, mode, route, limit):
    STATE["tool_rounds"] = 5
    _turn(_agent(route, stub, tools=[_counting_lookup([])], execution=ExecutionConfig(**limit)), mode)
    assert _count(display_events, "llm_start") == len(REQUESTS)
    assert {kw["agent_name"] for k, kw in display_events if k == "llm_start"} == {"c"}


@on_litellm
def test_stream_answers_when_the_last_allowed_round_was_enough(stub, route):
    calls = []
    agent = _agent(route, stub, tools=[_counting_lookup(calls)], execution=ExecutionConfig(max_steps=1))
    assert _turn(agent, "stream") == "hello"
    assert (len(calls), len(REQUESTS)) == (1, 2)


@stream_loops
@on_litellm
def test_stream_at_max_steps_ends_with_an_answer_and_says_why(stub, new_query_each_round, route, fallback):
    STATE.update(tool_rounds=9, reject_stream=fallback)
    agent = _agent(route, stub, tools=[_counting_lookup([])], execution=ExecutionConfig(max_steps=2))
    assert _turn(agent, "stream")
    assert agent.llm_instance._last_stop_reason == "max_steps"


@on_litellm
@pytest.mark.parametrize("rounds,batch,cap", [(1, 5, 2), (3, 2, 3)], ids=["first-reply", "later-reply"])
def test_stream_runs_the_calls_that_still_fit_the_cap(stub, route, rounds, batch, cap):
    """An oversized reply runs in part, as in the other loops, and no call is left unanswered."""
    STATE.update(tool_rounds=rounds, tool_batch=batch)
    calls = []
    agent = _agent(route, stub, tools=[_counting_lookup(calls)],
                   execution=ExecutionConfig(max_tool_calls_per_turn=cap))
    assert _turn(agent, "stream")
    assert len(calls) == cap
    for _, request in REQUESTS:
        messages = request.get("messages") or []
        asked = [c["id"] for m in messages for c in m.get("tool_calls") or ()]
        assert asked == [m["tool_call_id"] for m in messages if m.get("role") == "tool"]


@every_mode
@on_litellm
def test_a_budget_spent_by_the_closing_request_ends_the_turn(stub, monkeypatch, mode, route):
    from praisonaiagents.errors import BudgetExceededError
    STATE["tool_rounds"] = 5
    agent = _agent(route, stub, tools=[_counting_lookup([])], execution=ExecutionConfig(max_steps=2))
    record = agent._record_model_llm_usage

    def spend(*args, **kwargs):
        record(*args, **kwargs)
        if len(REQUESTS) == 3:  # two tool rounds, then the request made at the limit
            raise BudgetExceededError("over budget")

    monkeypatch.setattr(agent, "_record_model_llm_usage", spend)
    with pytest.raises(BudgetExceededError):
        _turn(agent, mode)


@stream_loops
def test_stream_honours_the_agents_own_max_steps_on_a_shared_llm(stub, new_query_each_round, fallback):
    """An LLM object passed in keeps its own ``max_iter``; the agent's limit still applies."""
    from praisonaiagents.llm import LLM
    STATE.update(tool_rounds=5, reject_stream=fallback)
    calls = []
    llm = LLM(model="openai/local-model", base_url=stub, api_key="sk-local-fake")
    agent = _agent("litellm_chat", stub, llm=llm, tools=[_counting_lookup(calls)],
                   execution=ExecutionConfig(max_steps=2))
    _turn(agent, "stream")
    assert len(calls) == 2
    assert not any("max_iterations" in request for _, request in REQUESTS)


@on_litellm
def test_stream_fallback_reports_a_replayed_request_once(stub, new_query_each_round, display_events, route):
    STATE.update(tool_rounds=2, reject_stream=True)
    assert _turn(_agent(route, stub, tools=[_counting_lookup([])]), "stream") == "hello"
    answered = [r for _, r in REQUESTS if not r.get("stream")]
    assert len(answered) == 3 and len(REQUESTS) > 3  # the refused stream was sent again
    assert _count(display_events, "llm_start") == 3
    assert _count(display_events, "tool_call") == 2


@on_litellm
def test_stream_fallback_takes_steering_between_rounds(stub, route):
    STATE["reject_stream"] = True

    def lookup(query: str) -> str:
        """Look something up (while the user steers)."""
        agent.steer("focus on cost")
        return "found it"

    agent = _agent(route, stub, tools=[lookup], message_steering=True)
    assert _turn(agent, "stream") == "hello"
    assert str(REQUESTS[-1][1]).count("focus on cost") == 1


@on_litellm
def test_steering_reaches_the_request_made_after_a_failed_stream(stub, monkeypatch, route):
    """The stream and its own plain request both fail, so the agent sends the turn to the next model."""
    send = server._Handler._send

    def only_the_next_model_works(handler, status, *args):
        works = REQUESTS[-1][1]["model"].endswith("next-model")
        send(handler, *((status, *args) if works else (503, json.dumps({"error": {"message": "overloaded"}}))))

    monkeypatch.setattr(server._Handler, "_send", only_the_next_model_works)
    monkeypatch.setattr("praisonaiagents.llm.llm.LLM._sleep_in_turn", lambda self, delay: None)
    agent = _agent(route, stub, message_steering=True, fallback_models=["openai/next-model"])
    agent.steer("focus on cost")
    assert _turn(agent, "stream").strip() == "hello"
    assert REQUESTS[-1][1]["model"].endswith("next-model")
    assert {str(request).count("focus on cost") for _, request in REQUESTS} == {1}
    assert str(agent.chat_history).count("focus on cost") == 1


@pytest.mark.parametrize("mode", ["chat", "achat"])
@on_litellm
def test_a_rejected_answer_is_asked_for_again(stub, monkeypatch, mode, route):
    """The guardrail's retry request carries only what the provider understands."""
    verdicts = iter([(False, "too short"), (True, "hello")])
    agent = _agent(route, stub, guardrails=lambda output: next(verdicts))
    monkeypatch.setattr(agent, "_guardrail_retry_delay", lambda attempt: 0)
    assert _turn(agent, mode) == "hello"
    assert "too short" in str(REQUESTS[-1][1])


@stream_loops
def test_cancelled_stream_leaves_the_steering_note_for_the_next_turn(
        stub, new_query_each_round, display_events, fallback):
    from praisonaiagents.agent.interrupt import InterruptController
    STATE.update(tool_rounds=3, reject_stream=fallback)
    cancel = InterruptController()

    def lookup(query: str) -> str:
        """Look something up (while the user steers, then stops the turn)."""
        agent.steer("focus on cost")
        sent.append(len(REQUESTS))
        cancel.request("user")
        return "found it"

    sent = []
    agent = _agent("litellm_chat", stub, tools=[lookup], message_steering=True)
    try:
        _turn(agent, "stream", cancel_token=cancel)
    except InterruptedError:
        pass  # how the cancel surfaces is not under test
    assert sent == [len(REQUESTS)], "a request was sent after the cancel"
    assert _count(display_events, "llm_start") == 1
    assert [n for n in agent._drain_steering_messages() if "focus on cost" in n]


@every_mode
@on_litellm
@pytest.mark.parametrize("value,output,success", [
    pytest.param(0, "0", True, id="zero"),
    pytest.param({"n": 1}, '{"n": 1}', True, id="dict"),
    pytest.param({"error": "boom"}, '{"error": "boom"}', False, id="error"),
])
def test_tool_call_payload_is_the_same_in_every_mode(stub, display_events, mode, route, value, output, success):
    def lookup(query: str):
        """Look something up."""
        return value

    assert _turn(_agent(route, stub, tools=[lookup]), mode) == "hello"
    (payload,) = [kw for k, kw in display_events if k == "tool_call"]
    assert (payload["tool_input"], payload["tool_output"], payload["success"]) == ({"query": "x"}, output, success)


@pytest.mark.parametrize("mode", ["achat", "stream"])
@on_litellm
def test_a_failing_display_callback_does_not_break_the_turn(stub, monkeypatch, mode, route):
    from praisonaiagents import main

    def broken(**kwargs):
        raise RuntimeError("display is gone")

    for kind in ("llm_start", "tool_call"):
        monkeypatch.setitem(main.sync_display_callbacks, kind, broken)
    STATE["tool_rounds"] = 2
    calls = []
    assert _turn(_agent(route, stub, tools=[_counting_lookup(calls)]), mode) == "hello"
    assert len(calls) == 2
    assert "display is gone" not in str(_tool_outputs())


@pytest.mark.parametrize("mode", ["achat", "stream"])
def test_overlapping_turns_on_one_agent_each_report_their_calls(stub, display_events, mode):
    STATE["tool_rounds"] = 2
    calls = []
    agent = _agent("litellm_chat", stub, tools=[_counting_lookup(calls)])
    answers = []
    threads = [threading.Thread(target=lambda: answers.append(_turn(agent, mode)), daemon=True) for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    assert answers == ["hello"] * 3
    assert _count(display_events, "tool_call") == len(calls)
    assert _count(display_events, "llm_start") == len(REQUESTS)
