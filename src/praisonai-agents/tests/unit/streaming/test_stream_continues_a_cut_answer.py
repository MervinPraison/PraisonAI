"""A streamed answer that hits the output-token limit is continued, or reported, as in ``chat()``.

Same routes and stub server as tests/unit/contract/test_chat_path_contract.py.
"""

import warnings
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import BaseModel

from praisonaiagents.config.feature_configs import ExecutionConfig
from praisonaiagents.errors import LLMError
from praisonaiagents.llm._continuation import CONTINUE_PROMPT, OutputContinuation, continue_cut_stream
from praisonaiagents.llm.llm import LLMResponseError
from tests.unit.contract import test_chat_path_contract as server
from tests.unit.contract.test_chat_path_contract import MODES, REQUESTS, ROUTES, USAGE_IN, USAGE_OUT, _agent, _turn

stub = server.stub

every_path = pytest.mark.parametrize("mode,route", [
    pytest.param(mode, route, id=f"{mode}-{route}") for mode in MODES for route in ROUTES])


@pytest.fixture(autouse=True)
def _quiet(monkeypatch):
    monkeypatch.delenv("PRAISONAI_PREFILL_BASE_URL", raising=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


@pytest.fixture
def parts(monkeypatch):
    """Answer with one of these texts per request; every text but the last is cut by the token limit."""
    texts, cut_now = [], []

    def next_text():
        text = texts.pop(0)
        cut_now[:] = [bool(texts)]
        return text

    chat_reply, responses_output, send = server._chat_reply, server._responses_output, server._Handler._send

    def cut_chat_reply(request):
        cut_now[:] = [False]
        message, finish = chat_reply(request)
        if message.get("tool_calls"):
            return message, finish
        message["content"] = next_text()
        return message, "length" if cut_now[0] else "stop"

    def cut_responses_output(request):
        cut_now[:] = [False]
        output = responses_output(request)
        if output[0]["type"] == "message":
            output[0]["content"][0]["text"] = next_text()
        return output

    def cut_send(handler, status, body, *args):
        if cut_now and cut_now[0] and '"object": "response"' in body:
            body = body.replace("response.completed", "response.incomplete").replace(
                '"created_at": 0, "status": "completed"',
                '"created_at": 0, "incomplete_details": {"reason": "max_output_tokens"}, "status": "incomplete"')
        return send(handler, status, body, *args)

    monkeypatch.setattr(server, "_chat_reply", cut_chat_reply)
    monkeypatch.setattr(server, "_responses_output", cut_responses_output)
    monkeypatch.setattr(server._Handler, "_send", cut_send)
    return texts


@every_path
@pytest.mark.parametrize("opt_in", [False, True])
def test_a_cut_answer_is_continued(stub, parts, mode, route, monkeypatch, opt_in):
    if opt_in:
        monkeypatch.setenv("PRAISONAI_PREFILL_BASE_URL", stub)
    parts[:] = ["one, ", "two, ", "three."]
    agent = _agent(route, stub)
    assert _turn(agent, mode) == "one, two, three."
    assert len(REQUESTS) == 3 and agent.last_stop_reason == "completed"
    if route == "openai_client" and opt_in:
        first = REQUESTS[0][1]
        assert "continue_final_message" not in first and "add_generation_prompt" not in first
        for (_, body), prefix in zip(REQUESTS[1:], ["one, ", "one, two, "], strict=True):
            assert body["messages"] == [*first["messages"], {"role": "assistant", "content": prefix}]
            assert body["continue_final_message"] is True
            assert body["add_generation_prompt"] is False
    else:
        assert str(REQUESTS[-1][1]).count(CONTINUE_PROMPT) == 2
    assert [(m["role"], m["content"]) for m in agent.chat_history] == [
        ("user", "go"), ("assistant", "one, two, three.")]
    assert (agent._total_tokens_in, agent._total_tokens_out) == (3 * USAGE_IN, 3 * USAGE_OUT)


@every_path
@pytest.mark.parametrize("limit,answer", [(1, "one, two, "), (False, "one, ")], ids=["one more", "off"])
def test_a_cut_at_the_limit_is_reported(stub, parts, mode, route, limit, answer):
    parts[:] = ["one, ", "two, ", "three."]
    agent = _agent(route, stub, execution=ExecutionConfig(output_continuation=limit))
    assert _turn(agent, mode) in (answer, answer.strip())  # chat() strips the answer
    assert len(REQUESTS) == 1 + limit
    assert agent.last_stop_reason == "length_truncated"
    parts[:] = ["whole."]
    assert _turn(agent, mode) == "whole." and agent.last_stop_reason == "completed"


@every_path
def test_a_cut_answer_after_a_tool_is_continued(stub, parts, mode, route):
    parts[:] = ["one, ", "two."]
    ran = []

    def lookup(query: str) -> str:
        """Look something up."""
        ran.append(query)
        return "found it"

    agent = _agent(route, stub, tools=[lookup])
    assert _turn(agent, mode) == "one, two."
    assert len(ran) == 1 and len(REQUESTS) == 3 and agent.last_stop_reason == "completed"
    assert [m["role"] for m in agent.chat_history] == ["user", "assistant", "tool", "assistant"]
    assert (agent._total_tokens_in, agent._total_tokens_out) == (3 * USAGE_IN, 3 * USAGE_OUT)


@pytest.mark.parametrize("route", ["litellm_chat", "litellm_responses"])
def test_a_cut_answer_of_a_server_that_cannot_stream_is_continued(stub, parts, monkeypatch, route):
    from praisonaiagents.llm.llm import LLM

    monkeypatch.setattr(LLM, "_supports_streaming_tools", lambda self: False)
    parts[:] = ["one, ", "two."]

    def lookup(query: str) -> str:
        """Look something up."""
        return "found it"

    agent = _agent(route, stub, tools=[lookup])
    assert _turn(agent, "stream") == "one, two."
    assert agent.last_stop_reason == "completed"


@pytest.mark.parametrize("route", ROUTES)
def test_structured_output_is_not_continued(stub, parts, route):
    class Out(BaseModel):
        reply: str

    parts[:] = ['{"reply": "one', 'two"}']
    agent = _agent(route, stub)
    "".join(agent.iter_stream("go", output_json=Out))
    assert len(REQUESTS) == 1 and agent.last_stop_reason == "length_truncated"


@pytest.mark.parametrize("route", ROUTES)
def test_each_part_is_passed_on_before_the_next_request(stub, parts, route):
    parts[:] = ["one, ", "two."]
    stream = _agent(route, stub).iter_stream("go")
    assert next(stream) == "one, " and len(REQUESTS) == 1
    assert "".join(stream) == "two." and len(REQUESTS) == 2


def test_a_cut_tool_call_is_not_continued_and_streams_are_closed():
    from types import SimpleNamespace as NS

    closed = []

    def chunk(content=None, tool_calls=None, finish=None):
        return NS(choices=[NS(delta=NS(content=content, tool_calls=tool_calls), finish_reason=finish)])

    first = iter([chunk("I will look"), chunk(tool_calls=["half a call"]), chunk(finish="length")])
    assert len(list(continue_cut_stream(first, [], OutputContinuation(), None, closed.append))) == 3
    assert closed == [first]

    first, second = iter([chunk("a"), chunk(finish="length")]), iter([chunk("b"), chunk(finish="stop")])
    messages, sent = [{"role": "user", "content": "go"}], []
    chunks = continue_cut_stream(first, messages, OutputContinuation(), lambda m: sent.append(list(m)) or second, closed.append)
    assert [c.choices[0].delta.content for c in chunks] == ["a", None, "b", None]
    assert [m["role"] for m in sent[0]] == ["user", "assistant", "user"] and len(messages) == 1
    assert closed[1:] == [first, second]


@pytest.mark.parametrize("route", ROUTES)
def test_a_continuation_that_fails_keeps_what_was_shown(stub, parts, monkeypatch, route):
    monkeypatch.setenv("PRAISONAI_PREFILL_BASE_URL", stub)
    parts[:] = ["one, ", "two."]
    send = server._Handler._send

    def down_after_the_first(handler, status, body, *args):
        if len(REQUESTS) > 1:
            status, body = 400, '{"error": {"message": "server down", "type": "invalid_request_error"}}'
        return send(handler, status, body, *args)

    monkeypatch.setattr(server._Handler, "_send", down_after_the_first)
    agent = _agent(route, stub)
    assert _turn(agent, "stream") == "one, "
    assert agent.last_stop_reason == "length_truncated"
    assert len(REQUESTS) == 2


def test_native_stream_retries_rejected_prefill_once(stub, parts, monkeypatch):
    from praisonaiagents.hooks import before_model

    prepared = []

    @before_model
    def observe(request):
        prepared.append(len(REQUESTS))
        return request

    def reject_prefill(request):
        if request.get("continue_final_message"):
            return "unsupported continue_final_message"

    monkeypatch.setenv("PRAISONAI_PREFILL_BASE_URL", stub)
    monkeypatch.setattr(server, "_order_error", reject_prefill)
    agent = _agent("openai_client", stub, hooks=[observe])
    gate = Mock(wraps=agent._before_llm_gate)
    budget = Mock(wraps=agent._check_budget_before_request)
    monkeypatch.setattr(agent, "_before_llm_gate", gate)
    monkeypatch.setattr(agent, "_check_budget_before_request", budget)
    parts[:] = ["one, ", "two."]
    stream = agent.iter_stream("go")
    assert next(stream) == "one, "
    gate.reset_mock()
    budget.reset_mock()
    prepared.clear()
    assert "".join(stream) == "two."
    gate.assert_called_once()
    budget.assert_called_once()
    assert prepared == [1]
    assert len(REQUESTS) == 3
    assert REQUESTS[1][1]["continue_final_message"] is True
    retry = REQUESTS[2][1]
    assert retry["messages"] == [
        *REQUESTS[1][1]["messages"],
        {"role": "user", "content": CONTINUE_PROMPT},
    ]
    assert "continue_final_message" not in retry and "add_generation_prompt" not in retry
    assert (agent._total_tokens_in, agent._total_tokens_out) == (2 * USAGE_IN, 2 * USAGE_OUT)


def test_native_stream_hook_rewritten_prefix_falls_back_to_prompt(stub, parts, monkeypatch):
    monkeypatch.setenv("PRAISONAI_PREFILL_BASE_URL", stub)
    from praisonaiagents.hooks import before_model

    @before_model
    def rewrite(request):
        if request.messages and request.messages[-1].get("role") == "assistant":
            request.messages[-1]["content"] = request.messages[-1]["content"].replace("one", "ONE")
        return request

    agent = _agent("openai_client", stub, hooks=[rewrite])
    parts[:] = ["one, ", "two, ", "three."]
    assert _turn(agent, "stream") == "one, two, three."
    assert len(REQUESTS) == 3
    assert REQUESTS[1][1]["messages"][-2:] == [
        {"role": "assistant", "content": "ONE, "},
        {"role": "user", "content": CONTINUE_PROMPT},
    ]
    assert "continue_final_message" not in REQUESTS[1][1]
    assert "add_generation_prompt" not in REQUESTS[1][1]
    assert REQUESTS[2][1]["messages"][-2:] == [
        {"role": "user", "content": CONTINUE_PROMPT},
        {"role": "assistant", "content": "two, "},
    ]
    assert REQUESTS[2][1]["continue_final_message"] is True
    assert REQUESTS[2][1]["add_generation_prompt"] is False


def test_a_continuation_without_an_end_is_not_reported_as_cut(stub, parts, monkeypatch):
    from praisonaiagents.llm.llm import LLM

    parts[:] = ["one, ", "two."]
    complete = LLM._completion_with_retry

    def no_end_after_the_first(llm, **params):
        if not REQUESTS:
            return complete(llm, **params)
        delta = SimpleNamespace(content="two", tool_calls=None)
        return iter([SimpleNamespace(choices=[SimpleNamespace(delta=delta, finish_reason=None)], usage=None)])

    monkeypatch.setattr(LLM, "_completion_with_retry", no_end_after_the_first)
    agent = _agent("litellm_chat", stub)
    try:
        _turn(agent, "stream")
    except (LLMResponseError, LLMError, RuntimeError):  # an incomplete stream may be raised
        pass
    assert agent.last_stop_reason != "length_truncated"


@pytest.mark.parametrize("with_tool", [False, True])
def test_a_native_continuation_without_an_end_is_reported_as_a_lost_stream(stub, parts, monkeypatch, with_tool):
    parts[:] = ["one, ", "two."]
    last_request = 3 if with_tool else 2
    send = server._Handler._send

    def no_end_on_the_last(handler, status, body, *args):
        if len(REQUESTS) == last_request:
            body = body.replace('"finish_reason": "stop"', '"finish_reason": null')
        return send(handler, status, body, *args)

    def lookup(query: str) -> str:
        """Look something up."""
        return "found it"

    monkeypatch.setattr(server._Handler, "_send", no_end_on_the_last)
    agent = _agent("openai_client", stub, **({"tools": [lookup]} if with_tool else {}))
    try:
        _turn(agent, "stream")
    except (LLMResponseError, LLMError, RuntimeError):  # an incomplete stream may be raised
        pass
    assert len(REQUESTS) == last_request
    assert agent.last_stop_reason != "length_truncated"


@pytest.mark.parametrize("with_tool", [False, True])
def test_a_budget_stop_before_a_continuation_still_ends_the_stream(stub, parts, monkeypatch, with_tool):
    from praisonaiagents.errors import BudgetExceededError
    from praisonaiagents.streaming.events import StreamEventType

    parts[:] = ["one, ", "two."]

    def lookup(query: str) -> str:
        """Look something up."""
        return "found it"

    agent = _agent("openai_client", stub, **({"tools": [lookup]} if with_tool else {}))
    last_request = 2 if with_tool else 1
    ended = []
    agent.stream_emitter.add_callback(lambda event: ended.append(event.type == StreamEventType.STREAM_END))

    def over_on_the_cut_part(*args, **kwargs):
        if len(REQUESTS) == last_request:
            raise BudgetExceededError("c", 2.0, 1.0)

    monkeypatch.setattr(agent, "_record_model_llm_usage", over_on_the_cut_part)
    with pytest.raises(BudgetExceededError):
        _turn(agent, "stream")
    assert len(REQUESTS) == last_request
    assert ended and ended[-1]


def test_a_continuation_after_a_tool_reports_the_usage_of_every_part(stub, parts, monkeypatch):
    parts[:] = ["one, ", "two."]

    def lookup(query: str) -> str:
        """Look something up."""
        return "found it"

    agent = _agent("openai_client", stub, tools=[lookup])
    reported = []
    notify = agent._notify_llm

    def record(event, **details):
        if event == "llm_end":
            reported.append((details["tokens_in"], details["tokens_out"]))
        return notify(event, **details)

    monkeypatch.setattr(agent, "_notify_llm", record)
    assert _turn(agent, "stream") == "one, two."
    assert reported[-1] == (2 * USAGE_IN, 2 * USAGE_OUT)


def test_a_responses_continuation_lost_midway_is_raised(stub, parts, monkeypatch):
    from praisonaiagents.llm.llm import LLM

    parts[:] = ["one, ", "two."]
    stream = LLM._stream_responses_api_events

    def lost_after_the_first(llm, params, **kwargs):
        if not REQUESTS:
            return (yield from stream(llm, params, **kwargs))
        kwargs["on_text_delta"]()
        yield "tw"
        raise RuntimeError("connection lost")

    monkeypatch.setattr(LLM, "_stream_responses_api_events", lost_after_the_first)
    agent = _agent("litellm_responses", stub)
    with pytest.raises(RuntimeError, match="connection lost"):
        _turn(agent, "stream")


def test_native_stream_tool_after_prefill(stub, monkeypatch):
    monkeypatch.setenv("PRAISONAI_PREFILL_BASE_URL", stub + "/")
    chat_reply = server._chat_reply

    def reply(request):
        if len(REQUESTS) == 1:
            return {"role": "assistant", "content": "Thinking: "}, "length"
        message, finish = chat_reply(request)
        message["content"] = "calling tool" if message.get("tool_calls") else "done"
        return message, finish

    def lookup(query: str) -> str:
        """Look something up."""
        return "found"

    monkeypatch.setattr(server, "_chat_reply", reply)
    agent = _agent("openai_client", stub, tools=[lookup])
    list(agent.iter_stream("go"))
    (_, first), (_, second), (_, third) = REQUESTS
    assert second["continue_final_message"] is True
    assert third["messages"][:-2] == first["messages"]
    assert third["messages"][-2]["content"] == "Thinking: calling tool"
    assert third["messages"][-2]["tool_calls"] and third["messages"][-1]["role"] == "tool"
    assert "continue_final_message" not in third and "add_generation_prompt" not in third
    assert agent.chat_history[-1]["content"] == "done"
