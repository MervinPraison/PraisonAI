"""Regression tests for:
1. DNS / unreachable failure fast-switching to fallback_models instead of burning 300s network_retry_budget.
2. LiteLLM mid-read continuation errors preserving partial streamed turns in chat_history.
3. Pre-request budget estimate checks before streamed continuations (OpenAI native & LiteLLM).
4. Round-1 LiteLLM streaming hiding plain-text tool calls consistently with follow-up rounds.
"""

import asyncio
import logging
import socket
import warnings
from types import SimpleNamespace

import pytest

pytest.importorskip("litellm")

from praisonaiagents import Agent, BudgetExceededError, ExecutionConfig
from praisonaiagents.llm import llm as llm_module
from praisonaiagents.llm.llm import LLM, _bind_next_model
from praisonaiagents.streaming.events import StreamEventType
from tests.unit.contract import test_chat_path_contract as server
from tests.unit.contract.test_chat_path_contract import (  # noqa: F401
    REQUESTS,
    _agent,
    _turn,
    stub,
)


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def _wrapped_dns_error():
    try:
        raise socket.gaierror(-3, "Temporary failure in name resolution")
    except socket.gaierror as cause:
        try:
            raise Exception("Connection error.") from cause
        except Exception as wrapped:
            return wrapped


def _bare_dns_error():
    return socket.gaierror(-3, "Temporary failure in name resolution")


def _chunk(content=None, finish=None, tool_calls=None, usage=None):
    delta = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=delta, finish_reason=finish)],
        usage=usage,
    )


# ---------------------------------------------------------------------------
# 1. DNS failure fast-switch when fallback model is available
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("error_factory", [_wrapped_dns_error, _bare_dns_error], ids=["wrapped", "bare"])
def test_unreachable_retry_delay_yields_when_next_model_available(error_factory):
    llm = LLM(model="openai/primary", api_key="k", network_retry_budget=300)
    err = error_factory()
    # Without a fallback binding, the 300s network retry budget applies.
    assert llm._unreachable_retry_delay(err, {}) == 2.0
    # With a fallback binding for this LLM, it yields None so fallback takes over promptly.
    with _bind_next_model(llm, lambda e: True):
        assert llm._unreachable_retry_delay(err, {}) is None
    # Another LLM instance is unaffected.
    other = LLM(model="openai/other", api_key="k", network_retry_budget=300)
    with _bind_next_model(llm, lambda e: True):
        assert other._unreachable_retry_delay(err, {}) == 2.0


@pytest.mark.parametrize("error_factory", [_wrapped_dns_error, _bare_dns_error], ids=["wrapped", "bare"])
@pytest.mark.parametrize("mode", ["chat", "achat", "stream"])
def test_dns_failure_switches_to_fallback_without_300s_wait(stub, monkeypatch, error_factory, mode):  # noqa: F811
    import litellm

    sleeps = []
    now = [1000.0]

    def fake_monotonic():
        return now[0]

    def fake_sleep(s):
        sleeps.append(s)
        now[0] += s

    async def fake_asleep(s):
        fake_sleep(s)

    monkeypatch.setattr(llm_module.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(llm_module.time, "sleep", fake_sleep)
    monkeypatch.setattr(llm_module.asyncio, "sleep", fake_asleep)

    orig_completion = litellm.completion
    orig_acompletion = litellm.acompletion

    def fail_primary(*args, **kwargs):
        if str(kwargs.get("model", "")).endswith("primary"):
            raise error_factory()
        return orig_completion(*args, **kwargs)

    async def afail_primary(*args, **kwargs):
        if str(kwargs.get("model", "")).endswith("primary"):
            raise error_factory()
        return await orig_acompletion(*args, **kwargs)

    monkeypatch.setattr(litellm, "completion", fail_primary)
    monkeypatch.setattr(litellm, "acompletion", afail_primary)

    agent = Agent(
        name="dns-fb",
        instructions="x",
        output="silent",
        llm={"model": "openai/primary", "base_url": stub, "api_key": "sk-local-fake"},
        fallback_models=["openai/backup"],
    )
    answer = _turn(agent, mode, "go")
    assert answer == "hello"
    # Must not burn the 300s network_retry_budget (which starts at 2s, 4s, 8s, ...).
    assert sum(sleeps) <= 2.0
    assert all(s <= 1.0 for s in sleeps)


# ---------------------------------------------------------------------------
# 2. LiteLLM mid-read continuation error preserves turn in chat_history
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("partial_chunks", [[], ["two, "]], ids=["zero-chunks", "partial-chunk"])
def test_litellm_mid_read_continuation_error_preserves_turn_and_history(
    stub, monkeypatch, caplog, partial_chunks  # noqa: F811
):
    call_count = 0

    def fake_completion(self, **params):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return iter([_chunk("one, "), _chunk(finish="length")])

        def broken_continuation():
            for piece in partial_chunks:
                yield _chunk(piece)
            raise RuntimeError("socket dropped mid-continuation")

        return broken_continuation()

    monkeypatch.setattr(LLM, "_completion_with_retry", fake_completion)
    agent = _agent("litellm_chat", stub)

    with caplog.at_level(logging.WARNING):
        answer = _turn(agent, "stream", "go")

    expected = "one, " + "".join(partial_chunks)
    assert answer == expected
    assert call_count == 2
    assert agent.last_stop_reason == "length_truncated"
    assert [(m["role"], m["content"]) for m in agent.chat_history] == [
        ("user", "go"),
        ("assistant", expected),
    ]
    assert any("Could not continue the cut answer" in r.message for r in caplog.records)


def test_litellm_mid_read_continuation_budget_error_still_raises(stub, monkeypatch):  # noqa: F811
    call_count = 0

    def fake_completion(self, **params):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return iter([_chunk("one, "), _chunk(finish="length")])

        def over_budget_stream():
            yield _chunk("two")
            raise BudgetExceededError("over budget", budget_type="cost", limit=0.05, used=0.06)

        return over_budget_stream()

    monkeypatch.setattr(LLM, "_completion_with_retry", fake_completion)
    agent = _agent("litellm_chat", stub)

    with pytest.raises(BudgetExceededError):
        _turn(agent, "stream", "go")


# ---------------------------------------------------------------------------
# 3. Streamed continuations check pre-request budget estimate
# ---------------------------------------------------------------------------


@pytest.fixture
def cut_parts(monkeypatch):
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
                '"created_at": 0, "incomplete_details": {"reason": "max_output_tokens"}, "status": "incomplete"',
            )
        return send(handler, status, body, *args)

    monkeypatch.setattr(server, "_chat_reply", cut_chat_reply)
    monkeypatch.setattr(server, "_responses_output", cut_responses_output)
    monkeypatch.setattr(server._Handler, "_send", cut_send)
    return texts


@pytest.mark.parametrize("with_tool", [False, True])
def test_openai_stream_continuation_checks_pre_request_budget_estimate(
    stub, cut_parts, monkeypatch, with_tool  # noqa: F811
):
    cut_parts[:] = ["one, ", "two."]

    def lookup(query: str) -> str:
        """Look something up."""
        return "found it"

    agent = _agent(
        "openai_client",
        stub,
        execution=ExecutionConfig(max_budget=0.05),
        **({"tools": [lookup]} if with_tool else {}),
    )
    # Part 1 (or tool + part 1) spends 0.03 (< 0.05 so already-spent check alone passes),
    # while the next continuation request is estimated at 0.03 (0.03 + 0.03 >= 0.05).
    per_call_cost = 0.015 if with_tool else 0.03
    monkeypatch.setattr(agent, "_calculate_llm_cost", lambda *a, **k: per_call_cost)
    monkeypatch.setattr(agent, "_estimate_min_call_cost", lambda *a, **k: 0.03)

    ended = []
    agent.stream_emitter.add_callback(lambda event: ended.append(event.type == StreamEventType.STREAM_END))

    expected_requests = 2 if with_tool else 1
    with pytest.raises(BudgetExceededError, match="would exceed budget before call"):
        _turn(agent, "stream", "go")

    assert len(REQUESTS) == expected_requests
    assert ended and ended[-1]


@pytest.mark.parametrize(
    "route,with_tool",
    [
        ("litellm_chat", False),
        ("litellm_chat", True),
        ("litellm_responses", False),
    ],
)
def test_litellm_stream_continuation_checks_pre_request_budget_estimate(
    stub, cut_parts, monkeypatch, route, with_tool  # noqa: F811
):
    cut_parts[:] = ["one, ", "two."]

    def lookup(query: str) -> str:
        """Look something up."""
        return "found it"

    agent = _agent(
        route,
        stub,
        execution=ExecutionConfig(max_budget=0.05),
        **({"tools": [lookup]} if with_tool else {}),
    )
    per_call_cost = 0.015 if with_tool else 0.03
    monkeypatch.setattr(agent, "_calculate_llm_cost", lambda *a, **k: per_call_cost)
    monkeypatch.setattr(agent, "_estimate_min_call_cost", lambda *a, **k: 0.03)

    expected_requests = 2 if with_tool else 1
    with pytest.raises(BudgetExceededError, match="would exceed budget before call"):
        _turn(agent, "stream", "go")

    assert len(REQUESTS) == expected_requests


# ---------------------------------------------------------------------------
# 4. First streamed LiteLLM round hides plain-text tool calls
# ---------------------------------------------------------------------------


def test_litellm_round_1_hides_tagged_text_tool_call(monkeypatch):
    llm = LLM(model="openai/qwen3", api_key="k")
    rounds = [
        [
            _chunk("Checking. <too"),
            _chunk('l_call>{"name": "lookup", "arguments": {"n": 1}}</tool'),
            _chunk("_call>"),
            _chunk(finish="stop"),
        ],
        [_chunk("All done."), _chunk(finish="stop")],
    ]
    monkeypatch.setattr(LLM, "_completion_with_retry", lambda self, **p: iter(rounds.pop(0)))

    ran = []

    def lookup(n: int) -> str:
        """Look up n."""
        ran.append(n)
        return f"val-{n}"

    pieces = list(
        llm.get_response_stream(
            "go",
            tools=[lookup],
            execute_tool_fn=lambda name, args, *_: lookup(**args),
        )
    )
    output = "".join(pieces)
    assert ran == [1]
    assert "<tool_call>" not in output
    assert "lookup" not in output
    assert output == "Checking. All done."


def test_litellm_round_1_hides_bare_json_tool_call_on_local_model(monkeypatch):
    llm = LLM(model="ollama/qwen2.5", api_key="k")
    monkeypatch.setattr(LLM, "_supports_streaming_tools", lambda self: True)
    rounds = [
        [
            _chunk('{"name": "lookup", '),
            _chunk('"arguments": {"n": 7}}'),
            _chunk(finish="stop"),
        ],
        [_chunk("Result is 7."), _chunk(finish="stop")],
    ]
    monkeypatch.setattr(LLM, "_completion_with_retry", lambda self, **p: iter(rounds.pop(0)))

    ran = []

    def lookup(n: int) -> str:
        """Look up n."""
        ran.append(n)
        return f"val-{n}"

    pieces = list(
        llm.get_response_stream(
            "go",
            tools=[lookup],
            execute_tool_fn=lambda name, args, *_: lookup(**args),
        )
    )
    output = "".join(pieces)
    assert ran == [7]
    assert '{"name"' not in output
    assert output == "Result is 7."


def test_litellm_round_1_still_yields_plain_json_not_a_tool_call(monkeypatch):
    llm = LLM(model="ollama/qwen2.5", api_key="k")
    monkeypatch.setattr(LLM, "_supports_streaming_tools", lambda self: True)
    rounds = [
        [_chunk('{"answer": '), _chunk('42}'), _chunk(finish="stop")],
    ]
    monkeypatch.setattr(LLM, "_completion_with_retry", lambda self, **p: iter(rounds.pop(0)))

    ran = []

    def lookup(n: int) -> str:
        """Look up n."""
        ran.append(n)
        return f"val-{n}"

    pieces = list(
        llm.get_response_stream(
            "go",
            tools=[lookup],
            execute_tool_fn=lambda name, args, *_: lookup(**args),
        )
    )
    assert ran == []
    assert "".join(pieces) == '{"answer": 42}'

