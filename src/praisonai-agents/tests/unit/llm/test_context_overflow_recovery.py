"""Reactive recovery after a provider context-overflow rejection (issue #5811)."""

import asyncio
from collections import defaultdict
from unittest.mock import MagicMock, patch

import pytest

from praisonaiagents.compaction import ContextCompactor
from praisonaiagents.llm.llm import LLM


class ContextWindowExceededError(Exception):
    pass


def _fake_provider(limit, calls):
    """A provider that rejects any request whose prompt exceeds ``limit`` tokens."""
    counter = ContextCompactor()

    def respond(kwargs):
        tokens = counter.count_total_tokens(kwargs["messages"])
        calls.append(tokens)
        if tokens > limit:
            raise ContextWindowExceededError(
                f"prompt is too long: {tokens} tokens > {limit} maximum"
            )
        return {"choices": [{"message": {"content": "ok"}}]}

    return respond


def _llm(monkeypatch):
    llm = LLM(model="custom/test-model", api_key="test")
    llm.verbose = False
    monkeypatch.setattr(llm, "_supports_responses_api", lambda: False)
    return llm


def _long_history(turns=40):
    history = []
    for i in range(turns):
        history.append({"role": "user", "content": f"question {i} " + "x " * 200})
        history.append({"role": "assistant", "content": f"answer {i} " + "y " * 200})
    return history


def test_get_response_recovers_after_provider_overflow(monkeypatch):
    llm = _llm(monkeypatch)
    calls = []
    provider = _fake_provider(limit=3000, calls=calls)
    monkeypatch.setattr(llm, "_call_with_retry", lambda _fn, **kw: provider(kw))

    with patch(
        "praisonaiagents.llm.llm._get_display_functions",
        return_value=defaultdict(MagicMock),
    ):
        result = llm.get_response(
            prompt="final question",
            system_prompt="You are helpful.",
            chat_history=_long_history(),
            stream=False,
            verbose=False,
        )

    assert result == "ok"
    assert len(calls) >= 2
    assert calls[-1] <= 3000 < calls[0]


def test_async_completion_recovers_after_provider_overflow(monkeypatch):
    llm = _llm(monkeypatch)
    calls = []
    provider = _fake_provider(limit=3000, calls=calls)

    async def fake_call(_fn, **kw):
        return provider(kw)

    monkeypatch.setattr(llm, "_call_with_retry_async", fake_call)
    messages = [{"role": "system", "content": "sys"}] + _long_history() + [
        {"role": "user", "content": "final question"}
    ]

    response = asyncio.run(llm._acompletion_with_retry(model="m", messages=messages))

    assert response["choices"][0]["message"]["content"] == "ok"
    assert calls[-1] <= 3000 < calls[0]
    assert messages[-1] == {"role": "user", "content": "final question"}


def test_overflow_still_raises_when_prompt_cannot_shrink(monkeypatch):
    llm = _llm(monkeypatch)
    calls = []
    provider = _fake_provider(limit=10, calls=calls)
    monkeypatch.setattr(llm, "_call_with_retry", lambda _fn, **kw: provider(kw))
    messages = [{"role": "user", "content": "a single huge prompt " * 100}]

    with pytest.raises(ContextWindowExceededError):
        llm._completion_with_retry(model="m", messages=messages)

    assert len(calls) == 1  # nothing to shrink -> no wasted retries


def test_overflow_retries_are_bounded(monkeypatch):
    llm = _llm(monkeypatch)
    calls = []
    provider = _fake_provider(limit=1, calls=calls)
    monkeypatch.setattr(llm, "_call_with_retry", lambda _fn, **kw: provider(kw))
    messages = _long_history() + [{"role": "user", "content": "final"}]

    with pytest.raises(ContextWindowExceededError):
        llm._completion_with_retry(model="m", messages=messages)

    assert len(calls) <= 4  # initial attempt + at most 3 shrink steps


def test_shrink_to_fit_keeps_current_turn_and_tool_pairs():
    big = "z" * 20000
    messages = [
        {"role": "system", "content": "sys"},
        *_long_history(5),
        {"role": "user", "content": "read the file"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function",
             "function": {"name": "read", "arguments": "{}"}},
        ]},
        {"role": "tool", "tool_call_id": "c1", "content": big},
    ]
    compactor = ContextCompactor()
    before = compactor.count_total_tokens(messages)

    shrunk = compactor.shrink_to_fit(messages, before // 2)

    assert compactor.count_total_tokens(shrunk) < before
    assert shrunk[0]["role"] == "system"
    assert shrunk[1] == {"role": "user", "content": "read the file"}
    assert shrunk[2]["tool_calls"][0]["id"] == "c1"
    assert shrunk[3]["tool_call_id"] == "c1"
    assert "truncated" in shrunk[3]["content"]
    assert messages[-1]["content"] == big  # input not mutated


def test_native_agent_path_shrinks_without_context_manager():
    from praisonaiagents import Agent

    agent = Agent(name="t", instructions="Be helpful")
    assert agent.context_manager is None
    messages = [{"role": "system", "content": "sys"}] + _long_history() + [
        {"role": "user", "content": "final question"}
    ]
    compactor = ContextCompactor()
    before = compactor.count_total_tokens(messages)

    shrunk = agent._shrink_after_context_overflow(messages, "gpt-4o-mini")

    assert compactor.count_total_tokens(shrunk) <= before // 2
    assert shrunk[-1] == {"role": "user", "content": "final question"}


def test_shrink_to_fit_keeps_task_behind_tool_loop_user_messages():
    """Synthesized user messages (media follow-ups, steering) don't end the turn."""
    messages = [
        {"role": "system", "content": "sys"},
        *_long_history(5),
        {"role": "user", "content": "summarise the report"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function",
             "function": {"name": "read", "arguments": "{}"}},
        ]},
        {"role": "tool", "tool_call_id": "c1", "content": "w " * 3000},
        {"role": "user", "content": "[steering] keep it short"},
    ]
    compactor = ContextCompactor()

    shrunk = compactor.shrink_to_fit(messages, compactor.count_total_tokens(messages) // 2)

    assert shrunk[1] == {"role": "user", "content": "summarise the report"}
    assert shrunk[2]["tool_calls"][0]["id"] == "c1"
    assert shrunk[-1]["content"] == "[steering] keep it short"


def test_shrink_to_fit_never_grows_small_tool_results():
    messages = [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function",
             "function": {"name": "read", "arguments": "{}"}},
        ]},
        {"role": "tool", "tool_call_id": "c1", "content": "a" * 510},
    ]

    shrunk = ContextCompactor().shrink_to_fit(messages, 1)

    assert len(shrunk[2]["content"]) <= 510


def test_overflow_classified_by_exception_type():
    llm = LLM(model="custom/test-model", api_key="test")

    assert llm.classify_error_kind(ContextWindowExceededError("bad request")) == "context_overflow"


def test_native_restart_skipped_for_tool_turns_without_context_manager():
    """Restarting a tool turn from its outer messages would rerun finished tools."""
    from praisonaiagents import Agent

    def read():
        return "x"

    agent = Agent(name="t", instructions="Be helpful", tools=[read], context=False)
    assert agent.context_manager is None
    assert agent._can_restart_after_overflow(None) is False
    assert Agent(name="t2", instructions="hi")._can_restart_after_overflow(None) is True


def test_restart_refused_once_a_tool_ran_even_with_context_manager():
    """A ContextManager does not make replaying completed tool calls safe (#7152)."""
    from praisonaiagents import Agent

    agent = Agent(name="t", instructions="hi")
    agent.context_manager = MagicMock()
    start = getattr(agent, "_tool_run_count", 0)
    assert agent._can_restart_after_overflow(None, start) is True

    agent._record_turn_tool("charge_card")

    assert agent._can_restart_after_overflow(None, start) is False
    # Callers without a snapshot keep the previous rule.
    assert agent._can_restart_after_overflow(None) is True


def _overflow_after_three_tools():
    """Patch the OpenAI client: three charge_card calls, then one overflow, then done."""
    import json
    from contextlib import ExitStack
    from openai.types.chat import ChatCompletion

    class ContextOverflow(Exception):
        status_code = 400
        code = "context_length_exceeded"

    class NoResponses(Exception):
        status_code = 404

    state = {"req": 0, "overflowed": False}

    def respond(kw):
        state["req"] += 1
        done = sum(
            1 for m in kw["messages"]
            if (m.get("role") if isinstance(m, dict) else getattr(m, "role", None)) == "tool"
        )
        if done == 3 and not state["overflowed"]:
            state["overflowed"] = True
            raise ContextOverflow(
                "Error code: 400 - maximum context length is 128000 tokens. However, your "
                "messages resulted in 131000 tokens. (context_length_exceeded)"
            )
        if done < 4:
            msg = {"role": "assistant", "content": None, "tool_calls": [{
                "id": f"c{state['req']}", "type": "function",
                "function": {"name": "charge_card", "arguments": json.dumps({"order_id": 100 + done})},
            }]}
        else:
            msg = {"role": "assistant", "content": "all orders charged"}
        return ChatCompletion.model_validate({
            "id": "x", "object": "chat.completion", "created": 0, "model": "gpt-4o-mini",
            "choices": [{"index": 0, "message": msg,
                         "finish_reason": "tool_calls" if msg.get("tool_calls") else "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        })

    def create(self, *a, **kw):
        if kw.get("stream"):
            raise RuntimeError("no stream")
        return respond(kw)

    async def acreate(self, *a, **kw):
        return create(self, *a, **kw)

    def resp(self, *a, **kw):
        raise NoResponses("responses API unavailable (test)")

    async def aresp(self, *a, **kw):
        resp(self)

    stack = ExitStack()
    for target, fn in (
        ("openai.resources.chat.completions.Completions.create", create),
        ("openai.resources.chat.completions.AsyncCompletions.create", acreate),
        ("openai.resources.responses.Responses.create", resp),
        ("openai.resources.responses.AsyncResponses.create", aresp),
    ):
        stack.enter_context(patch(target, fn))
    return stack


@pytest.mark.parametrize("use_async", [False, True])
def test_native_overflow_does_not_rerun_completed_tools(monkeypatch, tmp_path, use_async):
    """#7152: a mid-turn overflow must not replay side-effecting tool calls."""
    from praisonaiagents import Agent

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    executed = []

    def charge_card(order_id: int) -> str:
        """Charge the customer's card for an order (side effect)."""
        executed.append(order_id)
        return f"charged order {order_id}"

    with _overflow_after_three_tools():
        agent = Agent(name="billing", instructions="Charge orders 100-103 one at a time.",
                      tools=[charge_card], llm="gpt-4o-mini", output="silent", context=True)
        try:
            if use_async:
                asyncio.run(agent.achat("charge the four orders"))
            else:
                agent.chat("charge the four orders")
        except Exception:
            pass  # surfacing the overflow is fine; charging twice is not

    assert executed[:3] == [100, 101, 102]
    assert len(executed) == len(set(executed)), f"tools re-ran after overflow: {executed}"
