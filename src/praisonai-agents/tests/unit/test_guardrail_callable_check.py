"""Agent and Task share the guardrail function check; sync and async share the retry step."""
import asyncio
from typing import Any, Optional, Tuple, Union

import pytest

from praisonaiagents import Agent, Task
from praisonaiagents.config.feature_configs import (
    ExecutionConfig,
    GuardrailConfig,
    OutputConfig,
)
from praisonaiagents.guardrails import GuardrailResult, GuardrailRetry

COUNT = "{} must accept exactly one parameter (TaskOutput)"
RETURN = "If return type is annotated, it must be bool, GuardrailResult, GuardrailRetry or Tuple[bool, Any]"


def _none(): return True
def _one(output): return True
def _two(output, other): return True
def _defaulted(output, other=None): return True
def _all_defaulted(output=None): return True
def _args(*args): return True
def _kwargs(**kwargs): return True
def _one_and_args(output, *args): return True
def _bool(output) -> bool: return True
def _result(output) -> GuardrailResult: ...
def _retry(output) -> GuardrailRetry: ...
def _pair(output) -> Tuple[bool, Any]: ...
def _builtin_pair(output) -> tuple[bool, str]: ...
def _union(output) -> Union[bool, GuardrailRetry]: ...
def _wrong(output) -> str: ...
def _optional(output) -> Optional[bool]: ...
def _two_and_wrong(output, other) -> str: ...


def _on_agent(fn):
    return Agent(name="a", instructions="x", llm="gpt-4o-mini", guardrails=fn)


def _on_task(fn):
    return Task(description="d", guardrails=fn)


OWNERS = [(_on_agent, "Agent guardrail function"), (_on_task, "Guardrail function")]


@pytest.mark.parametrize("build,label", OWNERS)
@pytest.mark.parametrize("fn", [_one, _defaulted, _args, _kwargs, _bool, _result, _retry,
                                _pair, _builtin_pair, _union])
def test_accepted(build, label, fn):
    assert build(fn)._guardrail_fn is fn


@pytest.mark.parametrize("build,label", OWNERS)
@pytest.mark.parametrize("fn,error", [
    (_none, COUNT), (_two, COUNT), (_all_defaulted, COUNT), (_one_and_args, COUNT),
    (_two_and_wrong, COUNT), (_wrong, RETURN), (_optional, RETURN),
])
def test_refused(build, label, fn, error):
    with pytest.raises(ValueError) as caught:
        build(fn)
    assert str(caught.value) == error.format(label)


PROMPT = {"role": "user", "content": "question"}
TOOL_TURNS = [
    {"role": "assistant", "content": None,
     "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
    {"role": "tool", "tool_call_id": "c1", "content": "evidence"},
]


def _feedback(n):
    return {"role": "user",
            "content": f"Previous response failed validation due to: bad {n}. Please provide an improved response."}


def _said(text):
    return {"role": "assistant", "content": text}


def _retrying_agent(monkeypatch, passes_on):
    """An agent whose validator fails until check ``passes_on``, with stubbed model calls."""
    checks, sent, retries = [], [], []

    def validator(output):
        checks.append(output.raw)
        if len(checks) >= passes_on:
            return True, output.raw
        return False, f"bad {len(checks)}"

    agent = Agent(
        name="V", instructions="x", llm="gpt-4o-mini",
        guardrails=GuardrailConfig(validator=validator, max_retries=2),
        execution=ExecutionConfig(retry_initial_delay=0.001, retry_jitter=0.0),
        output=OutputConfig(stream=False),
    )

    def complete(messages, *args, **kwargs):
        sent.append([dict(m) for m in messages])
        messages.clear()  # the real call rewrites its list; the loop's conversation must survive
        return f"answer {len(sent)}"

    async def acomplete(messages, *args, **kwargs):
        return complete(messages)

    monkeypatch.setattr(agent, "_chat_completion", complete)
    monkeypatch.setattr(agent, "_execute_unified_achat_completion", acomplete)
    monkeypatch.setattr(agent, "_emit_retry_stream_event", lambda **event: retries.append(event))
    return agent, sent, retries


def _run(mode, agent, **kwargs):
    if mode == "sync":
        return agent._apply_guardrail_with_retry("answer 0", "question", **kwargs)
    return asyncio.run(agent._aapply_guardrail_with_retry("answer 0", "question", **kwargs))


def _recorded(attempt):
    return {"attempt": attempt, "max_attempts": 2, "delay": 0.001 * attempt,
            "reason": f"guardrail validation failed: bad {attempt}"}


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_retries_extend_the_conversation(monkeypatch, mode):
    agent, sent, retries = _retrying_agent(monkeypatch, passes_on=3)
    messages = [PROMPT]

    assert _run(mode, agent, messages=messages, tool_turns=list(TOOL_TURNS)) == "answer 2"

    first = [PROMPT, *TOOL_TURNS, _said("answer 0"), _feedback(1)]
    assert sent == [first, [*first, _said("answer 1"), _feedback(2)]]
    assert messages == [PROMPT]
    assert retries == [_recorded(1), _recorded(2)]
    assert (agent.guardrail_retry_count, agent.last_guardrail_error) == (2, "bad 2")


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_retries_without_a_conversation_ask_the_prompt_again(monkeypatch, mode):
    agent, sent, _ = _retrying_agent(monkeypatch, passes_on=3)

    assert _run(mode, agent) == "answer 2"
    assert sent == [[{"role": "user", "content": f"question\n\nNote: {_feedback(n)['content']}"}]
                    for n in (1, 2)]


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_error_when_it_never_passes(monkeypatch, mode):
    agent, sent, retries = _retrying_agent(monkeypatch, passes_on=99)

    with pytest.raises(Exception) as caught:
        _run(mode, agent, messages=[PROMPT])

    assert str(caught.value) == "Agent V response failed guardrail validation after 2 retries. Last error: bad 3"
    assert len(sent) == 2
    assert retries == [_recorded(1), _recorded(2)]
    assert agent.guardrail_retry_count == 2


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_error_while_building_the_messages_is_a_failed_retry(monkeypatch, mode):
    agent, sent, _ = _retrying_agent(monkeypatch, passes_on=99)

    with pytest.raises(Exception, match="^Agent V guardrail retry failed: "):
        _run(mode, agent, messages=[PROMPT], tool_turns=[None])
    assert sent == []
