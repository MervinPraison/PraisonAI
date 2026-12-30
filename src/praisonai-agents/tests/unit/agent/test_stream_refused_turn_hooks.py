"""Refused streamed turns emit ON_ERROR and AFTER_AGENT once (#7479)."""

import warnings

import pytest

from praisonaiagents import Agent
from praisonaiagents.hooks import HookEvent, HookResult


class _Delta:
    def __init__(self, content):
        self.content = content
        self.tool_calls = None


class _Choice:
    def __init__(self, content):
        self.delta = _Delta(content)


class _Chunk:
    def __init__(self, content):
        self.choices = [_Choice(content)]


class _Completions:
    def __init__(self):
        self.calls = 0

    def create(self, **kwargs):
        self.calls += 1
        return iter([_Chunk("hello "), _Chunk("world")])


class _Chat:
    def __init__(self, completions):
        self.completions = completions


class _SyncClient:
    def __init__(self, completions):
        self.chat = _Chat(completions)


class _FakeOpenAIClient:
    def __init__(self):
        self.completions = _Completions()
        self.sync_client = _SyncClient(self.completions)

    def build_messages(
        self,
        prompt,
        system_prompt=None,
        chat_history=None,
        output_json=None,
        output_pydantic=None,
    ):
        messages = (
            [{"role": "system", "content": system_prompt}] if system_prompt else []
        )
        messages.extend(chat_history or [])
        messages.append({"role": "user", "content": str(prompt)})
        return messages, str(prompt)


@pytest.fixture
def agent(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    a = Agent(name="s", instructions="x", llm="gpt-4o-mini", output="silent")
    a._using_custom_llm = False
    a._Agent__openai_client = _FakeOpenAIClient()
    return a


def _record(agent, event, sink):
    def hook(data):
        sink.append(data)
        return HookResult.allow()

    return agent._hook_runner.registry.register_function(event, hook)


def test_start_stream_input_guardrail_block_fires_on_error_and_after_agent(
    agent, monkeypatch
):
    errors, after, side_effects = [], [], []
    on_err_id = _record(agent, HookEvent.ON_ERROR, errors)
    after_id = _record(agent, HookEvent.AFTER_AGENT, after)
    monkeypatch.setattr(
        agent, "_validate_input_with_guardrail", lambda p: (False, p, "forbidden")
    )
    monkeypatch.setattr(
        agent, "_after_agent_side_effects", lambda *a, **kw: side_effects.append(a)
    )
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            output = "".join(agent.start("bad prompt", stream=True))
    finally:
        agent._hook_runner.registry.unregister(on_err_id)
        agent._hook_runner.registry.unregister(after_id)

    expected = agent._guardrail_blocked_message("forbidden")
    assert output == expected
    assert agent.last_stop_reason == "error"
    assert agent._last_error is None
    assert not any(issubclass(w.category, FutureWarning) for w in caught)
    assert side_effects == []
    assert agent._Agent__openai_client.completions.calls == 0
    assert len(errors) == 1
    assert (errors[0].error_type, errors[0].error_message) == (
        "GuardrailBlocked",
        "forbidden",
    )
    assert errors[0].context["stop_reason"] == "error"
    assert len(after) == 1
    assert after[0].prompt == "bad prompt"
    assert after[0].response == expected


@pytest.mark.parametrize("reason", ["policy denied", ""])
def test_start_stream_before_agent_block_fires_on_error_and_after_agent(
    agent, monkeypatch, reason
):
    errors, after, side_effects = [], [], []
    block_id = agent._hook_runner.registry.register_function(
        HookEvent.BEFORE_AGENT, lambda data: HookResult.block(reason)
    )
    on_err_id = _record(agent, HookEvent.ON_ERROR, errors)
    after_id = _record(agent, HookEvent.AFTER_AGENT, after)
    monkeypatch.setattr(
        agent, "_after_agent_side_effects", lambda *a, **kw: side_effects.append(a)
    )
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            chunks = list(agent.start("blocked prompt", stream=True))
    finally:
        agent._hook_runner.registry.unregister(block_id)
        agent._hook_runner.registry.unregister(on_err_id)
        agent._hook_runner.registry.unregister(after_id)

    assert chunks == []
    assert agent.last_stop_reason == "error"
    assert agent._last_error is None
    assert not any(issubclass(w.category, FutureWarning) for w in caught)
    assert side_effects == []
    assert agent._Agent__openai_client.completions.calls == 0
    assert len(errors) == 1
    assert errors[0].error_type == "GuardrailBlocked"
    assert errors[0].error_message == (reason or "Execution blocked by BEFORE_AGENT hook")
    assert errors[0].context["stop_reason"] == "error"
    assert len(after) == 1
    assert after[0].prompt == "blocked prompt"
    assert after[0].response == ""


def test_start_stream_allowed_fires_after_agent_once_and_no_on_error(agent):
    errors, after = [], []
    on_err_id = _record(agent, HookEvent.ON_ERROR, errors)
    after_id = _record(agent, HookEvent.AFTER_AGENT, after)
    try:
        assert "".join(agent.start("hi", stream=True)) == "hello world"
    finally:
        agent._hook_runner.registry.unregister(on_err_id)
        agent._hook_runner.registry.unregister(after_id)

    assert errors == []
    assert len(after) == 1
    assert after[0].response == "hello world"
    assert agent._Agent__openai_client.completions.calls == 1


def test_failing_on_error_hook_on_refused_stream_still_fires_after_agent(
    agent, monkeypatch
):
    after = []

    def broken(data):
        raise RuntimeError("observer failed")

    on_err_id = agent._hook_runner.registry.register_function(
        HookEvent.ON_ERROR, broken
    )
    after_id = _record(agent, HookEvent.AFTER_AGENT, after)
    monkeypatch.setattr(
        agent, "_validate_input_with_guardrail", lambda p: (False, p, "blocked")
    )
    try:
        output = "".join(agent.start("bad", stream=True))
    finally:
        agent._hook_runner.registry.unregister(on_err_id)
        agent._hook_runner.registry.unregister(after_id)

    assert output == agent._guardrail_blocked_message("blocked")
    assert len(after) == 1


def test_refused_stream_without_observers_does_not_dispatch_hooks(agent, monkeypatch):
    called = []
    monkeypatch.setattr(
        agent, "_validate_input_with_guardrail", lambda p: (False, p, "no")
    )
    monkeypatch.setattr(
        agent._hook_runner, "execute_sync", lambda *a, **k: called.append(a)
    )
    assert "".join(agent.start("bad", stream=True)) == agent._guardrail_blocked_message(
        "no"
    )
    assert called == []


@pytest.mark.parametrize("event", [HookEvent.ON_ERROR, HookEvent.AFTER_AGENT])
@pytest.mark.parametrize("raise_after_reentry", [False, True])
def test_refused_stream_restores_outer_state_after_observer(
    agent, monkeypatch, event, raise_after_reentry
):
    monkeypatch.setattr(
        agent, "_validate_input_with_guardrail", lambda prompt: (False, prompt, "outer refusal")
    )
    seen = []

    def record_after(data):
        seen.append((agent.last_stop_reason, agent._last_error, agent._last_guardrail_error))
        return HookResult.allow()

    def reenter(data):
        # Model the last-turn state written by a nested turn on the same agent.
        agent._last_stop_reason = "max_steps"
        agent._last_error = RuntimeError("nested failure")
        agent._last_guardrail_error = "nested refusal"
        if raise_after_reentry:
            raise RuntimeError("observer failed")
        return HookResult.allow()

    registry = agent._hook_runner.registry
    after_id = registry.register_function(HookEvent.AFTER_AGENT, record_after)
    reenter_id = registry.register_function(event, reenter)
    try:
        output = "".join(agent.start("outer", stream=True))
    finally:
        registry.unregister(reenter_id)
        registry.unregister(after_id)

    assert output == agent._guardrail_blocked_message("outer refusal")
    assert seen == [("error", None, "outer refusal")]
    assert agent.last_stop_reason == "error"
    assert agent._last_error is None
    assert agent._last_guardrail_error == "outer refusal"
