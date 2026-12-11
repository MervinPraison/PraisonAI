"""Streamed turns run the after-turn pipeline; failed turns emit ON_ERROR (#7479)."""

import asyncio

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
    def create(self, **kwargs):
        return iter([_Chunk("ORANGE-"), _Chunk("PANDA")])


class _Chat:
    completions = _Completions()


class _SyncClient:
    chat = _Chat()


class _FakeOpenAIClient:
    sync_client = _SyncClient()

    def build_messages(self, prompt, system_prompt=None, chat_history=None,
                       output_json=None, output_pydantic=None):
        messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
        messages.extend(chat_history or [])
        messages.append({"role": "user", "content": str(prompt)})
        return messages, str(prompt)


@pytest.fixture
def agent(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    a = Agent(name="s", instructions="x", llm="gpt-4o-mini")
    a._using_custom_llm = False
    a._Agent__openai_client = _FakeOpenAIClient()
    return a


def _record(agent, event, sink):
    def hook(data):
        sink.append(data)
        return HookResult.allow()
    return agent._hook_runner.registry.register_function(event, hook)


def test_streamed_turn_fires_after_agent_once_and_persists_memory(agent, monkeypatch):
    persisted, seen = [], []
    monkeypatch.setattr(agent, "_persist_memory_turn",
                        lambda user, reply: persisted.append((user, reply)))
    hook_id = _record(agent, HookEvent.AFTER_AGENT, seen)
    try:
        assert "".join(agent.iter_stream("my codename?")) == "ORANGE-PANDA"
    finally:
        agent._hook_runner.registry.unregister(hook_id)
    assert len(seen) == 1
    assert seen[0].response == "ORANGE-PANDA"
    assert persisted == [("my codename?", "ORANGE-PANDA")]


def test_after_agent_rewrite_on_stream_updates_history_not_yielded_text(agent):
    def redact(data):
        data.response = "[redacted]"
        return HookResult.allow()
    hook_id = agent._hook_runner.registry.register_function(HookEvent.AFTER_AGENT, redact)
    try:
        assert "".join(agent.iter_stream("hi")) == "ORANGE-PANDA"
    finally:
        agent._hook_runner.registry.unregister(hook_id)
    assert agent.chat_history[-1] == {"role": "assistant", "content": "[redacted]"}


def test_failed_turn_emits_on_error(agent):
    seen = []
    hook_id = _record(agent, HookEvent.ON_ERROR, seen)
    try:
        with pytest.warns(FutureWarning):
            assert agent._none_after_failed_turn(ValueError("boom")) is None
    finally:
        agent._hook_runner.registry.unregister(hook_id)
    assert [(d.error_type, d.error_message) for d in seen] == [("ValueError", "boom")]
    assert seen[0].agent_name == "s"


async def test_failed_async_chat_emits_on_error_on_the_callers_loop(agent, monkeypatch):
    seen = []
    error = ValueError("boom")

    async def model_failure(*args, **kwargs):
        raise error

    async def on_error(data):
        seen.append((asyncio.get_running_loop(), data.error_message))
        return HookResult.allow()

    monkeypatch.setattr(agent, "_achat_completion_with_retry", model_failure)
    hook_id = agent._hook_runner.registry.register_function(HookEvent.ON_ERROR, on_error)
    try:
        with pytest.warns(FutureWarning):
            assert await agent.achat("hi") is None
    finally:
        agent._hook_runner.registry.unregister(hook_id)

    assert agent._last_error is error
    assert seen == [(asyncio.get_running_loop(), "boom")]


def test_failing_on_error_hook_does_not_mask_original_error(agent):
    def broken(data):
        raise RuntimeError("observer broke")
    hook_id = agent._hook_runner.registry.register_function(HookEvent.ON_ERROR, broken)
    err = ValueError("boom")
    try:
        with pytest.warns(FutureWarning):
            assert agent._none_after_failed_turn(err) is None
    finally:
        agent._hook_runner.registry.unregister(hook_id)
    assert agent._last_error is err


def test_no_on_error_hook_is_zero_cost(agent, monkeypatch):
    called = []
    monkeypatch.setattr(agent._hook_runner, "execute_sync",
                        lambda *a, **k: called.append(a))
    with pytest.warns(FutureWarning):
        agent._none_after_failed_turn(ValueError("boom"))
    assert called == []
