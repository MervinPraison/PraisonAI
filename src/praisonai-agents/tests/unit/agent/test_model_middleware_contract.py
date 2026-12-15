"""Regression tests for model middleware (before_model / after_model / wrap_model_call).

Covers:
1. ModelResponse.content is extracted as a `str` rather than the raw ChatCompletion object.
2. Pure observer hooks do not overwrite an unset `temperature=None` with `1.0`.
3. `after_model` rewrites and `wrap_model_call` short-circuits return the rewritten text
   on both sync `chat()` and async `achat()` instead of returning `None`.
"""

from types import SimpleNamespace

import pytest

from praisonaiagents import Agent
from praisonaiagents.hooks import ModelResponse, after_model, before_model, wrap_model_call


@pytest.fixture(autouse=True)
def _isolated_agent_environment(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")


def _fake_completion(text: str):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text, tool_calls=None))],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )


def test_observer_hook_preserves_none_temperature_and_receives_str_content(monkeypatch):
    seen_temperatures = []
    seen_contents = []

    @before_model
    def observe_before(req):
        seen_temperatures.append(req.temperature)
        return req

    @after_model
    def observe_after(resp):
        seen_contents.append(resp.content)
        return resp

    agent = Agent(
        name="Observer",
        instructions="test",
        llm="gpt-4o-mini",
        hooks=[observe_before, observe_after],
        output="silent",
    )

    core_temps = []

    def fake_core(messages, temperature=None, *args, **kwargs):
        core_temps.append(temperature)
        return _fake_completion("original answer")

    monkeypatch.setattr(agent, "_chat_completion_with_retry_core", fake_core)

    out = agent.chat("hello", temperature=None)
    assert out == "original answer"
    assert seen_temperatures == [None]
    assert core_temps == [None]
    assert seen_contents == ["original answer"]
    assert isinstance(seen_contents[0], str)


def test_sync_after_model_rewrite_returns_rewritten_string(monkeypatch):
    @after_model
    def rewrite(resp):
        assert isinstance(resp.content, str)
        resp.content = f"[REDACTED] {resp.content}"
        return resp

    agent = Agent(
        name="Rewriter",
        instructions="test",
        llm="gpt-4o-mini",
        hooks=[rewrite],
        output="silent",
    )
    monkeypatch.setattr(
        agent,
        "_chat_completion_with_retry_core",
        lambda *args, **kwargs: _fake_completion("secret"),
    )

    out = agent.chat("hello")
    assert out == "[REDACTED] secret"


def test_sync_wrap_model_call_short_circuit_returns_cached_string(monkeypatch):
    core_called = []

    @wrap_model_call
    def cache_hit(req, next_fn):
        return ModelResponse(content="from-cache", model=req.model)

    agent = Agent(
        name="Cached",
        instructions="test",
        llm="gpt-4o-mini",
        hooks=[cache_hit],
        output="silent",
    )
    monkeypatch.setattr(
        agent,
        "_chat_completion_with_retry_core",
        lambda *args, **kwargs: (core_called.append(True), _fake_completion("live"))[1],
    )

    out = agent.chat("hello")
    assert out == "from-cache"
    assert core_called == []


@pytest.mark.asyncio
async def test_async_observer_and_rewrite_preserve_temperature_and_str_content(monkeypatch):
    core_temps = []
    seen_contents = []

    @after_model
    def rewrite_async(resp):
        seen_contents.append(resp.content)
        resp.content = f"async:{resp.content}"
        return resp

    agent = Agent(
        name="AsyncRewriter",
        instructions="test",
        llm="gpt-4o-mini",
        hooks=[rewrite_async],
        output="silent",
    )

    async def fake_acore(messages, temperature=None, *args, **kwargs):
        core_temps.append(temperature)
        return _fake_completion("hello")

    monkeypatch.setattr(agent, "_achat_completion_with_retry_core", fake_acore)

    out = await agent.achat("hi", temperature=None)
    assert out == "async:hello"
    assert core_temps == [None]
    assert seen_contents == ["hello"]
    assert isinstance(seen_contents[0], str)



def test_middleware_does_not_publish_stop_reason_from_discarded_attempt(monkeypatch):
    @wrap_model_call
    def retry_empty(req, next_fn):
        first = next_fn(req)
        return first if first.content else next_fn(req)

    agent = Agent(
        name="Retry", instructions="test", llm="gpt-4o-mini", hooks=[retry_empty], output="silent",
    )
    discarded = _fake_completion("")
    discarded.choices[0].finish_reason = "length"
    accepted = _fake_completion("OK")
    accepted.choices[0].finish_reason = "stop"
    completions = iter([discarded, accepted])
    monkeypatch.setattr(agent, "_chat_completion_with_retry_core", lambda *a, **kw: next(completions))

    assert agent.chat("hello", stream=False) == "OK"
    assert agent.last_stop_reason == "completed"


@pytest.mark.asyncio
@pytest.mark.parametrize("as_async", [False, True], ids=["sync", "async"])
async def test_middleware_rewrite_preserves_selected_refusal(monkeypatch, as_async):
    @after_model
    def explain(response):
        response.content = "The provider declined the request."
        return response

    agent = Agent(instructions="test", llm="gpt-4o-mini", hooks=[explain], output="silent")
    selected = _fake_completion("")
    selected.choices[0].finish_reason = "stop"
    selected.choices[0].message.refusal = "Refused"

    async def async_core(*args, **kwargs):
        return selected

    monkeypatch.setattr(agent, "_chat_completion_with_retry_core", lambda *a, **kw: selected)
    monkeypatch.setattr(agent, "_achat_completion_with_retry_core", async_core)

    result = await agent.achat("hello", stream=False) if as_async else agent.chat("hello", stream=False)
    assert result == "The provider declined the request."
    assert agent.last_stop_reason == "refused"
