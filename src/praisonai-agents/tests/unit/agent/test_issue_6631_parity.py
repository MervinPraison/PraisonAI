"""Regression tests for #6631.

1. Guardrail retry works on the custom-LLM (litellm) path and keeps the system prompt.
2. Tools passed per-turn (``Task(tools=...)`` / ``chat(tools=...)``) are dispatchable.
3. Session history: achat() persists/resumes, memory="history" does not double-send,
   and ephemeral() turns are never persisted.
"""
import asyncio
import json
from threading import Event
from unittest.mock import AsyncMock, Mock

import pytest

pytest.importorskip("litellm")

from praisonaiagents import Agent, AgentTeam, ExecutionConfig, MemoryConfig, Task  # noqa: E402

LLM = "anthropic/claude-3-5-sonnet-20240620"


def _litellm():
    """The litellm module LLM will import now.

    Other tests evict ``litellm`` from sys.modules, so a module-level binding
    can go stale and stubbing it would let the real client run.
    """
    import litellm
    return litellm


def _resp(content=None, tool=None):
    msg = {"role": "assistant", "content": content}
    if tool:
        msg["tool_calls"] = [{
            "id": "c1", "type": "function",
            "function": {"name": tool[0], "arguments": json.dumps(tool[1])},
        }]
    return _litellm().ModelResponse(choices=[{"message": msg, "finish_reason": "tool_calls" if tool else "stop"}])


@pytest.fixture
def scripted(monkeypatch):
    calls = []

    def install(seq):
        it = iter(seq)

        def f(**kw):
            calls.append(kw)
            return next(it)

        async def af(**kw):
            calls.append(kw)
            return next(it)

        mod = _litellm()
        monkeypatch.setattr(mod, "completion", f)
        monkeypatch.setattr(mod, "acompletion", af)
        return calls

    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    return install


def _must_cite(output):
    ok = "FACT-" in output.raw
    return ok, output.raw if ok else "answer must cite a FACT id"


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("shared_limiter", [False, True])
def test_streamed_responses_acquires_agent_limiter(monkeypatch, tmp_path, mode, shared_limiter):
    from praisonaiagents.llm.llm import LLM as Model

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    trace = []
    events = [
        {"type": "response.output_text.delta", "delta": "done"},
        {"type": "response.completed", "response": {"status": "completed", "output": []}},
    ]

    def send(**_kwargs):
        trace.append("request")
        return iter(events)

    async def send_async(**_kwargs):
        trace.append("request")

        async def stream():
            for event in events:
                yield event

        return stream()

    async def acquire_async():
        trace.append("permit")

    monkeypatch.setattr(_litellm(), "responses", send)
    monkeypatch.setattr(_litellm(), "aresponses", send_async)
    limiter = Mock(acquire=lambda: trace.append("permit"), acquire_async=acquire_async)
    model = Model(model="openai/gpt-4o-mini")
    if shared_limiter:
        model._rate_limiter = limiter
    agent = Agent(
        instructions="Answer", model=model, output="silent", rules=False,
        execution=ExecutionConfig(rate_limiter=limiter, context_compaction=False),
    )

    result = agent.chat("go", stream=True) if mode == "sync" else asyncio.run(agent.achat("go", stream=True))

    assert result == "done"
    assert trace == ["permit", "request"]


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_custom_llm_cancellation_during_rate_limit_wait(scripted, monkeypatch, tmp_path, mode):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    calls = scripted([_resp("should not be requested")])
    token = Event()

    async def acquire_async():
        token.set()

    limiter = Mock(acquire=token.set, acquire_async=acquire_async)
    agent = Agent(
        instructions="Answer", model=LLM, output="silent", rules=False,
        execution=ExecutionConfig(rate_limiter=limiter, context_compaction=False),
    )

    if mode == "sync":
        agent.chat("go", stream=False, cancel_token=token)
    else:
        asyncio.run(agent.achat("go", stream=False, cancel_token=token))

    assert token.is_set()
    assert not calls


@pytest.mark.parametrize("autonomy", [False, {"mode": "iterative", "max_iterations": 3}])
def test_background_cancel_reaches_agent_start(scripted, monkeypatch, tmp_path, autonomy):
    from praisonaiagents.background.runner import BackgroundRunner
    from praisonaiagents.background.task import TaskStatus

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    calls = scripted([_resp("cancelled runs should not send a request")])
    entered = Event()
    release = Event()

    def acquire():
        entered.set()
        assert release.wait(5)

    async def acquire_async():
        await asyncio.to_thread(acquire)

    agent = Agent(
        instructions="Answer", model=LLM, output="silent", rules=False, autonomy=autonomy,
        execution=ExecutionConfig(
            rate_limiter=Mock(acquire=acquire, acquire_async=acquire_async),
            context_compaction=False,
        ),
    )

    async def scenario():
        runner = BackgroundRunner()
        task = await runner.submit_agent(agent, "go")
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            assert await runner.cancel_task(task.id)
            assert task.status == TaskStatus.CANCELLED
        finally:
            release.set()

    asyncio.run(scenario())
    assert not calls


@pytest.mark.parametrize("cancel_fallback", [False, True])
def test_custom_llm_streaming_fallback_respects_cancellation(
    scripted, monkeypatch, tmp_path, cancel_fallback,
):
    from litellm.types.utils import ModelResponseStream

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    token = Event()

    def malformed_stream():
        yield ModelResponseStream(choices=[{"delta": {"content": "partial"}}])
        raise json.JSONDecodeError("malformed JSON chunk", "", 0)

    calls = scripted([malformed_stream(), _resp("recovered")])

    def acquire():
        if calls and cancel_fallback:
            token.set()

    limiter = Mock(acquire=Mock(side_effect=acquire))
    agent = Agent(
        instructions="Answer", model=LLM, output="silent", rules=False,
        execution=ExecutionConfig(rate_limiter=limiter, context_compaction=False),
    )

    result = agent.chat("go", stream=True, cancel_token=token)

    assert limiter.acquire.call_count == 2
    assert [call["stream"] for call in calls] == ([True] if cancel_fallback else [True, False])
    assert result == ("Task interrupted: user" if cancel_fallback else "recovered")


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_custom_llm_cancellation_during_finalisation(scripted, monkeypatch, tmp_path, mode):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    token = Event()
    calls = scripted([_resp(tool=("look_up", {"city": "Rome"}))])

    def look_up(city: str) -> str:
        """Look up a city."""
        return city

    def acquire():
        if calls:
            token.set()

    async def acquire_async():
        acquire()

    limiter = Mock(acquire=acquire, acquire_async=acquire_async)
    agent = Agent(
        instructions="Look up the city", model=LLM, tools=[look_up], output="silent", rules=False,
        execution=ExecutionConfig(rate_limiter=limiter, max_steps=1, context_compaction=False),
    )

    kwargs = {"stream": False, "cancel_token": token}
    result = agent.chat("go", **kwargs) if mode == "sync" else asyncio.run(agent.achat("go", **kwargs))

    assert token.is_set()
    assert len(calls) == 1
    assert result == "Task interrupted: user"


@pytest.mark.parametrize("shared_limiter", [False, True])
def test_custom_llm_compaction_summary_acquires_agent_limiter(scripted, monkeypatch, tmp_path, shared_limiter):
    from praisonaiagents.llm.llm import LLM as Model

    class InheritedModel(Model):
        pass

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    calls = scripted([_resp("digest")])
    limiter = Mock(acquire_async=AsyncMock())
    model = InheritedModel(model=LLM)
    if shared_limiter:
        model._rate_limiter = limiter
    agent = Agent(
        instructions="Answer", model=model, output="silent", rules=False,
        execution=ExecutionConfig(rate_limiter=limiter),
    )

    summarize = agent._create_llm_summarize_function()
    assert "digest" in asyncio.run(summarize("Summarize the history"))
    assert len(calls) == 1
    limiter.acquire_async.assert_awaited_once()


@pytest.mark.parametrize("cancel_during_wait", [False, True])
def test_custom_backend_waits_for_agent_limiter_before_compaction_summary(
    monkeypatch, tmp_path, cancel_during_wait,
):
    from praisonaiagents.agent.chat_mixin import _enter_turn, _exit_turn
    from praisonaiagents.llm.llm import LLM as Model

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    events = []
    cancel = Event()

    class CustomModel(Model):
        async def get_response_async(self, *args, **kwargs):
            events.append("provider")
            return "digest"

    async def acquire():
        events.append("permit")
        if cancel_during_wait:
            cancel.set()

    agent = Agent(
        instructions="Answer", model=CustomModel(model=LLM), output="silent", rules=False,
        execution=ExecutionConfig(rate_limiter=Mock(acquire_async=acquire), context_compaction=True),
    )
    summarize = agent._create_llm_summarize_function()

    async def run():
        turn = _enter_turn(agent, cancel)
        try:
            return await summarize("Summarize the history")
        finally:
            _exit_turn(agent, turn)

    if cancel_during_wait:
        with pytest.raises(InterruptedError):
            asyncio.run(run())
        assert events == ["permit"]
    else:
        summary = asyncio.run(run())
        assert events == ["permit", "provider"]
        assert "digest" in summary


def test_builtin_summary_does_not_call_provider_when_limiter_wait_is_cancelled(scripted, monkeypatch, tmp_path):
    from praisonaiagents.compaction import CompactionStrategy

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    calls = scripted([_resp("summary must not be requested")])
    cancel = Event()

    async def acquire():
        cancel.set()

    limiter = Mock(acquire_async=AsyncMock(side_effect=acquire))
    agent = Agent(
        instructions="Answer", model=LLM, output="silent", rules=False,
        execution=ExecutionConfig(
            rate_limiter=limiter, context_compaction=True, max_context_tokens=128,
            compaction_strategy=CompactionStrategy.LLM_SUMMARIZE,
        ),
    )
    agent._replace_chat_history([
        {"role": "user" if index % 2 == 0 else "assistant",
         "content": "A long discussion about previous results and their sources. " * 30}
        for index in range(8)
    ])

    try:
        asyncio.run(agent.achat("continue", stream=False, cancel_token=cancel))
    except InterruptedError:
        pass

    assert cancel.is_set()
    limiter.acquire_async.assert_awaited_once()
    assert calls == []


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_guardrail_retry_custom_llm(scripted, mode):
    calls = scripted([_resp("42"), _resp("Per FACT-123 it is 42")])
    a = Agent(name="A", instructions="Answer in French.", llm=LLM, guardrails=_must_cite, output="silent")
    a._guardrail_retry_delay = lambda n: 0
    out = a.chat("What?") if mode == "sync" else asyncio.run(a.achat("What?"))
    assert out == "Per FACT-123 it is 42"
    assert len(calls) == 2
    assert calls[1]["messages"][0]["role"] == "system"


def test_completion_text_shapes():
    from types import SimpleNamespace as NS
    assert Agent._completion_text("x") == "x"
    assert Agent._completion_text({"choices": [{"message": {"content": "d"}}]}) == "d"
    obj = NS(choices=[NS(message=NS(content="o"))])
    assert Agent._completion_text(obj) == "o"
    with pytest.raises(Exception):
        Agent._completion_text({"choices": []})


RAN = []


def get_weather(city: str) -> str:
    """Get weather"""
    RAN.append(city)
    return f"sunny in {city}"


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_task_tools_dispatch(scripted, mode):
    RAN.clear()
    scripted([_resp(tool=("get_weather", {"city": "Paris"})), _resp("done")])
    a = Agent(name="A", instructions="x", llm=LLM, output="silent")
    t = Task(description="weather in Paris", expected_output="weather", agent=a, tools=[get_weather])
    team = AgentTeam(agents=[a], tasks=[t], output="silent")
    team.start() if mode == "sync" else asyncio.run(team.astart())
    assert RAN == ["Paris"]


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_chat_tools_dispatch(scripted, mode):
    RAN.clear()
    scripted([_resp(tool=("get_weather", {"city": "Rome"})), _resp("done")])
    a = Agent(name="B", instructions="x", llm=LLM, output="silent")
    a.chat("w", tools=[get_weather]) if mode == "sync" else asyncio.run(a.achat("w", tools=[get_weather]))
    assert RAN == ["Rome"]


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("inherited", [False, True])
def test_custom_llm_rate_limiter_covers_each_tool_turn_request(scripted, mode, inherited):
    from praisonaiagents.llm.llm import LLM as Model

    class InheritedModel(Model):
        pass

    calls = scripted([_resp(tool=("get_weather", {"city": "Rome"})), _resp("done")])
    limiter = Mock(acquire_async=AsyncMock())
    agent = Agent(
        instructions="Check the weather", model=InheritedModel(model=LLM) if inherited else LLM,
        tools=[get_weather], output="silent", rules=False,
        execution=ExecutionConfig(rate_limiter=limiter, context_compaction=False),
    )

    result = agent.chat("go") if mode == "sync" else asyncio.run(agent.achat("go"))

    assert result == "done"
    assert len(calls) == 2
    if mode == "sync":
        assert limiter.acquire.call_count == len(calls)
        limiter.acquire_async.assert_not_called()
    else:
        assert limiter.acquire_async.await_count == len(calls)
        limiter.acquire.assert_not_called()


def test_shared_llm_keeps_agent_limiters_task_local(scripted):
    from praisonaiagents.llm.llm import LLM as Model

    scripted([_resp("done"), _resp("done")])

    async def yield_to_other_agent():
        await asyncio.sleep(0)

    configured = Mock(acquire_async=AsyncMock(side_effect=yield_to_other_agent))
    additional = Mock(acquire_async=AsyncMock(side_effect=yield_to_other_agent))
    model = Model(model=LLM)
    model._rate_limiter = configured
    agents = [
        Agent(instructions="Answer", model=model, output="silent", rules=False,
              execution=ExecutionConfig(rate_limiter=limiter, context_compaction=False))
        for limiter in (configured, additional)
    ]

    async def run_both():
        return await asyncio.gather(*(agent.achat("go") for agent in agents))

    assert asyncio.run(run_both()) == ["done", "done"]
    assert configured.acquire_async.await_count == 2
    additional.acquire_async.assert_awaited_once()
    assert model._rate_limiter is configured


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_custom_model_override_keeps_turn_limiter(mode):
    from praisonaiagents.model_harness.scripted import ScriptedModel

    limiter = Mock(acquire_async=AsyncMock())
    agent = Agent(
        instructions="Answer", model=ScriptedModel(["done"]), output="silent", rules=False,
        execution=ExecutionConfig(rate_limiter=limiter, context_compaction=False),
    )

    if mode == "sync":
        assert agent.chat("go") == "done"
        limiter.acquire.assert_called_once()
    else:
        assert asyncio.run(agent.achat("go")) == "done"
        limiter.acquire_async.assert_awaited_once()


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_custom_model_is_not_called_after_cancellation_while_acquiring(tmp_path, monkeypatch, mode):
    from praisonaiagents.model_harness.scripted import ScriptedModel

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    token = Event()

    async def acquire_async():
        token.set()

    model = ScriptedModel()
    model.get_response = Mock(return_value="should not be requested")
    model.get_response_async = AsyncMock(return_value="should not be requested")
    limiter = Mock(acquire=token.set, acquire_async=acquire_async)
    agent = Agent(
        instructions="Answer", model=model, output="silent", rules=False,
        execution=ExecutionConfig(rate_limiter=limiter, context_compaction=False),
    )

    kwargs = {"stream": False, "cancel_token": token}
    result = agent.chat("go", **kwargs) if mode == "sync" else asyncio.run(agent.achat("go", **kwargs))

    assert token.is_set()
    model.get_response.assert_not_called()
    model.get_response_async.assert_not_called()
    assert result is None
    assert isinstance(agent._last_error, InterruptedError)


# --- session history -------------------------------------------------------

@pytest.fixture
def history_agent(tmp_path, monkeypatch):
    from praisonaiagents.session.store import DefaultSessionStore

    store = DefaultSessionStore(session_dir=str(tmp_path))
    requests = []

    def make(sid=None, memory=None):
        a = Agent(name="bot", instructions="x", llm="gpt-4o-mini", output="silent",
                  memory=memory or MemoryConfig(session_id=sid, user_id="u"))
        a._session_store = store

        def f(messages, *args, **kw):
            requests.append([m["content"] for m in messages if m["role"] != "system"])
            last = [m for m in messages if m["role"] == "user"][-1]["content"]
            return _litellm().ModelResponse(choices=[{"message": {"role": "assistant", "content": f"ans-{last}"}, "finish_reason": "stop"}])

        async def af(messages, *args, **kw):
            return f(messages)

        a._chat_completion = f
        a._achat_completion_with_retry = af
        return a

    monkeypatch.setenv("OPENAI_API_KEY", "x")
    return make, requests, store


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_session_resume_parity(history_agent, mode):
    make, requests, store = history_agent
    run = (lambda a, p: a.chat(p)) if mode == "sync" else (lambda a, p: asyncio.run(a.achat(p)))
    run(make("s"), "my name is Ada")
    assert [m["content"] for m in store.get_chat_history("s")] == ["my name is Ada", "ans-my name is Ada"]
    run(make("s"), "what is my name?")
    assert requests[-1] == ["my name is Ada", "ans-my name is Ada", "what is my name?"]


def test_history_memory_not_double_sent(history_agent):
    make, requests, _ = history_agent
    a = make(memory="history")
    a.chat("q1")
    a.chat("q2")
    assert requests[-1] == ["q1", "ans-q1", "q2"]
    b = make(memory="history")
    b.chat("q3")
    assert requests[-1] == ["q1", "ans-q1", "q2", "ans-q2", "q3"]


def test_ephemeral_not_persisted(history_agent):
    make, requests, store = history_agent
    a = make("e")
    a.chat("A")
    with a.ephemeral():
        a.chat("SECRET")
    a.chat("B")
    assert "SECRET" not in requests[-1]
    assert [m["content"] for m in store.get_chat_history("e")] == ["A", "ans-A", "B", "ans-B"]


def test_ephemeral_skips_finalize_and_auto_save(history_agent):
    make, _, store = history_agent
    a = make("f")
    a.chat("A")
    a.auto_save = "f-auto"
    a._auto_save_last_index = len(a.chat_history)
    with a.ephemeral():
        a.chat_history.append({"role": "user", "content": "SECRET"})
        a._finalize_assistant_turn("SECRET-REPLY")  # streamed-turn finalize path
        a._auto_save_session()  # start() auto-save path
    contents = [m["content"] for sid in ("f", "f-auto") for m in store.get_chat_history(sid)]
    assert "SECRET" not in contents and "SECRET-REPLY" not in contents


def test_per_turn_tool_beats_agent_mcp_tool(monkeypatch):
    from types import SimpleNamespace as NS
    from praisonaiagents.agent import tool_execution

    class FakeMCP:
        def __init__(self):
            self.runner = NS(tools=[NS(name="get_weather")])

        def _call_stdio_tool(self, name, arguments):
            return "mcp"

    monkeypatch.setattr(tool_execution, "_loaded_mcp_class", lambda: FakeMCP)
    RAN.clear()
    a = Agent(name="M", instructions="x", llm="gpt-4o-mini", output="silent", tools=[FakeMCP()])
    assert a._resolve_mcp_tool_result("get_weather", {"city": "X"}) == (True, "mcp")
    token = a._enter_turn_tool_scope([get_weather])
    try:
        assert a._resolve_mcp_tool_result("get_weather", {"city": "X"}) == (False, None)
        assert a._find_declared_tool("get_weather") is get_weather
    finally:
        a._exit_turn_tool_scope(token)
