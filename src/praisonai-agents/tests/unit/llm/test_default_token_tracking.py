"""Regression coverage for token accounting with quiet output defaults."""

import asyncio
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from collections import defaultdict

import pytest

from praisonaiagents.llm.llm import LLM, TokenUsage
from praisonaiagents.telemetry.token_collector import get_token_collector


def _mirror_async(client):
    """chat_completion_with_tools runs the async loop (G-16): point its async
    calls at the sync fakes this test installed, so the test still drives it."""
    import inspect as _inspect

    def _wrap(fn):
        async def _async(*args, **kwargs):
            result = fn(*args, **kwargs)
            return await result if _inspect.isawaitable(result) else result
        return _async

    for sync_name, async_name in (("create_completion", "acreate_completion"),
                                  ("process_stream_response", "process_stream_response_async")):
        if sync_name in vars(client):  # only what the test patched on the instance
            setattr(client, async_name, _wrap(vars(client)[sync_name]))


def _display_functions():
    return defaultdict(MagicMock)


def test_chat_completion_tracks_tokens_when_metrics_display_is_disabled(
    monkeypatch,
):
    collector = get_token_collector()
    collector.reset()
    llm = LLM(model="custom/test-model", api_key="test")
    llm.metrics = False
    llm.verbose = False
    monkeypatch.setattr(llm, "_supports_responses_api", lambda: False)
    monkeypatch.setattr(
        llm,
        "_call_with_retry",
        lambda _fn, **_kwargs: {
            "choices": [{"message": {"content": "ok"}}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 3},
        },
    )

    with patch(
        "praisonaiagents.llm.llm._get_display_functions",
        return_value=_display_functions(),
    ):
        assert llm.get_response(prompt="hello", stream=False, verbose=False) == "ok"

    summary = collector.get_session_summary()
    assert summary["total_interactions"] == 1
    assert summary["total_metrics"]["input_tokens"] == 12
    assert summary["total_metrics"]["output_tokens"] == 3


def test_nested_usage_details_are_collected():
    collector = get_token_collector()
    collector.reset()
    llm = LLM(model="custom/test-model", api_key="test")

    llm._track_token_usage({"usage": {
        "prompt_tokens": 12,
        "completion_tokens": 3,
        "prompt_tokens_details": {"cached_tokens": 4, "audio_tokens": 2},
        "completion_tokens_details": {"reasoning_tokens": 1, "audio_tokens": 1},
    }}, llm.model)

    metrics = collector.get_session_summary()["total_metrics"]
    assert metrics["cached_tokens"] == 4
    assert metrics["reasoning_tokens"] == 1
    assert metrics["audio_input_tokens"] == 2
    assert metrics["audio_output_tokens"] == 1


@pytest.mark.parametrize(
    "response",
    [
        pytest.param(
            {"usage": {
                "prompt_tokens": 30,
                "completion_tokens": 11,
                "total_tokens": 41,
                "prompt_tokens_details": {"cached_tokens": 10},
                "completion_tokens_details": {"reasoning_tokens": 7},
            }},
            id="chat-completions",
        ),
        pytest.param(
            SimpleNamespace(usage=SimpleNamespace(
                input_tokens=30,
                output_tokens=11,
                total_tokens=41,
                input_tokens_details=SimpleNamespace(cached_tokens=10),
                output_tokens_details=SimpleNamespace(reasoning_tokens=7),
            )),
            id="responses",
        ),
    ],
)
def test_extract_token_usage_reads_nested_cache_and_reasoning(response):
    llm = LLM.__new__(LLM)
    llm.verbose = False

    assert llm._extract_token_usage(response) == TokenUsage(
        prompt_tokens=30,
        completion_tokens=11,
        total_tokens=41,
        cached_tokens=10,
        reasoning_tokens=7,
    )


def test_responses_api_tracks_tokens_when_metrics_display_is_disabled(
    monkeypatch,
):
    collector = get_token_collector()
    collector.reset()
    llm = LLM(model="openai/gpt-4o-mini", api_key="test")
    llm.metrics = False
    llm.verbose = False
    response = SimpleNamespace(
        usage=SimpleNamespace(input_tokens=8, output_tokens=2)
    )
    monkeypatch.setattr(llm, "_supports_responses_api", lambda: True)
    monkeypatch.setattr(llm, "_build_responses_params", lambda **_kwargs: {})
    monkeypatch.setattr(llm, "_call_responses_api", lambda **_kwargs: response)
    monkeypatch.setattr(
        llm,
        "_extract_from_responses_output",
        lambda _response: ("ok", [], None),
    )

    with patch(
        "praisonaiagents.llm.llm._get_display_functions",
        return_value=_display_functions(),
    ):
        assert llm.get_response(prompt="hello", stream=False, verbose=False) == "ok"

    summary = collector.get_session_summary()
    assert summary["total_interactions"] == 1
    assert summary["total_metrics"]["input_tokens"] == 8
    assert summary["total_metrics"]["output_tokens"] == 2


def test_openai_client_tracks_tokens_when_display_is_disabled(monkeypatch):
    """Default Agent(llm="gpt-4o-mini") uses the native OpenAI client path.

    That path must populate the public token collector after a paid call
    even with no verbose/metrics display (Issue #3933).
    """
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    from praisonaiagents.llm.openai_client import OpenAIClient

    collector = get_token_collector()
    collector.reset()

    client = OpenAIClient(api_key="test")
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="OK", tool_calls=None, role="assistant"),
                finish_reason="stop",
            )
        ],
        usage=SimpleNamespace(prompt_tokens=11, completion_tokens=2, total_tokens=13),
    )
    monkeypatch.setattr(client, "create_completion", lambda **_kwargs: response)
    monkeypatch.setattr(client, "format_tools", lambda _tools: None)

    _mirror_async(client)
    result = client.chat_completion_with_tools(
        messages=[{"role": "user", "content": "Say OK"}],
        model="gpt-4o-mini",
        tools=None,
        stream=False,
        verbose=False,
        agent_name="tester",
    )

    assert result.choices[0].message.content == "OK"
    summary = collector.get_session_summary()
    assert summary["total_interactions"] == 1
    assert summary["total_metrics"]["input_tokens"] == 11
    assert summary["total_metrics"]["output_tokens"] == 2
    assert "gpt-4o-mini" in summary["by_model"]
    assert "tester" in summary["by_agent"]
    assert client.last_token_metrics is not None


def test_openai_client_usage_without_tokens_is_not_recorded(monkeypatch):
    """A response with no usage (e.g. assembled stream chunks) is skipped."""
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    from praisonaiagents.llm.openai_client import OpenAIClient

    collector = get_token_collector()
    collector.reset()

    client = OpenAIClient(api_key="test")
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="OK", tool_calls=None, role="assistant"),
                finish_reason="stop",
            )
        ],
        usage=None,
    )
    monkeypatch.setattr(client, "create_completion", lambda **_kwargs: response)
    monkeypatch.setattr(client, "format_tools", lambda _tools: None)

    _mirror_async(client)
    client.chat_completion_with_tools(
        messages=[{"role": "user", "content": "Say OK"}],
        model="gpt-4o-mini",
        tools=None,
        stream=False,
        verbose=False,
    )

    assert collector.get_session_summary()["total_interactions"] == 0


def _tool_call(name="noop", arguments="{}"):
    return SimpleNamespace(
        id="call_1",
        type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def test_openai_client_tracks_every_tool_loop_iteration(monkeypatch):
    """Each billed completion in a multi-iteration tool loop is accounted for.

    A native request that first calls a tool then answers issues TWO paid
    completions; both must land in the collector, not just the final one
    (Greptile P1 / Issue #3933).
    """
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    from praisonaiagents.llm.openai_client import OpenAIClient

    collector = get_token_collector()
    collector.reset()

    client = OpenAIClient(api_key="test")

    first = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=None, tool_calls=[_tool_call()], role="assistant"
                ),
                finish_reason="tool_calls",
            )
        ],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )
    second = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="done", tool_calls=None, role="assistant"),
                finish_reason="stop",
            )
        ],
        usage=SimpleNamespace(prompt_tokens=7, completion_tokens=3, total_tokens=10),
    )
    responses = iter([first, second])
    monkeypatch.setattr(client, "create_completion", lambda **_kwargs: next(responses))
    monkeypatch.setattr(client, "format_tools", lambda _tools: [{"type": "function"}])

    _mirror_async(client)
    client.chat_completion_with_tools(
        messages=[{"role": "user", "content": "Use the tool"}],
        model="gpt-4o-mini",
        tools=[{"type": "function"}],
        execute_tool_fn=lambda *a, **k: {"result": "ok"},
        stream=False,
        verbose=False,
        agent_name="tester",
    )

    summary = collector.get_session_summary()
    assert summary["total_interactions"] == 2
    assert summary["total_metrics"]["input_tokens"] == 17
    assert summary["total_metrics"]["output_tokens"] == 8


def test_openai_client_clears_stale_metrics_when_usage_absent(monkeypatch):
    """A reused client must not report a prior call's spend as the latest.

    After a first call with usage, a second call whose response has no usage
    should clear last_token_metrics rather than leave stale data behind
    (Greptile P1).
    """
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    from praisonaiagents.llm.openai_client import OpenAIClient

    collector = get_token_collector()
    collector.reset()

    client = OpenAIClient(api_key="test")

    with_usage = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="OK", tool_calls=None, role="assistant"),
                finish_reason="stop",
            )
        ],
        usage=SimpleNamespace(prompt_tokens=11, completion_tokens=2, total_tokens=13),
    )
    without_usage = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="OK", tool_calls=None, role="assistant"),
                finish_reason="stop",
            )
        ],
        usage=None,
    )
    monkeypatch.setattr(client, "format_tools", lambda _tools: None)

    monkeypatch.setattr(client, "create_completion", lambda **_kwargs: with_usage)
    _mirror_async(client)
    client.chat_completion_with_tools(
        messages=[{"role": "user", "content": "Say OK"}],
        model="gpt-4o-mini",
        tools=None,
        stream=False,
        verbose=False,
    )
    assert client.last_token_metrics is not None

    monkeypatch.setattr(client, "create_completion", lambda **_kwargs: without_usage)
    _mirror_async(client)
    client.chat_completion_with_tools(
        messages=[{"role": "user", "content": "Say OK again"}],
        model="gpt-4o-mini",
        tools=None,
        stream=False,
        verbose=False,
    )
    assert client.last_token_metrics is None


def test_scoped_summary_keeps_idless_openai_usage(monkeypatch):
    """Greptile P1: id-less (OpenAI-client) usage must survive id-based scoping.

    When a team's agents carry stable ids, the scoped summary prefers the
    collision-free ``by_agent_id`` breakdown. The native OpenAI client records
    ``agent`` with no ``agent_id`` (keyed by name), so a naive id-only filter
    dropped that bucket — reporting interactions/per-model rows but zero agent
    totals and zero total tokens. The scoped summary must retain it.
    """
    from praisonaiagents import Agent
    from praisonaiagents.agents.agents import PraisonAIAgents
    from praisonaiagents.telemetry.token_collector import TokenMetrics

    collector = get_token_collector()
    collector.reset()

    agent = Agent(name="Researcher", instructions="test", llm="gpt-4o-mini")
    scope_id = getattr(agent, "_approval_scope_id", None)
    assert scope_id, "agent must expose a stable _approval_scope_id"

    team = PraisonAIAgents(agents=[agent])

    # Id-bearing usage (normal LLM path threads current_agent_id).
    collector.track_tokens(
        model="gpt-4o-mini",
        agent="Researcher",
        metrics=TokenMetrics(input_tokens=10, output_tokens=2),
        metadata={"provider": "openai"},
        agent_id=scope_id,
    )
    # Id-less usage from the native OpenAI client path (agent_id=None).
    collector.track_tokens(
        model="gpt-4o-mini",
        agent="Researcher",
        metrics=TokenMetrics(input_tokens=11, output_tokens=3),
        metadata={"provider": "openai"},
    )

    summary = team.get_token_usage_summary()
    assert summary["total_tokens"] == 26
    assert summary["total_metrics"]["input_tokens"] == 21
    assert summary["total_metrics"]["output_tokens"] == 5
    assert "Researcher" in summary["by_agent"]
    assert summary["by_agent"]["Researcher"]["input_tokens"] == 21


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("name", ["Worker", None])
def test_teams_with_same_named_agents_report_their_own_openai_usage(monkeypatch, tmp_path, asynchronous, name):
    """Two teams whose agents share a name, or have none, stay apart (#7913)."""
    from openai.types.chat import ChatCompletion
    from praisonaiagents import Agent, AgentTeam, Task
    from praisonaiagents.llm.openai_client import OpenAIClient

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    get_token_collector().reset()

    async def reply(self, *args, **kwargs):
        return ChatCompletion.model_validate({
            "id": "x", "object": "chat.completion", "created": 1, "model": "gpt-4o-mini",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": "done"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        })

    monkeypatch.setattr(OpenAIClient, "acreate_completion", reply)

    def run_team():
        agent = Agent(name=name, instructions="Work", model="gpt-4o-mini")
        task = Task(name="t", description="Do it", expected_output="x", agent=agent)
        team = AgentTeam(agents=[agent], tasks=[task], output="silent")
        asyncio.run(team.astart()) if asynchronous else team.start()
        return team

    teams = [run_team(), run_team()]
    for team in teams:
        summary = team.get_token_usage_summary()
        assert (summary["total_tokens"], summary["total_interactions"]) == (15, 1)
        assert list(summary["by_agent"]) == [team.agents[0].display_name]
    assert get_token_collector().get_session_summary()["total_tokens"] == 30


async def test_concurrent_agents_sharing_one_llm_do_not_misattribute_tokens(monkeypatch):
    """current_agent_name lives on the shared LLM instance, so a second agent's
    set_current_agent() can overwrite it while the first agent is still
    awaiting its own completion.

    The interleaving is forced with asyncio.Event coordination rather than a
    wall-clock sleep: the slow completion signals it has started and then
    waits for the fast completion to finish before it is allowed to return,
    so the ordering is deterministic instead of timing-dependent.
    """
    import litellm

    collector = get_token_collector()
    collector.reset()
    llm = LLM(model="custom/test-model", api_key="test")

    slow_started = asyncio.Event()
    fast_done = asyncio.Event()

    def _usage_response(prompt_tokens):
        return {
            "choices": [{"message": {"content": "ok"}}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 1},
        }

    async def fake_acompletion(**kwargs):
        prompt = kwargs["messages"][-1]["content"]
        if prompt == "slow-agent-prompt":
            slow_started.set()
            await fast_done.wait()
            return _usage_response(100)
        await slow_started.wait()
        response = _usage_response(5)
        fast_done.set()
        return response

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)

    async def run_agent(name, prompt):
        llm.set_current_agent(name)
        await llm._acompletion_with_retry(
            messages=[{"role": "user", "content": prompt}], model=llm.model
        )

    await asyncio.gather(
        run_agent("SlowAgent", "slow-agent-prompt"),
        run_agent("FastAgent", "fast-agent-prompt"),
    )

    by_agent = collector.get_session_summary()["by_agent"]
    assert by_agent["SlowAgent"]["input_tokens"] == 100
    assert by_agent["FastAgent"]["input_tokens"] == 5


@pytest.mark.parametrize("stop", ["close", "wrapped-close", "read-error", "exhausted"])
def test_sync_response_stream_closes_provider_on_early_exit(monkeypatch, tmp_path, stop):
    import litellm
    from praisonaiagents.telemetry import token_collector

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    collector = token_collector.TokenCollector()
    monkeypatch.setattr(token_collector, "_token_collector", collector)
    read_error = RuntimeError("provider read failed")
    events = []

    class ProviderStream:
        def __iter__(self):
            yield SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content="hello"))],
                usage=SimpleNamespace(prompt_tokens=12, completion_tokens=3),
            )
            events.append("read")
            if stop == "read-error":
                raise read_error

        def close(self):
            events.append("close")
            if stop == "read-error":
                raise OSError("cleanup failed")

    class WrappedStream:
        # LiteLLM can expose the sync transport only on completion_stream.
        completion_stream = ProviderStream()

        def __iter__(self):
            return iter(self.completion_stream)

    provider = WrappedStream() if stop == "wrapped-close" else ProviderStream()
    monkeypatch.setattr(litellm, "completion", lambda **kwargs: provider)
    stream = LLM(model="custom/test-model", api_key="test").get_response_stream(prompt="hi")
    assert next(stream) == "hello"
    if stop == "exhausted":
        assert list(stream) == []
        assert collector.get_session_summary()["total_interactions"] == 1
        return
    if stop == "read-error":
        with pytest.raises(RuntimeError) as caught:
            next(stream)
        assert caught.value is read_error
        assert events == ["read", "close"]
    else:
        stream.close()
        assert events == ["close"]
    assert collector.get_session_summary()["total_interactions"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("close_at", ["unread", "partial-usage", "pending-read"])
async def test_async_completion_stream_closes_without_recording_partial_usage(monkeypatch, close_at):
    import litellm
    from praisonaiagents.telemetry import token_collector

    collector = token_collector.TokenCollector()
    monkeypatch.setattr(token_collector, "_token_collector", collector)
    usage_chunk = SimpleNamespace(usage=SimpleNamespace(prompt_tokens=12, completion_tokens=3))
    reads, closes = [], []
    reading, closed = asyncio.Event(), asyncio.Event()

    class ProviderStream:
        def __aiter__(self):
            return self

        async def __anext__(self):
            if not reads:
                reads.append(usage_chunk)
                return usage_chunk
            reading.set()
            await closed.wait()
            raise StopAsyncIteration

        async def aclose(self):
            closes.append(self)
            closed.set()

    provider_stream = ProviderStream()

    async def fake_acompletion(**kwargs):
        return provider_stream

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    llm = LLM(model="custom/test-model", api_key="test")
    stream = await llm._acompletion_with_retry(model=llm.model, stream=True)
    if close_at != "unread":
        assert await anext(stream) is usage_chunk

    pending = asyncio.create_task(anext(stream)) if close_at == "pending-read" else None
    try:
        if pending is not None:
            await asyncio.wait_for(reading.wait(), timeout=5)
        await asyncio.wait_for(stream.aclose(), timeout=5)
        assert closes == [provider_stream]
        if pending is not None:
            with pytest.raises(StopAsyncIteration):
                await asyncio.wait_for(pending, timeout=5)
    finally:
        if pending is not None:
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)

    assert bool(reads) == (close_at != "unread")
    assert collector.get_session_summary()["total_interactions"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("stream_options", [None, {"include_usage": False}], ids=["automatic", "explicit"])
async def test_async_completion_stream_options_follow_failover_target(monkeypatch, stream_options):
    import litellm
    from praisonaiagents.llm.failover import AuthProfile, FailoverManager

    primary, backup = "openai/local-model", "anthropic/claude-haiku-4-5"
    manager = FailoverManager()
    manager.add_profile(AuthProfile(name="primary", provider="openai", api_key="sk-primary"))
    manager.add_profile(AuthProfile(name="backup", provider="anthropic", api_key="sk-backup", model=backup, priority=1))
    monkeypatch.setattr(
        litellm, "get_supported_openai_params", lambda model: ["stream_options"] if model == primary else [],
    )
    attempts = []

    async def chunks():
        yield SimpleNamespace(usage=None)

    async def fake_acompletion(**kwargs):
        attempts.append(kwargs)
        if kwargs["model"] == primary:
            raise Exception("AuthenticationError: 401 Unauthorized")
        return chunks()

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    decide = LLM.resolve_failover_decision  # the profile switch, without its one-second pause
    monkeypatch.setattr(LLM, "resolve_failover_decision", lambda *args: replace(decide(*args), backoff_ms=0))
    llm = LLM(model=primary, failover_manager=manager)
    params = {} if stream_options is None else {"stream_options": stream_options}
    stream = await llm._acompletion_with_retry(model=primary, stream=True, **params)
    await stream.aclose()

    assert [attempt["model"] for attempt in attempts] == [primary, backup]
    if stream_options is None:
        assert attempts[0]["stream_options"] == {"include_usage": True}
        assert "stream_options" not in attempts[1]
    else:
        assert [attempt["stream_options"] for attempt in attempts] == [stream_options, stream_options]


@pytest.mark.asyncio
async def test_async_completion_stream_options_follow_explicit_provider(monkeypatch):
    import litellm

    model = "production-deployment"
    lookups = []
    requests = []

    def supported_params(model, custom_llm_provider=None):
        lookups.append((model, custom_llm_provider))
        return ["stream_options"] if custom_llm_provider == "azure" else []

    async def fake_acompletion(**kwargs):
        requests.append(kwargs)

        async def chunks():
            yield SimpleNamespace(usage=None)

        return chunks()

    monkeypatch.setattr(litellm, "get_supported_openai_params", supported_params)
    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    llm = LLM(model=model, api_key="test")
    for provider in ("custom", "azure", "azure"):
        stream = await llm._acompletion_with_retry(
            model=model, stream=True, custom_llm_provider=provider,
        )
        await stream.aclose()

    assert lookups == [(model, "custom"), (model, "azure")]
    assert [request.get("stream_options") for request in requests] == [
        None, {"include_usage": True}, {"include_usage": True},
    ]
