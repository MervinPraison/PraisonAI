"""Unit tests for ModelRouter allowed_models filtering and RouterAgent per-turn routing."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from praisonaiagents.agent.router_agent import RouterAgent
from praisonaiagents.errors import PraisonAIError
from praisonaiagents.llm.model_router import ModelProfile, ModelRouter, TaskComplexity


def _make_completion(text: str):
    """Build a minimal OpenAI-style chat completion response object."""
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text, tool_calls=None), finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )


def test_default_models_has_no_duplicate_names_and_correct_gpt4o_mini_cost():
    router = ModelRouter()
    names = [m.name for m in router.DEFAULT_MODELS]
    assert len(names) == len(set(names)), f"Duplicate model entries: {names}"

    info = router.get_model_info("gpt-4o-mini")
    assert info is not None
    assert info.cost_per_1k_tokens == pytest.approx(0.000375)


def test_select_model_respects_allowed_models_across_complexities():
    router = ModelRouter()
    allowed = ["gpt-4o-mini", "claude-sonnet-5-5"]

    assert router._select_model("What is 2+2?", allowed_models=allowed) == "gpt-4o-mini"
    assert router._select_model("Summarize this article", budget_conscious=True, allowed_models=allowed) == "gpt-4o-mini"
    assert (
        router._select_model("Summarize this article", budget_conscious=False, allowed_models=allowed)
        == "claude-sonnet-5-5"
    )
    assert router._select_model("Implement and debug a parser", allowed_models=allowed) == "claude-sonnet-5-5"
    assert router._select_model("Deep dive research and system design", allowed_models=allowed) == "claude-sonnet-5-5"


@pytest.mark.parametrize("allowed", [[], ["custom-fast-v1"]])
def test_select_model_requires_declared_profiles(allowed):
    router = ModelRouter(cost_threshold=0.003)

    with pytest.raises(PraisonAIError, match="No allowed model") as exc:
        router._select_model(
            "Analyze the report",
            required_capabilities=["function-calling"],
            tools_required=["read_fixture"],
            context_size=100000,
            allowed_models=allowed,
        )
    assert isinstance(exc.value, ValueError)


def test_select_model_enforces_zero_cost_ceiling():
    router = ModelRouter(cost_threshold=0)

    with pytest.raises(PraisonAIError, match="No allowed model"):
        router._select_model("Read the report", allowed_models=["gpt-4o-mini"])


def test_select_model_nearest_tier_fallback_stays_within_allowed_models():
    router = ModelRouter()
    allowed = ["gpt-6-luna", "gpt-4o-mini"]
    selected = router._select_model("Deep dive research and system design", allowed_models=allowed)
    assert selected in allowed


def test_router_agent_fallback_defaults_to_configured_model(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")
    agent = RouterAgent(
        name="r",
        instructions="x",
        rules=False,
        models=["gpt-4o-mini", "claude-sonnet-5-5"],
    )
    assert agent.fallback_model == "gpt-4o-mini"


def test_router_agent_routes_across_start_chat_run_and_execute(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")
    agent = RouterAgent(
        name="r",
        instructions="You are helpful.",
        rules=False,
        output="silent",
        models=["gpt-4o-mini", "claude-sonnet-5-5"],
    )
    base_llm = agent.llm
    seen_models = []
    seen_backends = []

    def fake_openai_completion(messages, **kwargs):
        seen_models.append(agent.llm)
        seen_backends.append("openai")
        return _make_completion(f"answered-by:{agent.llm}")

    def fake_claude_response(**kwargs):
        seen_models.append(agent.llm)
        seen_backends.append("custom_llm")
        return f"answered-by:{agent.llm}"

    monkeypatch.setattr(agent, "_chat_completion_with_retry", fake_openai_completion)
    agent._llm_instances["claude-sonnet-5-5"] = SimpleNamespace(
        model="claude-sonnet-5-5",
        get_response=fake_claude_response,
    )

    r1 = agent.start("What is 2+2?")
    r2 = agent.start("Deep dive research and system design")
    r3 = agent.chat("Implement and debug a parser")
    r4 = agent.run("What is 2+2?")
    r5 = agent.execute("Deep dive research and system design", context="extra context")

    assert seen_models == [
        "gpt-4o-mini",
        "claude-sonnet-5-5",
        "claude-sonnet-5-5",
        "gpt-4o-mini",
        "claude-sonnet-5-5",
    ]
    assert seen_backends == [
        "openai",
        "custom_llm",
        "custom_llm",
        "openai",
        "custom_llm",
    ]
    assert "answered-by:gpt-4o-mini" in r1
    assert "answered-by:claude-sonnet-5-5" in r2
    assert "answered-by:claude-sonnet-5-5" in r3
    assert "answered-by:gpt-4o-mini" in r4
    assert "answered-by:claude-sonnet-5-5" in r5

    # Turn-scoped override must never mutate the shared base model.
    assert agent.llm == base_llm
    # Chat history is preserved across routed turns.
    assert len(agent.chat_history) >= 10
    # Usage stats track both models.
    report = agent.get_usage_report()
    assert report["model_usage"]["gpt-4o-mini"]["calls"] == 2
    assert report["model_usage"]["claude-sonnet-5-5"]["calls"] == 3
    assert report["total_calls"] == 5


def test_router_agent_routes_async_with_concurrent_turn_isolation(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")
    agent = RouterAgent(
        name="r-async",
        instructions="You are helpful.",
        rules=False,
        output="silent",
        models=["gpt-4o-mini", "claude-sonnet-5-5"],
    )
    base_llm = agent.llm

    async def fake_async_completion(*args, **kwargs):
        observed_before = agent.llm
        await asyncio.sleep(0.01)
        observed_after = agent.llm
        assert observed_before == observed_after
        return _make_completion(f"async:{observed_after}")

    async def fake_claude_async_response(**kwargs):
        observed_before = agent.llm
        await asyncio.sleep(0.01)
        observed_after = agent.llm
        assert observed_before == observed_after
        return f"async:{observed_after}"

    monkeypatch.setattr(agent, "_execute_unified_achat_completion", fake_async_completion)
    agent._llm_instances["claude-sonnet-5-5"] = SimpleNamespace(
        model="claude-sonnet-5-5",
        get_response_async=fake_claude_async_response,
    )

    async def _run():
        return await asyncio.gather(
            agent.achat("What is 2+2?"),
            agent.achat("Deep dive research and system design"),
        )

    res_simple, res_complex = asyncio.run(_run())
    assert "async:gpt-4o-mini" in res_simple
    assert "async:claude-sonnet-5-5" in res_complex
    assert agent.llm == base_llm


def test_router_agent_preserves_agent_tools_and_manual_strategy(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")

    def sample_tool(x: str) -> str:
        """Echo input."""
        return x

    agent = RouterAgent(
        name="r-manual",
        instructions="You are helpful.",
        rules=False,
        output="silent",
        models=["gpt-4o-mini", "claude-sonnet-5-5"],
        routing_strategy="manual",
        primary_model="claude-sonnet-5-5",
        tools=[sample_tool],
    )
    captured = []

    def fake_claude_response(**kwargs):
        captured.append((agent.llm, kwargs.get("tools")))
        return "ok"

    agent._llm_instances["claude-sonnet-5-5"] = SimpleNamespace(
        model="claude-sonnet-5-5",
        get_response=fake_claude_response,
    )

    agent.execute("What is 2+2?")
    assert len(captured) == 1
    assert captured[0][0] == "claude-sonnet-5-5"
    assert captured[0][1] is not None
    assert len(captured[0][1]) == 1


def test_router_agent_routes_inside_agent_team(monkeypatch):
    from praisonaiagents import AgentTeam, Task

    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")
    agent = RouterAgent(
        name="team-router",
        instructions="You are helpful.",
        rules=False,
        output="silent",
        models=["gpt-4o-mini", "claude-sonnet-5-5"],
    )
    seen_models = []

    def fake_completion(messages, **kwargs):
        seen_models.append(agent.llm)
        return _make_completion(f"team:{agent.llm}")

    def fake_claude_response(**kwargs):
        seen_models.append(agent.llm)
        return f"team:{agent.llm}"

    monkeypatch.setattr(agent, "_chat_completion_with_retry", fake_completion)
    agent._llm_instances["claude-sonnet-5-5"] = SimpleNamespace(
        model="claude-sonnet-5-5",
        get_response=fake_claude_response,
    )

    t1 = Task(description="What is 2+2?", expected_output="A number", agent=agent)
    t2 = Task(
        description="Deep dive research and system design for a distributed cache",
        expected_output="A design",
        agent=agent,
    )
    team = AgentTeam(agents=[agent], tasks=[t1, t2], output="silent")
    team.start()

    assert seen_models == ["gpt-4o-mini", "claude-sonnet-5-5"]
    assert agent.llm == "gpt-4o-mini"


def test_router_agent_routes_bare_non_openai_model_to_custom_llm_backend(monkeypatch):
    """P1-1: Bare non-OpenAI names (e.g. claude-sonnet-5-5) must use custom LLM backend, not OpenAI."""
    pytest.importorskip("litellm")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")
    agent = RouterAgent(
        name="r-provider",
        instructions="You are helpful.",
        rules=False,
        output="silent",
        models=["gpt-4o-mini", "claude-sonnet-5-5"],
    )

    openai_state = agent._build_turn_model_state("gpt-4o-mini")
    assert openai_state["using_custom_llm"] is False
    assert openai_state["llm_instance"] is None

    claude_state = agent._build_turn_model_state("claude-sonnet-5-5")
    assert claude_state["using_custom_llm"] is True
    assert claude_state["llm_instance"] is not None
    assert claude_state["llm_instance"].model == "claude-sonnet-5-5"
    assert claude_state["llm_instance"]._detect_provider() == "anthropic"

    # Other bare non-OpenAI families also route through the custom LLM backend.
    for bare_model in ("gemini-2.5-flash", "deepseek-chat", "mistral-large"):
        state = agent._build_turn_model_state(bare_model)
        assert state["using_custom_llm"] is True
        assert state["llm_instance"] is not None


def test_router_agent_fallback_model_runs_on_outage_sync_and_async(monkeypatch):
    """P1-2: Configured fallback_model must recover when the selected model hits a provider outage."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")
    agent = RouterAgent(
        name="r-fallback",
        instructions="You are helpful.",
        rules=False,
        output="silent",
        models=["claude-sonnet-5-5"],
        fallback_model="gpt-6-luna",
    )
    assert "gpt-6-luna" in agent.fallback_models

    def _failing_sync(**kwargs):
        raise RuntimeError("503 Service Unavailable")

    async def _failing_async(**kwargs):
        raise RuntimeError("503 Service Unavailable")

    def _working_sync(**kwargs):
        return "recovered-sync"

    async def _working_async(**kwargs):
        return "recovered-async"

    agent._llm_instances["claude-sonnet-5-5"] = SimpleNamespace(
        model="claude-sonnet-5-5",
        get_response=_failing_sync,
        get_response_async=_failing_async,
    )
    agent._llm_instances["gpt-6-luna"] = SimpleNamespace(
        model="gpt-6-luna",
        get_response=_working_sync,
        get_response_async=_working_async,
    )

    sync_res = agent.execute("Implement and debug a parser")
    assert sync_res == "recovered-sync"
    assert agent.model_usage_stats["gpt-6-luna"]["calls"] == 1

    async_res = asyncio.run(agent.achat("Implement and debug a parser"))
    assert async_res == "recovered-async"
    assert agent.model_usage_stats["gpt-6-luna"]["calls"] == 2


def test_router_agent_preserves_inherited_auth_for_same_provider_only(monkeypatch):
    """P1-3: Inherited subscription auth must be preserved for same-provider models and not leaked cross-provider."""
    pytest.importorskip("litellm")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")
    monkeypatch.setenv("ANTHROPIC_TOKEN", "sk-ant-oat-fake")
    agent = RouterAgent(
        name="r-auth",
        instructions="You are helpful.",
        rules=False,
        output="silent",
        models=["anthropic/claude-sonnet-5-5", "anthropic/claude-opus-5-5", "openai/gpt-4o-mini"],
        primary_model="anthropic/claude-sonnet-5-5",
        auth="claude-code",
    )

    primary_state = agent._build_turn_model_state("anthropic/claude-sonnet-5-5")
    assert primary_state["using_custom_llm"] is True
    assert getattr(primary_state["llm_instance"], "_auth_provider_id", None) == "claude-code"

    sibling_state = agent._build_turn_model_state("anthropic/claude-opus-5-5")
    assert sibling_state["using_custom_llm"] is True
    assert getattr(sibling_state["llm_instance"], "_auth_provider_id", None) == "claude-code"

    other_provider_state = agent._build_turn_model_state("openai/gpt-4o-mini")
    assert other_provider_state["using_custom_llm"] is True
    assert getattr(other_provider_state["llm_instance"], "_auth_provider_id", None) is None


def test_router_agent_propagates_custom_llm_init_error(monkeypatch):
    """Security: Failed custom LLM init must raise instead of falling back to global OpenAI client."""
    import praisonaiagents.agent.router_agent as router_mod

    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")
    agent = RouterAgent(
        name="r-err",
        instructions="You are helpful.",
        rules=False,
        output="silent",
        models=["gpt-4o-mini", "anthropic/claude-sonnet-5-5"],
    )

    failure = RuntimeError("custom backend init failed")

    def _boom(**kwargs):
        raise failure

    warnings = []
    monkeypatch.setattr(router_mod, "LLM", _boom)
    monkeypatch.setattr(router_mod.logger, "warning", warnings.append)

    with pytest.raises(RuntimeError) as caught:
        agent._build_turn_model_state("anthropic/claude-sonnet-5-5")

    assert caught.value is failure
    assert warnings == []


def test_router_agent_concurrent_async_turns_do_not_overcount_usage(monkeypatch):
    """Concurrent achat calls record each completion once."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")
    agent = RouterAgent(
        name="r-concurrent-usage",
        instructions="You are helpful.",
        rules=False,
        output="silent",
        models=["gpt-6-luna", "gpt-4o-mini"],
    )
    async def fake_async_completion(*args, **kwargs):
        model = agent.llm
        tokens = 15 if model == "gpt-6-luna" else 30
        await asyncio.sleep(0)
        agent._record_llm_usage(tokens, 0, tokens * 0.001)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=f"ok:{model}", tool_calls=None), finish_reason="stop")],
            usage=None,
        )

    monkeypatch.setattr(agent, "_execute_unified_achat_completion", fake_async_completion)

    # Force distinct models for the two prompts so we can check per-model attribution
    selected_seq = iter(["gpt-6-luna", "gpt-4o-mini"])
    monkeypatch.setattr(agent, "_route", lambda prompt, tools=None: next(selected_seq))

    async def _run():
        return await asyncio.gather(
            agent.achat("turn 1"),
            agent.achat("turn 2"),
        )

    asyncio.run(_run())
    assert agent.model_usage_stats["gpt-6-luna"]["tokens"] == 15
    assert agent.model_usage_stats["gpt-4o-mini"]["tokens"] == 30
    assert (
        agent.model_usage_stats["gpt-6-luna"]["tokens"]
        + agent.model_usage_stats["gpt-4o-mini"]["tokens"]
        == 45
    )


def test_select_model_raises_when_no_allowed_model_meets_hard_requirements():
    """P2-2: Fallback must relax only complexity tier, never mandatory capabilities/context/cost."""
    router = ModelRouter()

    with pytest.raises(ValueError, match="allowed model"):
        router._select_model(
            "Analyze this image",
            required_capabilities=["vision"],
            allowed_models=["gpt-4o-mini"],
        )

    with pytest.raises(ValueError, match="allowed model"):
        router._select_model(
            "Summarize this long document",
            context_size=200000,
            allowed_models=["gpt-4o-mini"],
        )

    budget_router = ModelRouter(cost_threshold=0.0001)
    with pytest.raises(ValueError, match="allowed model"):
        budget_router._select_model(
            "What is 2+2?",
            allowed_models=["gpt-4o-mini"],
        )



@pytest.mark.parametrize("asynchronous", [False, True])
def test_router_routes_with_positional_chat_tools(monkeypatch, asynchronous):
    from praisonaiagents import Agent

    agent = RouterAgent(instructions="Help", rules=False, models=["gpt-4o-mini"])
    tools = [lambda: "tool result"]
    routed = []

    def select(task_description, tools=None, context_size=None):
        routed.append(tools)
        return "gpt-4o-mini"

    monkeypatch.setattr(agent, "_select_model_for_task", select)
    if asynchronous:
        async def respond(self, prompt, temperature=None, tools=None):
            return "done"

        monkeypatch.setattr(Agent, "achat", respond)
        result = asyncio.run(agent.achat("task", None, tools))
    else:
        def respond(self, prompt, temperature=None, tools=None):
            return "done"

        monkeypatch.setattr(Agent, "chat", respond)
        result = agent.chat("task", None, tools)

    assert result == "done"
    assert routed == [tools]


@pytest.mark.parametrize("entry_point", ["start", "iter_stream"])
def test_router_routes_stream_without_exposing_selected_model(monkeypatch, entry_point):
    from praisonaiagents import Agent

    agent = RouterAgent(instructions="Help", rules=False, output="silent", models=["gpt-4o-mini", "claude-sonnet-5-5"])
    agent._llm_instances["claude-sonnet-5-5"] = SimpleNamespace(model="claude-sonnet-5-5")
    monkeypatch.setattr(agent, "_select_model_for_task", lambda *args, **kwargs: "claude-sonnet-5-5")

    def stream(self, prompt, **kwargs):
        yield self.llm
        yield self.llm

    monkeypatch.setattr(Agent, "_start_stream_impl", stream)
    result = getattr(agent, entry_point)("task", stream=True)
    try:
        assert next(result) == "claude-sonnet-5-5"
        assert agent.llm == "gpt-4o-mini"
        assert list(result) == ["claude-sonnet-5-5"]
    finally:
        result.close()
    assert agent.llm == "gpt-4o-mini"


def test_router_accounts_for_overlapping_stream_and_async_turns(monkeypatch):
    from praisonaiagents import Agent

    agent = RouterAgent(
        instructions="Help", rules=False, output="silent",
        models=["gpt-4o-mini", "gpt-6-luna"],
    )
    models = {"stream": "gpt-4o-mini", "async": "gpt-6-luna"}
    monkeypatch.setattr(agent, "_route", lambda prompt, tools=None: models[prompt])

    def stream(self, prompt, **kwargs):
        self._record_llm_usage(10, 5, 0.02)
        yield "first chunk"
        self._record_llm_usage(3, 4, 0.01)
        yield "second chunk"

    async def respond(self, prompt, *args, **kwargs):
        self._record_llm_usage(20, 10, 0.05)
        return "async reply"

    monkeypatch.setattr(Agent, "_start_stream_impl", stream)
    monkeypatch.setattr(Agent, "achat", respond)

    with ThreadPoolExecutor(max_workers=1) as executor:
        result = agent.start("stream", stream=True)
        try:
            assert next(result) == "first chunk"
            assert executor.submit(lambda: asyncio.run(agent.achat("async"))).result(timeout=5) == "async reply"
            assert list(result) == ["second chunk"]
        finally:
            result.close()

    report = agent.get_usage_report()
    stream_stats = report["model_usage"]["gpt-4o-mini"]
    async_stats = report["model_usage"]["gpt-6-luna"]
    assert stream_stats == {"calls": 1, "tokens": 22, "cost": pytest.approx(0.03)}
    assert async_stats == {"calls": 1, "tokens": 30, "cost": pytest.approx(0.05)}
    assert agent._run_spend() == (pytest.approx(0.08), 52)


@pytest.mark.parametrize("record_usage", [False, True])
def test_router_keeps_recorded_usage_when_stream_is_closed(monkeypatch, record_usage):
    from praisonaiagents import Agent

    model = "gpt-4o-mini"
    agent = RouterAgent(instructions="Help", rules=False, output="silent", models=[model])

    def stream(self, prompt, **kwargs):
        if record_usage:
            self._record_llm_usage(5, 4, 0.01)
        yield "first chunk"
        yield "second chunk"

    monkeypatch.setattr(Agent, "_start_stream_impl", stream)
    result = agent.start("task", stream=True)
    try:
        assert next(result) == "first chunk"
    finally:
        result.close()

    recorded = agent.get_usage_report()["model_usage"][model]
    if record_usage:
        assert recorded == {"calls": 1, "tokens": 9, "cost": pytest.approx(0.01)}
    else:
        assert recorded == {"calls": 0, "tokens": 0, "cost": 0.0}


def test_router_fallback_chain_uses_one_order_for_the_entire_turn():
    agent = RouterAgent(
        instructions="Help",
        rules=False,
        models=["gpt-4o-mini"],
        fallback_models=["gpt-6-luna", "gpt-4o"],
        fallback_model="gpt-4o",
    )
    with agent._turn_model("gpt-4o-mini"):
        assert agent._get_next_fallback_model(0) == "gpt-6-luna"
        agent.llm = "gpt-6-luna"
        assert agent._get_next_fallback_model(1) == "gpt-4o"


@pytest.mark.parametrize("model_config", [{}, {"base_url": "https://other.example.invalid/v1"}])
def test_router_preserves_explicit_shared_gateway(monkeypatch, model_config):
    import praisonaiagents.agent.router_agent as router_module

    captured = {}
    monkeypatch.setattr(router_module, "LLM", lambda **params: captured.update(params) or object())
    shared_endpoint = "https://gateway.example.invalid/v1"
    agent = RouterAgent(
        instructions="Help",
        rules=False,
        models={"gpt-4o-mini": {}, "claude-sonnet-5-5": model_config},
        primary_model="gpt-4o-mini",
        base_url=shared_endpoint,
        api_key="fixture-key",
    )

    agent._get_or_create_llm_instance("claude-sonnet-5-5")

    assert captured["base_url"] == model_config.get("base_url", shared_endpoint)
    assert captured.get("api_key") == (None if model_config else "fixture-key")


@pytest.mark.parametrize("binding", ["shared", "separate", "explicit"])
def test_router_keeps_inherited_settings_with_their_endpoint(monkeypatch, binding):
    import praisonaiagents.agent.router_agent as router_module

    primary = "openai/gpt-4o-mini"
    secondary = "openai/gpt-4o"
    shared_endpoint = "https://shared.example.invalid/v1"
    other_endpoint = "https://other.example.invalid/v1"
    inherited_key, inherited_auth = object(), object()
    explicit_key, explicit_auth = object(), object()
    config = {"base_url": shared_endpoint if binding == "shared" else other_endpoint}
    if binding == "explicit":
        config.update(api_key=explicit_key, auth=explicit_auth)

    agent = RouterAgent(
        instructions="Help", rules=False, primary_model=primary,
        models={primary: {}, secondary: config},
    )
    monkeypatch.setattr(agent, "_base_url", shared_endpoint)
    monkeypatch.setattr(agent, "_api_key", inherited_key)
    monkeypatch.setattr(agent, "_llm_init_params", {
        "model": primary, "base_url": shared_endpoint,
        "api_key": inherited_key, "auth": inherited_auth,
    })
    captured = {}
    monkeypatch.setattr(router_module, "LLM", lambda **params: captured.update(params) or object())

    agent._get_or_create_llm_instance(secondary)

    assert captured["base_url"] == config["base_url"]
    expected = {
        "shared": (inherited_key, inherited_auth),
        "separate": (None, None),
        "explicit": (explicit_key, explicit_auth),
    }
    assert (captured.get("api_key"), captured.get("auth")) == expected[binding]


def test_router_usage_report_preserves_recorded_spend():
    agent = RouterAgent(instructions="Help", rules=False, models=["gpt-4o-mini"])
    agent.model_usage_stats["gpt-4o-mini"] = {"calls": 1, "tokens": 700, "cost": 0.1}

    report = agent.get_usage_report()

    assert report["total_cost_estimate"] == 0.1
    assert report["model_usage"]["gpt-4o-mini"]["cost"] == 0.1
    assert agent.model_usage_stats["gpt-4o-mini"]["cost"] == 0.1


def test_router_calls_custom_select_model_with_existing_keywords(monkeypatch):
    calls = []

    class CustomRouter(ModelRouter):
        def select_model(self, *, task_description, required_capabilities=None,
                         tools_required=None, context_size=None, budget_conscious=True):
            calls.append((task_description, required_capabilities, context_size))
            return "gpt-4o-mini"

    agent = RouterAgent(
        instructions="Help", rules=False, output="silent",
        models=["gpt-4o-mini", "gpt-6-luna"], model_router=CustomRouter(),
    )
    monkeypatch.setattr(
        agent, "_chat_completion_with_retry",
        lambda *args, **kwargs: _make_completion(f"answered by {agent.llm}"),
    )

    assert agent.chat("Read the fixture") == "answered by gpt-4o-mini"
    assert len(calls) == 1
    prompt, required_capabilities, context_size = calls[0]
    assert prompt == "Read the fixture"
    assert required_capabilities == []
    assert context_size > 0


def test_router_uses_caller_supplied_model_profile():
    name = "local/fixture-model"
    profile = ModelProfile(
        name=name,
        provider="local",
        complexity_range=(TaskComplexity.SIMPLE, TaskComplexity.COMPLEX),
        cost_per_1k_tokens=0,
        strengths=["local"],
        capabilities=["text", "function-calling"],
        context_window=2048,
    )
    agent = RouterAgent(
        instructions="Help", rules=False, output="silent",
        primary_model="gpt-4o-mini", models=[name],
        model_router=ModelRouter(models=[profile], cost_threshold=0),
    )
    agent._llm_instances[name] = SimpleNamespace(
        model=name, get_response=lambda **kwargs: f"answered by {agent.llm}"
    )

    assert agent.start("Read the fixture") == f"answered by {name}"


@pytest.mark.parametrize("routing_strategy", ["manual", "auto"])
def test_router_keeps_explicit_single_unregistered_model(routing_strategy):
    name = "local/fixture-model"
    agent = RouterAgent(
        instructions="Help", rules=False, output="silent",
        primary_model=name, models=[name], routing_strategy=routing_strategy,
    )
    agent._llm_instances[name] = SimpleNamespace(
        model=name, get_response=lambda **kwargs: f"answered by {agent.llm}"
    )

    assert agent.start("Read the fixture") == f"answered by {name}"


def test_router_rejects_unregistered_model_with_explicit_price_ceiling():
    name = "local/fixture-model"
    agent = RouterAgent(
        instructions="Help", rules=False, output="silent",
        primary_model="gpt-4o-mini", models=[name],
        model_router=ModelRouter(cost_threshold=0),
    )

    with pytest.raises(PraisonAIError, match="No allowed model"):
        agent.chat("Read the fixture")


def test_router_matches_provider_qualified_profiles_during_chat():
    cheaper_model = "openai/gpt-4o-mini"
    reasoning_model = "anthropic/claude-sonnet-5-5"
    agent = RouterAgent(
        instructions="Help", rules=False, output="silent",
        models=[cheaper_model, reasoning_model],
        primary_model=cheaper_model,
    )
    for model in (cheaper_model, reasoning_model):
        agent._llm_instances[model] = SimpleNamespace(
            model=model, get_response=lambda **kwargs: f"answered by {agent.llm}"
        )

    assert agent.start("What is 2+2?") == f"answered by {cheaper_model}"
    assert agent.start("Implement and debug a parser") == f"answered by {reasoning_model}"
    assert agent.model_router.estimate_cost(cheaper_model, 1000) == pytest.approx(0.000375)
    assert agent.model_router.get_model_info("openai/claude-sonnet-5-5") is None
