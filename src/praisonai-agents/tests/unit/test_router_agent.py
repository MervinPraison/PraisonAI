"""Unit tests for ModelRouter allowed_models filtering and RouterAgent per-turn routing."""

import asyncio
from types import SimpleNamespace

import pytest

from praisonaiagents.agent.router_agent import RouterAgent
from praisonaiagents.llm.model_router import ModelRouter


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
    assert info.cost_per_1k_tokens == pytest.approx(0.00075)


def test_select_model_respects_allowed_models_across_complexities():
    router = ModelRouter()
    allowed = ["gpt-4o-mini", "claude-sonnet-5-5"]

    assert router.select_model("What is 2+2?", allowed_models=allowed) == "gpt-4o-mini"
    assert router.select_model("Summarize this article", budget_conscious=True, allowed_models=allowed) == "gpt-4o-mini"
    assert (
        router.select_model("Summarize this article", budget_conscious=False, allowed_models=allowed)
        == "claude-sonnet-5-5"
    )
    assert router.select_model("Implement and debug a parser", allowed_models=allowed) == "claude-sonnet-5-5"
    assert router.select_model("Deep dive research and system design", allowed_models=allowed) == "claude-sonnet-5-5"


def test_select_model_unknown_allowed_models_use_neutral_profile():
    router = ModelRouter()
    allowed = ["custom-fast-v1", "custom-pro-v1"]
    selected = router.select_model("Deep dive research and system design", allowed_models=allowed)
    assert selected in allowed


def test_select_model_nearest_tier_fallback_stays_within_allowed_models():
    router = ModelRouter()
    allowed = ["gpt-6-luna", "gpt-4o-mini"]
    selected = router.select_model("Deep dive research and system design", allowed_models=allowed)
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

    def fake_completion(messages, **kwargs):
        seen_models.append(agent.llm)
        return _make_completion(f"answered-by:{agent.llm}")

    monkeypatch.setattr(agent, "_chat_completion_with_retry", fake_completion)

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

    monkeypatch.setattr(agent, "_execute_unified_achat_completion", fake_async_completion)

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

    def fake_completion(messages, **kwargs):
        captured.append((agent.llm, kwargs.get("tools")))
        return _make_completion("ok")

    monkeypatch.setattr(agent, "_chat_completion_with_retry", fake_completion)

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

    monkeypatch.setattr(agent, "_chat_completion_with_retry", fake_completion)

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

