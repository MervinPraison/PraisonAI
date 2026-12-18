"""ModelRouter's built-in catalogue (#7719)."""

from collections import Counter

from praisonaiagents.llm.model_router import ModelRouter, TaskComplexity


def test_default_models_have_unique_names():
    counts = Counter(m.name for m in ModelRouter.DEFAULT_MODELS)
    assert [name for name, n in counts.items() if n > 1] == []


def test_gpt_4o_mini_keeps_its_own_price_and_tier():
    info = ModelRouter().get_model_info("gpt-4o-mini")
    assert info.cost_per_1k_tokens == 0.000375
    assert info.complexity_range == (TaskComplexity.SIMPLE, TaskComplexity.MODERATE)


def test_mid_tier_openai_profile_is_gpt_4o():
    info = ModelRouter().get_model_info("gpt-4o")
    assert info is not None
    assert info.cost_per_1k_tokens == 0.00625
    assert info.complexity_range == (TaskComplexity.MODERATE, TaskComplexity.COMPLEX)


def test_router_agent_reports_the_selected_profile_price(tmp_path, monkeypatch):
    from praisonaiagents.agent import router_agent

    class FixtureLLM:
        def __init__(self, model, **kwargs):
            self.model = model

        def get_response(self, **kwargs):
            return self.model, router_agent.TokenUsage(prompt_tokens=500, completion_tokens=500, total_tokens=1000)

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(router_agent, "LLM", FixtureLLM)
    agent = router_agent.RouterAgent(
        models=["gpt-4o-mini", "gpt-4o"], routing_strategy="manual",
        fallback_model="gpt-4o-mini", instructions="Summarize the note.",
        api_key="fixture-key", output="silent",
    )

    assert agent.execute("Read the fixture.") == "gpt-4o-mini"
    assert agent.get_usage_report()["total_cost_estimate"] == 0.000375
