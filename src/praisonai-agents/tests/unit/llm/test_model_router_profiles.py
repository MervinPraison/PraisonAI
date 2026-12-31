"""ModelRouter's built-in catalogue (#7719)."""

from collections import Counter
from types import SimpleNamespace

import pytest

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
    from praisonaiagents.agent.router_agent import RouterAgent

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    agent = RouterAgent(
        models=["gpt-4o-mini", "gpt-4o"], routing_strategy="manual",
        fallback_model="gpt-4o-mini", instructions="Summarize the note.",
        api_key="fixture-key", output="silent", rules=False,
    )

    def fixture_completion(messages, **kwargs):
        return SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(content=agent.llm, tool_calls=None),
                finish_reason="stop",
            )],
            usage=SimpleNamespace(prompt_tokens=500, completion_tokens=500, total_tokens=1000),
        )

    monkeypatch.setattr(agent, "_chat_completion_with_retry", fixture_completion)
    assert agent.execute("Read the fixture.") == "gpt-4o-mini"
    assert agent.get_usage_report()["total_cost_estimate"] == pytest.approx(0.000375)


TASKS = {
    TaskComplexity.SIMPLE: "What is 2+2?",
    TaskComplexity.MODERATE: "Summarize this article",
    TaskComplexity.COMPLEX: "Implement and debug a parser",
    TaskComplexity.VERY_COMPLEX: "Deep dive research and system design",
}


@pytest.mark.parametrize("task", TASKS.values())
@pytest.mark.parametrize("budget_conscious", [True, False])
@pytest.mark.parametrize("preferred", [None, ["openai"]])
def test_automatic_choice_is_never_a_retiring_model(task, budget_conscious, preferred):
    chosen = ModelRouter(preferred_providers=preferred).select_model(task, budget_conscious=budget_conscious)
    assert chosen not in {"gpt-4o", "gpt-4o-mini"}


@pytest.mark.parametrize("budget_conscious", [True, False])
def test_preferred_openai_keeps_a_model_rated_for_complex_work(budget_conscious):
    router = ModelRouter(preferred_providers=["openai"])
    chosen = router.select_model(TASKS[TaskComplexity.COMPLEX], budget_conscious=budget_conscious)
    assert chosen == "gpt-6.2-sol"


def test_each_retiring_model_is_dominated_by_a_current_one():
    names = [m.name for m in ModelRouter.DEFAULT_MODELS]
    for old, new in (("gpt-4o", "gpt-6.2-sol"), ("gpt-4o-mini", "gpt-6-luna")):
        a, b = ModelRouter().get_model_info(old), ModelRouter().get_model_info(new)
        assert names.index(new) < names.index(old)
        assert b.cost_per_1k_tokens < a.cost_per_1k_tokens
        assert b.complexity_range == a.complexity_range
        assert set(b.capabilities) >= set(a.capabilities)
        assert b.context_window >= a.context_window


def test_named_retiring_models_are_still_used():
    from praisonaiagents.agent.router_agent import RouterAgent

    task = TASKS[TaskComplexity.COMPLEX]
    named = [ModelRouter().get_model_info("gpt-4o")]
    assert ModelRouter(models=named).select_model(task) == "gpt-4o"
    assert ModelRouter()._select_model(task, allowed_models=["gpt-6-luna", "gpt-4o"]) == "gpt-4o"

    router = ModelRouter(preferred_providers=["openai"])
    listed = RouterAgent(models=["gpt-4o-mini", "gpt-4o"], model_router=router, instructions="x", api_key="k", rules=False)
    assert listed._select_model_for_task(task) == "gpt-4o"
    unlisted = RouterAgent(model_router=router, instructions="x", api_key="k", rules=False)
    assert unlisted._select_model_for_task(task) == "gpt-6.2-sol"
    manual = RouterAgent(
        primary_model="gpt-4o", routing_strategy="manual", instructions="x", api_key="k", rules=False
    )
    assert manual._route("Implement and debug a parser") == "gpt-4o"


def test_retiring_models_disable_auto_select():
    router = ModelRouter()
    for retiring in ("gpt-4o", "gpt-4o-mini"):
        assert router.get_model_info(retiring).auto_select is False
    for current in ("gpt-6-luna", "gpt-6.2-sol"):
        assert router.get_model_info(current).auto_select is True


def test_auto_select_false_prevents_failover_and_cost_routing():
    from dataclasses import replace
    from praisonaiagents.agent.router_agent import RouterAgent

    router = ModelRouter()
    luna = router.get_model_info("gpt-6-luna")
    gpt4o = router.get_model_info("gpt-4o")
    cheap_retiring = replace(router.get_model_info("gpt-4o-mini"), cost_per_1k_tokens=0.00001)

    # Even if gpt-4o is the only COMPLEX-tier model in the pool, auto-selection
    # must not pick an auto_select=False model when active profiles exist.
    partial_router = ModelRouter(models=[luna, gpt4o], default_model="gpt-6-luna")
    assert partial_router.select_model(TASKS[TaskComplexity.COMPLEX]) == "gpt-6-luna"

    # Even if a retiring model is cheaper, auto-selection must skip it.
    cost_router = ModelRouter(models=[cheap_retiring, luna])
    assert cost_router.select_model(TASKS[TaskComplexity.SIMPLE], budget_conscious=True) == "gpt-6-luna"

    # RouterAgent without explicit models= must also respect auto_select=False.
    agent = RouterAgent(
        model_router=ModelRouter(models=[cheap_retiring, luna, gpt4o]),
        instructions="x",
        api_key="k",
        rules=False,
    )
    assert agent.llm == "gpt-6-luna"
    assert agent._select_model_for_task(TASKS[TaskComplexity.SIMPLE]) == "gpt-6-luna"
    assert agent._select_model_for_task(TASKS[TaskComplexity.COMPLEX]) == "gpt-6-luna"

