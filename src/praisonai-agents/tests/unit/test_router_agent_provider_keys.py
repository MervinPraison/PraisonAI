"""Without models=, RouterAgent offers only models of providers that have a key."""
import pytest

from praisonaiagents.agent import RouterAgent
from praisonaiagents.llm import ModelRouter
from praisonaiagents.llm.model_router import ModelProfile, TaskComplexity

KEYS = [
    "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN",
    "GEMINI_API_KEY", "GOOGLE_API_KEY", "DEEPSEEK_API_KEY",
]
COMPLEX_TASK = "Refactor this Python module"


@pytest.fixture(autouse=True)
def no_keys(monkeypatch):
    for key in KEYS + ["OPENAI_BASE_URL", "OPENAI_API_BASE", "OPENAI_MODEL_NAME"]:
        monkeypatch.delenv(key, raising=False)


def _agent(**kwargs):
    return RouterAgent(name="Router", rules=False, output="silent", **kwargs)


def _providers(agent):
    return {agent.model_router.get_model_info(name).provider for name in agent.available_models}


@pytest.mark.parametrize("strategy", ["auto", "cost-optimized", "performance-optimized"])
def test_only_an_openai_key_selects_an_openai_model(monkeypatch, strategy):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")
    agent = _agent(routing_strategy=strategy)
    assert _providers(agent) == {"openai"}
    assert agent._select_model_for_task(COMPLEX_TASK) == "gpt-6.2-sol"


def test_each_key_adds_its_provider(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")
    monkeypatch.setenv("GOOGLE_API_KEY", "g-fake")
    assert _providers(_agent()) == {"openai", "google"}


def test_without_any_key_all_models_stay():
    agent = _agent(primary_model="gpt-6-luna")
    assert list(agent.available_models) == [m.name for m in ModelRouter.DEFAULT_MODELS]


def test_a_server_set_by_its_address_needs_no_key(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "a-fake")
    agent = _agent()
    assert _providers(agent) == {"openai", "anthropic"}
    assert agent._select_model_for_task("What is 2+2?") == "gpt-6-luna"


def test_a_primary_model_with_settings():
    agent = _agent(models=["gpt-6-luna"], primary_model={"model": "gpt-6-luna", "temperature": 0.2})
    assert agent.fallback_model == "gpt-6-luna"


def test_own_endpoint_and_named_models_are_not_filtered(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")
    gateway = _agent(base_url="http://127.0.0.1:9/v1", api_key="k")
    assert len(gateway.available_models) == len(ModelRouter.DEFAULT_MODELS)
    named = _agent(models=["gpt-6-luna", "claude-sonnet-5-5"])
    assert list(named.available_models) == ["gpt-6-luna", "claude-sonnet-5-5"]


def test_own_profiles_are_not_filtered(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")
    profile = ModelProfile(
        name="ollama/llama3.2",
        provider="ollama",
        complexity_range=(TaskComplexity.SIMPLE, TaskComplexity.VERY_COMPLEX),
        cost_per_1k_tokens=0.0,
        strengths=[],
        capabilities=["text"],
        context_window=128000,
    )
    agent = _agent(model_router=ModelRouter(models=[profile]))
    assert list(agent.available_models) == ["ollama/llama3.2"]


def test_the_fallback_is_a_model_that_is_offered(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "a-fake")
    agent = _agent()
    assert _providers(agent) == {"anthropic"}
    assert agent.fallback_model in agent.available_models
    monkeypatch.setenv("OPENAI_MODEL_NAME", "my-model")
    assert _agent().fallback_model == "my-model"


@pytest.mark.parametrize("auth, primary, providers", [
    ("codex", "gpt-6-luna", {"openai"}),
    ("codex", None, {"openai"}),
    ("claude-code", None, {"anthropic"}),
])
def test_a_subscription_keeps_its_provider(monkeypatch, auth, primary, providers):
    monkeypatch.setattr("praisonaiagents.auth.resolve_subscription_credentials", lambda *a, **k: None)
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.setenv(key, "fake")
    agent = _agent(auth=auth, **({"primary_model": primary} if primary else {}))
    assert _providers(agent) == providers
    assert agent.fallback_model in agent.available_models


def test_a_subscription_of_a_vendor_that_is_not_listed(monkeypatch):
    monkeypatch.setattr("praisonaiagents.auth.resolve_subscription_credentials", lambda *a, **k: None)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")
    agent = _agent(auth="qwen-cli")
    assert list(agent.available_models) == ["openai/qwen3-coder-plus"]
    assert agent.fallback_model == "openai/qwen3-coder-plus"
