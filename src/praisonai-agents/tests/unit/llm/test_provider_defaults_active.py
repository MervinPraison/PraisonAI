"""Regression tests ensuring OpenAI/Anthropic/Gemini defaults are active models."""

import inspect

from praisonaiagents.agent.agent import Agent
from praisonaiagents.llm import DEFAULT_MODEL as LAZY_DEFAULT_MODEL
from praisonaiagents.llm.model_providers import (
    DEFAULT_AUXILIARY_MODEL,
    DEFAULT_MODEL,
)
from praisonaiagents.llm.model_router import ModelRouter
from praisonaiagents.llm.openai_client import OpenAIClient
from praisonaiagents.llm.unified_adapters import OpenAIAdapter, create_llm_dispatcher


def test_agent_provider_and_auth_defaults_use_active_anthropic_gemini_models():
    provider_defaults = dict(Agent._PROVIDER_DEFAULT_MODELS)
    assert DEFAULT_MODEL == "gpt-6-luna"
    assert LAZY_DEFAULT_MODEL == DEFAULT_MODEL
    assert DEFAULT_AUXILIARY_MODEL == DEFAULT_MODEL
    assert provider_defaults["OPENAI_API_KEY"] == "gpt-6-luna"
    assert provider_defaults["ANTHROPIC_API_KEY"] == "anthropic/claude-sonnet-5-5"
    assert provider_defaults["GEMINI_API_KEY"] == "gemini/gemini-3.8-flash"
    assert provider_defaults["GOOGLE_API_KEY"] == "google/gemini-3.8-flash"
    assert Agent._AUTH_DEFAULT_MODELS["claude-code"] == "anthropic/claude-sonnet-5-5"


def test_openai_client_and_unified_adapters_use_centralized_default_model():
    for method_name in (
        "create_completion",
        "acreate_completion",
        "chat_completion_with_tools",
        "achat_completion_with_tools",
        "chat_completion_with_tools_stream",
        "parse_structured_output",
        "aparse_structured_output",
    ):
        sig = inspect.signature(getattr(OpenAIClient, method_name))
        assert sig.parameters["model"].default == DEFAULT_MODEL

    assert inspect.signature(OpenAIAdapter.__init__).parameters["model"].default == DEFAULT_MODEL
    assert inspect.signature(create_llm_dispatcher).parameters["model"].default == DEFAULT_MODEL


def test_model_router_defaults_replace_retired_anthropic_gemini_models():
    names = {m.name for m in ModelRouter.DEFAULT_MODELS}
    retired = {
        "gemini/gemini-1.5-flash",
        "gemini/gemini-1.5-pro",
        "claude-3-haiku-20240307",
        "claude-3-5-sonnet-20241022",
        "claude-3-opus-20240229",
    }
    assert names.isdisjoint(retired)
    assert {
        "gemini/gemini-3.5-flash-lite",
        "gemini/gemini-3.8-flash",
        "claude-haiku-4-5-20251001",
        "claude-sonnet-5-5",
        "claude-opus-5-5",
    }.issubset(names)


def test_memory_calculate_quality_metrics_openai_fallback_normalizes_gpt6_luna(monkeypatch):
    import json
    import types

    from praisonaiagents.llm import openai_client
    from praisonaiagents.memory.memory import Memory

    captured = {}

    class _FakeCompletions:
        def create(self, **kwargs):
            captured.update(kwargs)
            payload = json.dumps(
                {"completeness": 0.9, "relevance": 0.85, "clarity": 0.95, "accuracy": 0.8}
            )
            msg = types.SimpleNamespace(content=payload)
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])

    client = OpenAIClient(api_key="sk-test", base_url="http://127.0.0.1:1234/v1")
    client._sync_client = types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=_FakeCompletions())
    )
    monkeypatch.setattr(openai_client, "get_openai_client", lambda **kw: client)
    monkeypatch.delenv("OPENAI_MODEL_NAME", raising=False)

    mem = Memory.__new__(Memory)
    mem.cfg = {}
    metrics = mem.calculate_quality_metrics("actual", "expected")

    assert metrics == {"completeness": 0.9, "relevance": 0.85, "clarity": 0.95, "accuracy": 0.8}
    assert captured["model"] == "gpt-6-luna"
    assert captured["temperature"] == 0.3
    assert captured["reasoning_effort"] == "none"


def test_memory_calculate_quality_metrics_litellm_normalizes_gpt6_luna(monkeypatch):
    import importlib.util
    import json
    import sys
    import types

    from praisonaiagents.memory.memory import Memory

    captured = {}

    def _fake_completion(**kwargs):
        captured.update(kwargs)
        payload = json.dumps(
            {"completeness": 1.0, "relevance": 0.9, "clarity": 0.95, "accuracy": 0.9}
        )
        msg = types.SimpleNamespace(content=payload)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])

    real_find_spec = importlib.util.find_spec

    def _fake_find_spec(name, *args, **kwargs):
        if name == "litellm":
            return object()
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", _fake_find_spec)
    monkeypatch.setitem(sys.modules, "litellm", types.SimpleNamespace(completion=_fake_completion))
    monkeypatch.delenv("OPENAI_MODEL_NAME", raising=False)

    mem = Memory.__new__(Memory)
    mem.cfg = {}
    metrics = mem.calculate_quality_metrics("actual", "expected", llm="openai/gpt-6-luna")

    assert metrics == {"completeness": 1.0, "relevance": 0.9, "clarity": 0.95, "accuracy": 0.9}
    assert captured["model"] == "openai/gpt-6-luna"
    assert captured["temperature"] == 0.3
    assert captured["reasoning_effort"] == "none"
    assert captured["allowed_openai_params"] == ["reasoning_effort"]


def test_secondary_component_defaults_use_gpt6_luna(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENAI_MODEL_NAME", raising=False)
    monkeypatch.delenv("FAST_CONTEXT_MODEL", raising=False)

    from praisonaiagents.agent.code_agent import CodeAgent
    from praisonaiagents.agent.prompt_expander_agent import PromptExpanderAgent
    from praisonaiagents.agent.query_rewriter_agent import QueryRewriterAgent
    from praisonaiagents.agent.router_agent import RouterAgent
    from praisonaiagents.agents.agents import AgentTeam
    from praisonaiagents.agents.autoagents import AutoAgents
    from praisonaiagents.approval.backends import AgentApproval
    from praisonaiagents.context.adapters import ContextCompactionPolicyAdapter
    from praisonaiagents.context.budgeter import ContextBudgeter
    from praisonaiagents.context.fast.fast_context import FastContext
    from praisonaiagents.context.fast.fast_context_agent import FastContextAgent
    from praisonaiagents.context.manager import ContextManager, create_context_manager
    from praisonaiagents.context.optimizer import LLMSummarizeOptimizer
    from praisonaiagents.context.protocols import ContextCompactionPolicyProtocol
    from praisonaiagents.eval.accuracy import AccuracyEvaluator
    from praisonaiagents.eval.criteria import CriteriaEvaluator
    from praisonaiagents.eval.grader import BaseLLMGrader
    from praisonaiagents.eval.judge import Judge, JudgeConfig
    from praisonaiagents.eval.loop import EvaluationLoop, EvaluationLoopConfig
    from praisonaiagents.eval.media import MediaEvaluator
    from praisonaiagents.eval.prompt_optimizer import PromptOptimizer
    from praisonaiagents.goal.config import GoalConfig
    from praisonaiagents.goal.judge import _default_judge_model
    from praisonaiagents.lite import create_openai_llm_fn
    from praisonaiagents.planning.planner import PlanningAgent
    from praisonaiagents.workflows.yaml_parser import YAMLWorkflowParser

    assert PlanningAgent().llm_model == DEFAULT_MODEL
    assert ModelRouter().default_model == DEFAULT_MODEL
    assert CodeAgent().llm == DEFAULT_MODEL
    assert QueryRewriterAgent().model == DEFAULT_MODEL
    assert PromptExpanderAgent().model == DEFAULT_MODEL
    assert RouterAgent(instructions="route", models=[DEFAULT_MODEL]).fallback_model == DEFAULT_MODEL
    assert AgentTeam(agents=[Agent(instructions="x")]).manager_llm == DEFAULT_MODEL
    monkeypatch.setattr(AutoAgents, "_generate_config", lambda self: {})
    monkeypatch.setattr(
        AutoAgents,
        "_create_agents_and_tasks",
        lambda self, cfg: ([Agent(instructions="x")], None),
    )
    assert AutoAgents(instructions="test").llm == DEFAULT_MODEL
    assert AgentApproval()._llm == DEFAULT_MODEL
    assert BaseLLMGrader().model == DEFAULT_MODEL
    assert JudgeConfig().model == DEFAULT_MODEL
    assert Judge().model == DEFAULT_MODEL
    assert CriteriaEvaluator(criteria="ok", func=lambda x: x).model == DEFAULT_MODEL
    assert AccuracyEvaluator(func=lambda x: x, expected_output="ok").model == DEFAULT_MODEL
    assert MediaEvaluator().model == DEFAULT_MODEL
    assert EvaluationLoopConfig().model == DEFAULT_MODEL
    assert inspect.signature(EvaluationLoop.__init__).parameters["model"].default == DEFAULT_MODEL
    assert inspect.signature(PromptOptimizer.__init__).parameters["model"].default == DEFAULT_MODEL
    assert GoalConfig().model == DEFAULT_MODEL
    assert _default_judge_model() == DEFAULT_MODEL
    assert inspect.signature(create_openai_llm_fn).parameters["model"].default == DEFAULT_MODEL
    assert FastContext(workspace_path=str(tmp_path)).model == DEFAULT_MODEL
    assert FastContextAgent(workspace_path=str(tmp_path)).model == DEFAULT_MODEL
    assert ContextManager().model == DEFAULT_MODEL
    assert inspect.signature(create_context_manager).parameters["model"].default == DEFAULT_MODEL
    assert ContextBudgeter().model == DEFAULT_MODEL
    assert LLMSummarizeOptimizer().model == DEFAULT_MODEL
    assert inspect.signature(ContextCompactionPolicyAdapter.compute_context_budget).parameters["model"].default == DEFAULT_MODEL
    assert inspect.signature(ContextCompactionPolicyProtocol.compute_context_budget).parameters["model"].default == DEFAULT_MODEL

    parsed = YAMLWorkflowParser()._convert_roles_to_agents({"r": {"role": "R", "llm": {}}})
    assert parsed["r"]["llm"] == DEFAULT_MODEL


def test_eval_and_goal_litellm_calls_normalize_gpt6_luna(monkeypatch):
    import sys
    import types

    from praisonaiagents.eval.accuracy import AccuracyEvaluator
    from praisonaiagents.eval.criteria import CriteriaEvaluator
    from praisonaiagents.eval.grader import BaseLLMGrader
    from praisonaiagents.eval.judge import Judge
    from praisonaiagents.eval.media import MediaEvaluator
    from praisonaiagents.goal.judge import judge_goal
    from praisonaiagents.goal.models import GoalState

    monkeypatch.delenv("OPENAI_MODEL_NAME", raising=False)
    calls = []

    def _fake_completion(**kwargs):
        calls.append(kwargs)
        content = '{"verdict": "done", "reason": "ok"}' if kwargs.get("max_completion_tokens") == 300 else "SCORE: 9\nREASONING: good"
        msg = types.SimpleNamespace(content=content)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])

    monkeypatch.setitem(sys.modules, "litellm", types.SimpleNamespace(completion=_fake_completion))

    BaseLLMGrader(model="openai/gpt-6-luna").grade("in", "out", "exp")
    Judge(model="openai/gpt-6-luna").run(output="out", expected="exp")
    CriteriaEvaluator(criteria="good", func=lambda x: "out", model="openai/gpt-6-luna")._judge_output("out")
    AccuracyEvaluator(func=lambda x: "out", expected_output="out", model="openai/gpt-6-luna")._judge_output("out")
    MediaEvaluator(criteria="good", model="openai/gpt-6-luna")._evaluate_text("hello")
    MediaEvaluator(criteria="good", model="openai/gpt-6-luna")._evaluate_image("https://example.com/img.png")
    judge_goal(GoalState(goal="finish"), "done")

    assert len(calls) == 7
    for idx, kwargs in enumerate(calls):
        expected_model = "gpt-6-luna" if idx == 6 else "openai/gpt-6-luna"
        assert kwargs["model"] == expected_model
        assert "max_tokens" not in kwargs
        assert "max_completion_tokens" in kwargs
        if idx != 5:  # _evaluate_image does not pass temperature
            assert kwargs["reasoning_effort"] == "none"
            assert "reasoning_effort" in kwargs["allowed_openai_params"]


def test_context_optimizer_and_lite_normalize_gpt6_luna(monkeypatch):
    import sys
    import types

    from praisonaiagents.context.optimizer import LLMSummarizeOptimizer
    from praisonaiagents.lite import create_openai_llm_fn

    captured_opt = {}

    class _FakeCompletions:
        def __init__(self, sink):
            self._sink = sink

        def create(self, **kwargs):
            self._sink.update(kwargs)
            msg = types.SimpleNamespace(content="summary")
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])

    fake_client = types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=_FakeCompletions(captured_opt))
    )
    opt = LLMSummarizeOptimizer(llm_client=fake_client)
    res = opt._llm_summarize([{"role": "user", "content": "hello"}], max_tokens=150)
    assert "summary" in res
    assert captured_opt["model"] == "gpt-6-luna"
    assert captured_opt["max_completion_tokens"] == 150
    assert "max_tokens" not in captured_opt
    assert captured_opt["temperature"] == 0.3
    assert captured_opt["reasoning_effort"] == "none"

    captured_lite = {}

    class _FakeOpenAI:
        def __init__(self, **kwargs):
            self.chat = types.SimpleNamespace(completions=_FakeCompletions(captured_lite))

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=_FakeOpenAI))
    llm_fn = create_openai_llm_fn(temperature=0.2, max_tokens=128)
    assert llm_fn([{"role": "user", "content": "hi"}]) == "summary"
    assert captured_lite["model"] == "gpt-6-luna"
    assert captured_lite["max_completion_tokens"] == 128
    assert "max_tokens" not in captured_lite
    assert captured_lite["temperature"] == 0.2
    assert captured_lite["reasoning_effort"] == "none"


def test_normalize_litellm_params_matches_chat_params_for_luna():
    from praisonaiagents.eval.grader import _normalize_litellm_params
    from praisonaiagents.llm.openai_client import _normalize_chat_params

    for raw in (
        {"model": "gpt-6-luna", "temperature": 1.0, "max_tokens": 500},
        {"model": "gpt-6-luna", "temperature": 0.1, "max_tokens": 500},
        {"model": "gpt-6-luna", "temperature": 0.2, "reasoning_effort": "medium", "max_tokens": 200},
    ):
        chat_out = _normalize_chat_params(dict(raw))
        litellm_out = _normalize_litellm_params(dict(raw))
        expected_allowed = ["reasoning_effort"] if "reasoning_effort" in chat_out else None
        assert litellm_out.get("allowed_openai_params") == expected_allowed
        assert litellm_out.get("drop_params") == (True if expected_allowed else None)
        litellm_only = ("allowed_openai_params", "drop_params")
        comparable = {k: v for k, v in litellm_out.items() if k not in litellm_only}
        assert comparable == chat_out


def test_model_router_includes_gpt6_luna_and_router_agent_initializes_fallback(monkeypatch):
    import types

    from praisonaiagents.agent.router_agent import RouterAgent

    monkeypatch.delenv("OPENAI_MODEL_NAME", raising=False)

    router = ModelRouter()
    luna_profile = router.get_model_info(DEFAULT_MODEL)
    assert luna_profile is not None
    assert luna_profile.name == "gpt-6-luna"
    assert luna_profile.cost_per_1k_tokens == 0.0003
    assert {"text", "vision", "function-calling"}.issubset(set(luna_profile.capabilities))

    # RouterAgent connects its configured fallback_model into Agent's fallback
    # chain and lazily initializes per-model backends, recovering via execute().
    agent = RouterAgent(
        instructions="route",
        models=["claude-sonnet-5-5"],
        fallback_model=DEFAULT_MODEL,
        rules=False,
        output="silent",
    )
    assert agent.fallback_model == DEFAULT_MODEL
    assert DEFAULT_MODEL in agent.fallback_models
    assert DEFAULT_MODEL in agent.model_usage_stats

    def _failing_response(**kwargs):
        raise RuntimeError("503 Service Unavailable")

    def _fallback_response(**kwargs):
        agent._record_model_llm_usage(3, 1, 0.0, model=DEFAULT_MODEL)
        return "fallback ok"

    agent._llm_instances["claude-sonnet-5-5"] = types.SimpleNamespace(
        model="claude-sonnet-5-5",
        get_response=_failing_response,
    )
    agent._llm_instances[DEFAULT_MODEL] = types.SimpleNamespace(
        model=DEFAULT_MODEL,
        get_response=_fallback_response,
    )

    result = agent.execute("hello")
    assert result == "fallback ok"
    assert agent.model_usage_stats[DEFAULT_MODEL]["calls"] == 1


def test_code_agent_normalizes_completion_kwargs_for_gpt6_luna(monkeypatch):
    import asyncio
    import sys
    import types

    from praisonaiagents.agent.code_agent import CodeAgent

    calls = []

    def _fake_completion(**kwargs):
        calls.append(kwargs)
        msg = types.SimpleNamespace(content="def f(): return 1")
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])

    async def _fake_acompletion(**kwargs):
        calls.append(kwargs)
        msg = types.SimpleNamespace(content="def af(): return 2")
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])

    monkeypatch.setitem(
        sys.modules,
        "litellm",
        types.SimpleNamespace(completion=_fake_completion, acompletion=_fake_acompletion),
    )

    agent = CodeAgent(verbose=False)
    assert agent.llm == "gpt-6-luna"

    assert agent.generate("write f", temperature=0.3, max_tokens=256) == "def f(): return 1"
    assert agent.review("x = 1", temperature=0.3, max_tokens=128) == "def f(): return 1"
    assert asyncio.run(agent.agenerate("write af", temperature=0.3, max_tokens=256)) == "def af(): return 2"

    assert len(calls) == 3
    for idx, captured in enumerate(calls):
        assert captured["model"] == "gpt-6-luna"
        assert captured["temperature"] == 0.3
        assert captured["reasoning_effort"] == "none"
        assert "reasoning_effort" in captured["allowed_openai_params"]
        assert "max_tokens" not in captured
        assert captured["max_completion_tokens"] == (128 if idx == 1 else 256)


def test_media_evaluator_evaluate_image_uses_multimodal_default_when_env_is_text_only(monkeypatch):
    import sys
    import types

    from praisonaiagents.eval.media import MediaEvaluator
    from praisonaiagents.llm import openai_client

    litellm_calls = []
    openai_calls = []

    def _fake_completion(**kwargs):
        litellm_calls.append(kwargs)
        msg = types.SimpleNamespace(content="SCORE: 9\nREASONING: crisp image")
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])

    class _FakeCompletions:
        def create(self, **kwargs):
            openai_calls.append(kwargs)
            msg = types.SimpleNamespace(content="SCORE: 9\nREASONING: crisp image")
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])

    client = OpenAIClient(api_key="sk-test", base_url="http://127.0.0.1:1234/v1")
    client._sync_client = types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=_FakeCompletions())
    )
    monkeypatch.setenv("OPENAI_MODEL_NAME", "llama3.2")
    monkeypatch.setattr(openai_client, "get_openai_client", lambda **kw: client)
    monkeypatch.setitem(sys.modules, "litellm", types.SimpleNamespace(completion=_fake_completion))

    evaluator = MediaEvaluator(criteria="clear image")
    assert evaluator.model == "llama3.2"
    res = evaluator._evaluate_image("https://example.com/img.png")
    assert res.passed is True
    assert openai_calls[0]["model"] == DEFAULT_MODEL
    assert openai_calls[0]["max_completion_tokens"] == 200
    assert "max_tokens" not in openai_calls[0]

    # Explicit multimodal model argument is still honored via LiteLLM
    explicit = MediaEvaluator(model="gemini/gemini-3.8-flash", criteria="clear image")
    explicit._evaluate_image("https://example.com/img.png")
    assert litellm_calls[0]["model"] == "gemini/gemini-3.8-flash"


