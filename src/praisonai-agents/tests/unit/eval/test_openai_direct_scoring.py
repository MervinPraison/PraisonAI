"""Tests for scoring task and agent results directly via OpenAIClient for OpenAI models.

Plain OpenAI models (e.g. ``gpt-6-luna``, ``gpt-5-mini``, ``gpt-4o-mini``, ``o3-mini``)
must route through ``praisonaiagents.llm.openai_client.OpenAIClient`` without importing
or requiring ``litellm``. Provider-prefixed and non-OpenAI models preserve LiteLLM
routing.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from praisonaiagents.eval.accuracy import AccuracyEvaluator
from praisonaiagents.eval.criteria import CriteriaEvaluator
from praisonaiagents.eval.grader import BaseLLMGrader
from praisonaiagents.eval.judge import Judge
from praisonaiagents.eval.media import MediaEvaluator
from praisonaiagents.llm import openai_client as openai_client_mod
from praisonaiagents.llm.model_providers import is_direct_openai_model
from praisonaiagents.memory.memory import Memory
from ..llm._fake_llm_transport import ScriptedServer, completion


def _reply(content: str):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


@pytest.mark.parametrize(
    "model, expected",
    [
        ("gpt-6-luna", True),
        ("gpt-5-mini", True),
        ("gpt-4o-mini", True),
        ("gpt-4o", True),
        ("o3-mini", True),
        ("o4-mini", True),
        ("chatgpt-4o-latest", True),
        ("openai/gpt-6-luna", False),
        ("openai/gpt-4o-mini", False),
        ("anthropic/claude-sonnet-5-5", False),
        ("claude-sonnet-4-5", False),
        ("gemini-3.8-flash", False),
        ("ollama/llama3.2", False),
        ("openrouter/openai/gpt-4o", False),
        ("", False),
        (None, False),
    ],
)
def test_is_direct_openai_model(model, expected):
    assert is_direct_openai_model(model) is expected


@pytest.fixture
def block_litellm(monkeypatch):
    """Simulate an environment where litellm is not installed."""
    import importlib.util

    real_find_spec = importlib.util.find_spec

    def _no_litellm(name, *args, **kwargs):
        if name == "litellm" or name.startswith("litellm."):
            return None
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", _no_litellm)
    monkeypatch.setitem(sys.modules, "litellm", None)


@pytest.mark.parametrize("model", ["gpt-6-luna", "gpt-5-mini", "gpt-4o-mini"])
def test_eval_scorers_use_openai_client_without_litellm_sync(monkeypatch, block_litellm, model):
    """Sync eval scorers work without litellm for plain OpenAI models."""
    calls = []

    def _create_completion(**kwargs):
        calls.append(kwargs)
        return _reply("SCORE: 9\nREASONING: Accurate\nSUGGESTIONS: None")

    fake_client = SimpleNamespace(create_completion=_create_completion)
    monkeypatch.setattr(openai_client_mod, "get_openai_client", lambda **kw: fake_client)

    grade_res = BaseLLMGrader(model=model).grade("2+2", "4", "4")
    assert grade_res.score == 9.0
    assert grade_res.error is None

    judge_res = Judge(model=model).run(output="4", expected="4", input="2+2")
    assert judge_res.score == 9.0
    assert judge_res.passed is True

    acc_res = AccuracyEvaluator(
        func=lambda x: "4", input_text="2+2", expected_output="4", model=model
    ).evaluate_output("4")
    assert acc_res.evaluations[0].score == 9.0

    crit_res = CriteriaEvaluator(
        criteria="Correct answer", func=lambda x: "4", model=model
    ).evaluate_output("4")
    assert crit_res.evaluations[0].score == 9.0
    assert crit_res.evaluations[0].passed is True

    media_text = MediaEvaluator(media_type="text", criteria="Clear", model=model).evaluate("4")
    assert media_text.score == 9.0
    assert media_text.passed is True

    media_img = MediaEvaluator(media_type="image", criteria="Clear", model=model).evaluate(
        "https://example.com/a.png"
    )
    assert media_img.score == 9.0
    assert media_img.passed is True

    assert len(calls) == 6
    assert all(call["model"] == model and call["stream"] is False for call in calls)


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["gpt-6-luna", "gpt-5-mini", "gpt-4o-mini"])
async def test_eval_scorers_use_openai_client_without_litellm_async(monkeypatch, block_litellm, model):
    """Async eval scorers use OpenAIClient.acreate_completion without litellm."""
    calls = []

    async def _acreate_completion(**kwargs):
        calls.append(kwargs)
        return _reply("SCORE: 8\nREASONING: Solid\nSUGGESTIONS: None")

    fake_client = SimpleNamespace(acreate_completion=_acreate_completion)
    monkeypatch.setattr(openai_client_mod, "get_openai_client", lambda **kw: fake_client)

    grade_res = await BaseLLMGrader(model=model).grade_async("2+2", "4", "4")
    assert grade_res.score == 8.0
    assert grade_res.error is None

    judge_res = await Judge(model=model).run_async(output="4", expected="4", input="2+2")
    assert judge_res.score == 8.0
    assert judge_res.passed is True

    assert len(calls) == 2
    assert all(call["model"] == model and call["stream"] is False for call in calls)


def test_memory_quality_scoring_uses_openai_client_without_litellm(monkeypatch, block_litellm):
    """Memory.calculate_quality_metrics scores plain OpenAI models via OpenAIClient."""
    payload = {"completeness": 0.95, "relevance": 0.9, "clarity": 0.85, "accuracy": 0.9}
    captured = {}

    def _create_completion(**kwargs):
        captured.update(kwargs)
        return _reply(json.dumps(payload))

    monkeypatch.setattr(
        openai_client_mod,
        "get_openai_client",
        lambda **kw: SimpleNamespace(create_completion=_create_completion),
    )

    mem = Memory.__new__(Memory)
    mem.cfg = {}
    metrics = mem.calculate_quality_metrics("actual output", "expected output", llm="gpt-6-luna")

    assert metrics == payload
    assert captured["model"] == "gpt-6-luna"
    assert captured["response_format"] == {"type": "json_object"}
    assert captured["stream"] is False
    assert captured["temperature"] == 0.3


def test_memory_quality_scoring_honours_custom_base_url_and_api_key_on_openai_client(
    monkeypatch, block_litellm
):
    """Custom base_url and api_key in Memory.cfg reach a private OpenAIClient and close it."""
    payload = {"completeness": 1.0, "relevance": 1.0, "clarity": 1.0, "accuracy": 1.0}
    init_kwargs = {}
    closed = []

    class _FakeOpenAIClient:
        def __init__(self, **kwargs):
            init_kwargs.update(kwargs)

        def create_completion(self, **kwargs):
            return _reply(json.dumps(payload))

        def close(self):
            closed.append(True)

    monkeypatch.setattr(openai_client_mod, "OpenAIClient", _FakeOpenAIClient)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

    mem = Memory.__new__(Memory)
    mem.cfg = {"base_url": "http://127.0.0.1:1234/v1", "config": {"api_key": "custom-secret"}}
    metrics = mem.calculate_quality_metrics("actual", "expected", llm="gpt-4o-mini")

    assert metrics == payload
    assert init_kwargs == {"api_key": "custom-secret", "base_url": "http://127.0.0.1:1234/v1"}
    assert closed == [True]


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["anthropic/claude-sonnet-5-5", "openai/gpt-4o-mini", "ollama/llama3.2"])
async def test_non_openai_models_preserve_litellm_routing(monkeypatch, model):
    """Provider-prefixed and non-OpenAI models still route through LiteLLM (sync & async)."""
    sync_calls = []
    async_calls = []

    def _completion(**kwargs):
        sync_calls.append(kwargs)
        if kwargs.get("response_format") == {"type": "json_object"}:
            return _reply(
                json.dumps({"completeness": 0.8, "relevance": 0.8, "clarity": 0.8, "accuracy": 0.8})
            )
        return _reply("SCORE: 7\nREASONING: Ok\nSUGGESTIONS: None")

    async def _acompletion(**kwargs):
        async_calls.append(kwargs)
        return _reply("SCORE: 7\nREASONING: Async ok\nSUGGESTIONS: None")

    monkeypatch.setitem(
        sys.modules,
        "litellm",
        SimpleNamespace(completion=_completion, acompletion=_acompletion),
    )
    monkeypatch.setattr(
        openai_client_mod,
        "get_openai_client",
        MagicMock(side_effect=AssertionError("OpenAIClient must not be used for non-OpenAI models")),
    )

    assert Judge(model=model).run(output="a", expected="a").score == 7.0
    assert (await Judge(model=model).run_async(output="a", expected="a")).score == 7.0
    assert BaseLLMGrader(model=model).grade("q", "a", "a").score == 7.0
    assert (await BaseLLMGrader(model=model).grade_async("q", "a", "a")).score == 7.0
    assert AccuracyEvaluator(func=lambda _: "a", expected_output="a", model=model).evaluate_output("a").evaluations[0].score == 7.0
    assert CriteriaEvaluator(criteria="good", func=lambda _: "a", model=model).evaluate_output("a").evaluations[0].score == 7.0

    import importlib.util

    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a, **kw: object() if name == "litellm" else real_find_spec(name, *a, **kw),
    )
    mem = Memory.__new__(Memory)
    mem.cfg = {}
    assert mem.calculate_quality_metrics("a", "a", llm=model)["accuracy"] == 0.8

    assert len(sync_calls) == 5
    assert len(async_calls) == 2
    assert all(c["model"] == model for c in sync_calls + async_calls)


def test_non_openai_model_still_raises_import_error_when_litellm_missing(block_litellm):
    """Non-OpenAI models raise ImportError if litellm is missing."""
    with pytest.raises(ImportError, match="litellm"):
        Judge(model="anthropic/claude-sonnet-5-5").run(output="4", expected="4")
    with pytest.raises(ImportError, match="litellm"):
        BaseLLMGrader(model="anthropic/claude-sonnet-5-5").grade("2+2", "4", "4")
    with pytest.raises(ImportError, match="litellm"):
        AccuracyEvaluator(
            func=lambda _: "4", expected_output="4", model="anthropic/claude-sonnet-5-5"
        ).evaluate_output("4")
    with pytest.raises(ImportError, match="litellm"):
        CriteriaEvaluator(
            criteria="ok", func=lambda _: "4", model="anthropic/claude-sonnet-5-5"
        ).evaluate_output("4")


def test_scoring_plain_openai_model_in_fresh_process_never_imports_litellm():
    """End-to-end check: scoring with gpt-6-luna against a local endpoint never loads litellm."""
    quality_json = json.dumps(
        {"completeness": 0.9, "relevance": 0.95, "clarity": 0.9, "accuracy": 0.92}
    )
    server = ScriptedServer(
        [
            (200, {}, completion("SCORE: 9\nREASONING: Great\nSUGGESTIONS: None")),
            (200, {}, completion("SCORE: 8\nREASONING: Good")),
            (200, {}, completion(quality_json)),
        ]
    )
    script = """
import json, sys
from praisonaiagents.eval import Judge, AccuracyEvaluator
from praisonaiagents.memory.memory import Memory

j = Judge(model="gpt-6-luna").run(output="4", expected="4", input="2+2")
a = AccuracyEvaluator(func=lambda _: "4", input_text="2+2", expected_output="4", model="gpt-6-luna").evaluate_output("4")
mem = Memory.__new__(Memory)
mem.cfg = {}
m = mem.calculate_quality_metrics("4", "4", llm="gpt-6-luna")
print(json.dumps({
    "judge": j.score,
    "accuracy": a.evaluations[0].score,
    "memory_accuracy": m["accuracy"],
    "litellm_loaded": "litellm" in sys.modules,
}))
"""
    env = {
        **os.environ,
        "OPENAI_API_KEY": "sk-test",
        "OPENAI_BASE_URL": server.url,
        "NO_PROXY": "127.0.0.1",
        "PYTHONPATH": os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))),
    }
    try:
        proc = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
    finally:
        server.close()

    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout.splitlines()[-1])
    assert data == {
        "judge": 9.0,
        "accuracy": 8.0,
        "memory_accuracy": 0.92,
        "litellm_loaded": False,
    }
    assert len(server.requests) == 3
    assert all(req[2]["model"] == "gpt-6-luna" for req in server.requests)
