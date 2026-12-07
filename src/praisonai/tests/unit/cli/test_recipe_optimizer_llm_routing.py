"""RecipeOptimizer text generation goes through the core LLM client, not raw litellm."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

AGENTS_YAML = """metadata:
  name: demo
agents:
  writer:
    role: Writer
    goal: Write
    backstory: Writes
    tools: []
    llm: gpt-4o-mini
steps:
  - agent: writer
    action: Write a poem
    expected_output: A poem
"""


@pytest.fixture
def recipe_dir(tmp_path):
    (tmp_path / "agents.yaml").write_text(AGENTS_YAML)
    return tmp_path


@pytest.fixture
def complete(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    with patch("praisonaiagents.llm.LLM._completion_with_retry", autospec=True) as complete:
        yield complete


@pytest.fixture
def optimizer():
    from praisonai.cli.features.recipe_optimizer import RecipeOptimizer

    return RecipeOptimizer(model="openai/gpt-4o-mini")


def _model_answer(text):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


def test_propose_improvements_uses_core_llm(optimizer, recipe_dir, complete):
    complete.return_value = _model_answer("Tighten the writer goal.")
    report = SimpleNamespace(agent_scores=[], recommendations=[], overall_score=5.0)

    result = optimizer.propose_improvements(report, recipe_dir)

    assert result == ["Tighten the writer goal."]
    complete.assert_called_once()
    (llm,), options = complete.call_args
    assert llm.model == "openai/gpt-4o-mini"
    assert options["max_tokens"] == 2500
    assert options["temperature"] == 0.2
    assert options["stream"] is False


def test_apply_improvements_uses_core_llm(optimizer, recipe_dir, complete):
    complete.return_value = _model_answer(AGENTS_YAML.replace("Write a poem", "Write a haiku"))

    assert optimizer.apply_improvements(recipe_dir, ["Use a haiku"]) is True

    complete.assert_called_once()
    (llm,), options = complete.call_args
    assert llm.model == "openai/gpt-4o-mini"
    assert options["max_tokens"] == 4000
    assert options["temperature"] == 0.1
    assert options["stream"] is False
    assert "Write a haiku" in (recipe_dir / "agents.yaml").read_text()
    assert (recipe_dir / "agents.yaml.bak").read_text() == AGENTS_YAML


def test_propose_improvements_falls_back_when_core_llm_fails(optimizer, recipe_dir, complete):
    complete.side_effect = RuntimeError("provider down")
    report = SimpleNamespace(agent_scores=[], recommendations=["Be concise"], overall_score=5.0)

    assert optimizer.propose_improvements(report, recipe_dir) == ["Be concise"]
