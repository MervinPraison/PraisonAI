"""RecipeOptimizer text generation goes through the core LLM client, not raw litellm."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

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
def core_llm():
    instance = MagicMock()
    with patch("praisonaiagents.llm.LLM", return_value=instance) as cls:
        yield cls, instance


@pytest.fixture
def optimizer():
    from praisonai.cli.features.recipe_optimizer import RecipeOptimizer

    opt = RecipeOptimizer(model="test-model")
    # Raw litellm must not be used for generation any more.
    opt._get_litellm = MagicMock(side_effect=AssertionError("raw litellm used"))
    return opt


def test_propose_improvements_uses_core_llm(optimizer, recipe_dir, core_llm):
    cls, instance = core_llm
    instance.response.return_value = "Tighten the writer goal."
    report = SimpleNamespace(agent_scores=[], recommendations=[], overall_score=5.0)

    result = optimizer.propose_improvements(report, recipe_dir)

    assert result == ["Tighten the writer goal."]
    cls.assert_called_once_with(model="test-model", max_tokens=2500)
    _, kwargs = instance.response.call_args
    assert kwargs == {"temperature": 0.2, "stream": False, "verbose": False}


def test_apply_improvements_uses_core_llm(optimizer, recipe_dir, core_llm):
    cls, instance = core_llm
    instance.response.return_value = AGENTS_YAML.replace("Write a poem", "Write a haiku")

    assert optimizer.apply_improvements(recipe_dir, ["Use a haiku"]) is True

    cls.assert_called_once_with(model="test-model", max_tokens=4000)
    _, kwargs = instance.response.call_args
    assert kwargs == {"temperature": 0.1, "stream": False, "verbose": False}
    assert "Write a haiku" in (recipe_dir / "agents.yaml").read_text()
    assert (recipe_dir / "agents.yaml.bak").read_text() == AGENTS_YAML


def test_propose_improvements_falls_back_when_core_llm_fails(optimizer, recipe_dir, core_llm):
    _, instance = core_llm
    instance.response.side_effect = RuntimeError("provider down")
    report = SimpleNamespace(agent_scores=[], recommendations=["Be concise"], overall_score=5.0)

    assert optimizer.propose_improvements(report, recipe_dir) == ["Be concise"]
