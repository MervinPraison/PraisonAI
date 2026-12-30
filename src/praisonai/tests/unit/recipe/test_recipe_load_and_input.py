"""A new recipe can be loaded, and its input reaches the model.

``recipe init`` writes ``.env.example``. The file check refused that name, and
the reason was dropped, so every such recipe was "not found". The value of
``--input`` was replaced by an empty text before the first step ran.
"""

import logging

import pytest

from praisonai import recipe
from praisonai.cli.features.recipe import RecipeHandler


@pytest.fixture
def demo(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-dummy")
    monkeypatch.setenv("PRAISONAI_RECIPE_HISTORY", "false")
    assert RecipeHandler().handle(["init", "demo"]) == 0
    return tmp_path / "demo"


@pytest.fixture
def prompts(monkeypatch):
    """The prompts that would go to the model."""
    from praisonaiagents import Agent

    prompts = []

    def chat(self, prompt, *args, **kwargs):
        prompts.append(str(prompt))
        return "done"

    monkeypatch.setattr(Agent, "chat", chat)
    return prompts


@pytest.mark.parametrize("name", ["demo", "./demo"])
def test_a_new_recipe_is_valid(demo, name):
    result = recipe.validate(name)
    assert result.valid, result.errors


def test_other_file_types_stay_blocked_and_the_reason_is_shown(demo, caplog):
    (demo / "picture.png").write_text("x")
    with caplog.at_level(logging.WARNING):
        assert not recipe.validate("./demo").valid
    assert "Blocked file type: picture.png" in caplog.text


def test_no_warning_for_a_name_that_does_not_exist(demo, caplog):
    with caplog.at_level(logging.WARNING, logger="praisonai.recipe.core"):
        assert not recipe.validate("no-such-recipe").valid
    assert not caplog.records


@pytest.mark.parametrize("value", ["blue whale", {"input": "blue whale"}])
def test_the_input_reaches_the_model(demo, prompts, value):
    result = recipe.run("./demo", input=value)
    assert result.ok, result.error
    assert "Process the input: blue whale" in prompts[0]


def test_the_input_reaches_the_model_when_streaming(demo, prompts):
    events = [event.event_type for event in recipe.run_stream("./demo", input="blue whale")]
    assert events[-1] == "completed"
    assert "Process the input: blue whale" in prompts[0]


def test_the_topic_of_the_file_is_used_without_an_input(demo, prompts):
    text = (demo / "agents.yaml").read_text()
    (demo / "agents.yaml").write_text(text.replace('topic: ""', "topic: red fox"))
    assert recipe.run("./demo").ok
    assert "Process the input: red fox" in prompts[0]
