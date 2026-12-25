"""What a recipe run sends to its agents, and what it reports afterwards."""

import pytest
from praisonaiagents import Agent

from praisonai import recipe

STEPS = """
metadata: {name: demo, version: "1.0.0"}
framework: praisonai
agents:
  assistant: {role: AI Assistant, goal: Help, backstory: Helpful}
steps:
  - agent: assistant
    action: "Process the input: {{input}}"
"""


@pytest.fixture
def make_recipe(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.chdir(tmp_path)

    def make(text):
        folder = tmp_path / "demo"
        folder.mkdir()
        (folder / "agents.yaml").write_text(text)
        return str(folder)

    return make


@pytest.fixture
def chats(monkeypatch):
    """Record ``(agent, prompt)`` of every turn and answer ``done``."""
    seen = []

    def chat(self, prompt, *args, **kwargs):
        seen.append((self, str(prompt)))
        return "done"

    monkeypatch.setattr(Agent, "chat", chat)
    return seen


@pytest.mark.parametrize("given", ["FISH", {"input": "FISH"}])
def test_the_input_reaches_a_steps_recipe(make_recipe, chats, given):
    result = recipe.run(make_recipe(STEPS), input=given)

    assert result.ok, result.error
    assert chats[0][1] == "Process the input: FISH"


def test_an_input_named_in_the_recipe_is_the_default(make_recipe, chats):
    recipe.run(make_recipe(STEPS + "variables: {input: BIRD}\n"))

    assert chats[0][1] == "Process the input: BIRD"
