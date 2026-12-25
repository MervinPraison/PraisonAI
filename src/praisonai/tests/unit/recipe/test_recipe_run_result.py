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


TASKS = """
metadata: {name: demo, version: "1.0.0"}
agents:
  - {name: a, role: A, goal: G}
  - {name: b, role: B, goal: G}
tasks:
  - {name: first, agent: a, description: break, expected_output: x}
  - {name: second, agent: b, description: go on, expected_output: x}
"""

SINGLE = """
metadata: {name: demo, version: "1.0.0"}
name: Solo
role: Poet
"""


@pytest.fixture
def broken_model(monkeypatch):
    """Every turn whose prompt says ``break`` fails like a model call does."""
    def chat(self, prompt, *args, **kwargs):
        if "break" in str(prompt):
            return None
        return "done"

    monkeypatch.setattr(Agent, "chat", chat)


@pytest.mark.parametrize("text", [STEPS, TASKS, SINGLE], ids=["steps", "tasks", "single"])
def test_a_failed_run_is_not_a_success(make_recipe, broken_model, text):
    result = recipe.run(make_recipe(text), input="break")

    assert result.status == "failed"
    assert result.to_exit_code() != 0
    assert "Recipe execution failed" in result.error


def test_a_failed_run_keeps_its_output(make_recipe, broken_model):
    result = recipe.run(make_recipe(TASKS))

    assert result.output["task_status"][0] == "failed"


def test_a_failed_stream_ends_with_an_error(make_recipe, broken_model):
    events = list(recipe.run_stream(make_recipe(TASKS)))

    assert events[-1].event_type == "error"


@pytest.mark.parametrize("prompt, code", [("break", 1), ("go on", 0)])
def test_templates_run_reports_a_failed_task(make_recipe, broken_model, capsys, prompt, code):
    from praisonai.cli.features.templates import TemplatesHandler

    folder = make_recipe(TASKS.replace("description: break", f"description: {prompt}"))
    with open(f"{folder}/TEMPLATE.yaml", "w") as f:
        f.write('name: demo\nversion: "1.0.0"\nworkflow: agents.yaml\n')

    assert TemplatesHandler().cmd_run([folder]) == code
    assert ("completed successfully" in capsys.readouterr().out) == (code == 0)
