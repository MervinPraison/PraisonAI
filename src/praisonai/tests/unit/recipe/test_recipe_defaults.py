"""``defaults:`` of a recipe fill its text, and the caller's input wins."""

import pytest

from praisonai import recipe
from praisonai.recipe.bridge import execute_resolved_recipe, resolve

TASKS = ("agents: [{name: a, role: r, goal: g, backstory: b}]\n"
         "tasks: [{name: t, agent: a, description: 'About {topic}'}]\n")


@pytest.fixture
def asked(tmp_path, monkeypatch):
    from praisonaiagents import Agent

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / ".praisonai"))
    prompts = []
    monkeypatch.setattr(Agent, "chat", lambda self, prompt, *a, **k: prompts.append(str(prompt)) or "done")
    return prompts


def make(tmp_path, where, defaults="{topic: Birds}"):
    folder = tmp_path / "demo"
    folder.mkdir()
    head = f'name: demo\nversion: "1.0.0"\ndefaults: {defaults}\n' if where == "template" else ""
    if head:
        (folder / "TEMPLATE.yaml").write_text(head)
    meta = "" if head else f"metadata: {{name: demo, defaults: {defaults}}}\n"
    (folder / "agents.yaml").write_text(meta + TASKS)
    return str(folder)


@pytest.mark.parametrize("where", ["template", "metadata"])
def test_defaults_and_their_order(tmp_path, asked, where):
    path = make(tmp_path, where)
    recipe.run(path)
    assert "About Birds" in asked[-1]
    execute_resolved_recipe(resolve(path, input_data={"topic": "Fish"}))
    assert "About Fish" in asked[-1]
    execute_resolved_recipe(resolve(path, input_data={"topic": "Fish"}, config={"topic": "Cats"}))
    assert "About Cats" in asked[-1]


def test_an_empty_defaults_line_still_runs(tmp_path, asked):
    assert recipe.run(make(tmp_path, "template", defaults="")).ok
