"""A recipe or template written as an ``agents.yaml`` for ``praisonai run``."""

import pytest
import yaml
from praisonaiagents import Agent

from praisonai import recipe
from praisonai.templates.loader import _as_agents_and_tasks

NESTED = """
metadata: {name: demo, version: "1.0.0"}
framework: praisonai
topic: Birds
%s:
  writer:
    role: Writer about {topic}
    goal: Write
    backstory: Old writer
    tasks:
      line:
        description: "One line about {topic} as {\\"a\\": 1}"
        expected_output: a line
  editor:
    instructions: Shorten the line
    tasks:
      cut: {description: Shorten it, expected_output: a word}
"""


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "demo"
    path.mkdir()
    return path


@pytest.fixture
def chats(monkeypatch):
    seen = []

    def chat(self, prompt, *args, **kwargs):
        seen.append((self, str(prompt)))
        return "done"

    monkeypatch.setattr(Agent, "chat", chat)
    return seen


@pytest.mark.parametrize("key", ["agents", "roles"])
@pytest.mark.parametrize("given, topic", [("Fish", "Fish"), (None, "Birds")])
def test_a_recipe_runs_its_own_agents(folder, chats, key, given, topic):
    (folder / "agents.yaml").write_text(NESTED % key)

    result = recipe.run(str(folder), input=given)

    assert result.ok, result.error
    assert [agent.name for agent, _ in chats] == ["writer", "editor"]
    assert chats[0][0].role == f"Writer about {topic}"
    assert chats[1][0].backstory == "Shorten the line"
    assert f'One line about {topic} as {{"a": 1}}' in chats[0][1]


def test_templates_run_runs_its_own_agents(folder, chats, capsys):
    from praisonai.cli.features.templates import TemplatesHandler

    (folder / "agents.yaml").write_text(NESTED % "agents")

    assert TemplatesHandler().cmd_run([str(folder)]) == 0, capsys.readouterr()
    assert [agent.name for agent, _ in chats] == ["writer", "editor"]


@pytest.mark.parametrize("given, said", [("Fish", "Fish"), (None, "Tell a joke")])
def test_an_agent_without_tasks_gets_the_input_or_its_instructions(
    folder, chats, given, said
):
    (folder / "agents.yaml").write_text(
        'metadata: {name: demo, version: "1.0.0"}\n'
        "agents:\n  - {name: joker, instructions: Tell a joke}\n"
    )

    assert recipe.run(str(folder), input=given).ok
    [(agent, prompt)] = chats
    assert agent.name == "joker" and said in prompt


def test_a_tool_listed_on_a_task_is_warned_about(caplog):
    _as_agents_and_tasks(
        yaml.safe_load("agents: {a: {tasks: {t: {description: d, tools: [x]}}}}"), {}
    )

    assert "lists tools" in caplog.text


@pytest.mark.parametrize("config", [
    {"agents": {"a": {"role": "A"}}, "steps": [{"agent": "a"}]},
    {"agents": [{"name": "a"}], "tasks": [{"agent": "a"}]},
    {"name": "Solo", "role": "Poet"},
    {},
])
def test_other_shapes_are_left_alone(config):
    assert _as_agents_and_tasks(config, {"input": "x"}) is config
