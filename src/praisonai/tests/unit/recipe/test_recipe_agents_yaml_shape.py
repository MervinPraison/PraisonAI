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


def test_templates_run_fills_its_arguments_into_the_file(folder, chats, capsys):
    from praisonai.cli.features.templates import TemplatesHandler

    (folder / "agents.yaml").write_text(
        "metadata: {name: demo, defaults: {topic: Birds}}\n"
        "agents: {a: {role: '{topic} expert', tasks: {t: {description: 'On {topic}, {{topic}}'}}}}\n"
    )

    assert TemplatesHandler().cmd_run([str(folder), "--topic", "Fish"]) == 0, capsys.readouterr()
    [(agent, prompt)] = chats
    assert agent.role == "Fish expert" and "On Fish, Fish" in prompt


def test_templates_run_reports_a_missing_workflow_file(folder, chats, capsys):
    from praisonai.cli.features.templates import TemplatesHandler

    (folder / "agents.yaml").write_text(NESTED % "agents")
    (folder / "TEMPLATE.yaml").write_text("name: demo\n")
    assert TemplatesHandler().cmd_run([str(folder)]) == 0, capsys.readouterr()

    chats.clear()
    (folder / "TEMPLATE.yaml").write_text("name: demo\nworkflow: review.yaml\n")
    assert TemplatesHandler().cmd_run([str(folder)]) == 1
    assert "review.yaml" in capsys.readouterr().out and not chats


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


def test_instructions_next_to_a_backstory_are_kept(folder, chats):
    (folder / "agents.yaml").write_text(
        'metadata: {name: demo, version: "1.0.0"}\n'
        "agents:\n"
        "  cutter: {name: Cutter, backstory: Old hand, instructions: 'Cut {topic}'}\n"
    )

    assert recipe.run(str(folder), input="Fish").ok
    [(agent, prompt)] = chats
    assert agent.backstory == "Old hand\n\nCut Fish" and "Fish" in prompt

    chats.clear()
    assert recipe.run(str(folder)).ok
    assert "Cut" in chats[0][1]


def test_a_task_stays_with_an_agent_whose_name_has_a_placeholder():
    config = _as_agents_and_tasks(yaml.safe_load(
        "agents: [{name: a, tasks: {t: {description: d}}},"
        " {name: '{topic} expert', tasks: {u: {description: e}}}]"
    ), {"topic": "Fish"})

    assert [t["agent"] for t in config["tasks"]] == [a["name"] for a in config["agents"]]


@pytest.mark.parametrize("own, ran", [
    ("[]", ["inside Fish"]),
    ("[{name: u, agent: b, description: 'own {topic}'}]", ["inside Fish", "own Fish"]),
])
def test_tasks_inside_a_list_of_agents_run_with_the_tasks_of_the_file(own, ran):
    config = _as_agents_and_tasks(yaml.safe_load(
        "agents: [{name: a, tasks: {t: {description: 'inside {topic}'}}}, {name: b, role: B}]\n"
        f"tasks: {own}"
    ), {"topic": "Fish"})

    tasks = [t for t in config["tasks"] if t["name"] != "b_task"]
    assert [t["description"] for t in tasks] == ran
    assert [t["agent"] for t in tasks] == ["a", "b"][:len(ran)]


def test_an_inline_workflow_keeps_the_tool_policy(folder, chats):
    (folder / "TEMPLATE.yaml").write_text(
        'name: demo\nversion: "1.0.0"\n'
        "workflow: {agents: {a: {role: A, tools: [execute_command], tasks: {t: {description: d}}}}}\n"
    )

    result = recipe.run(str(folder))

    assert result.status == "policy_denied" and not chats


@pytest.mark.parametrize("agents", [
    "agents: {a: {role: A, tools: ['{{t}}'], tasks: {x: {description: d}}}}",
    "agents: [{name: a, role: A, tools: ['{{t}}']}]\ntasks: [{name: x, agent: a, description: d}]",
], ids=["nested", "lists"])
@pytest.mark.parametrize("allow", [False, True])
def test_the_tool_policy_reads_names_with_their_variables(folder, chats, agents, allow):
    (folder / "agents.yaml").write_text(
        f"metadata: {{name: demo, defaults: {{t: execute_command}}}}\n{agents}\n"
    )

    result = recipe.run(str(folder), options={"allow_dangerous_tools": allow})

    assert (result.status, len(chats)) == (("success", 1) if allow else ("policy_denied", 0))

    last = list(recipe.run_stream(str(folder), options={"allow_dangerous_tools": allow}))[-1]
    assert last.event_type == "completed" if allow else last.data["code"] == "policy_denied"


@pytest.mark.parametrize("agent, setting", [
    ("{cli_backend: claude-code}", "cli_backend"),
    ("{tasks: {t: {description: d, output_file: out.md}}}", "output_file"),
])
def test_a_setting_that_is_not_used_is_warned_about(caplog, agent, setting):
    _as_agents_and_tasks(yaml.safe_load("agents: {a: %s}" % agent), {})

    assert f"sets {setting}" in caplog.text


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
