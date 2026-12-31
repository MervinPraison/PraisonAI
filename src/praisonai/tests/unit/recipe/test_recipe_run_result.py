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


@pytest.mark.parametrize("text", [STEPS, TASKS], ids=["steps", "tasks"])
def test_a_failed_stream_gives_its_output_and_ends_with_an_error(make_recipe, broken_model, text):
    events = list(recipe.run_stream(make_recipe(text), input="break"))

    assert [e.event_type for e in events[-2:]] == ["output", "error"]
    assert all(e.to_sse() for e in events)


def test_a_failed_run_with_a_finished_task_is_in_the_history(make_recipe, broken_model):
    from praisonai.recipe.history import get_history

    folder = make_recipe(TASKS.replace("break", "start").replace("go on", "break"))
    result = recipe.run(folder)

    assert result.output["task_results"] == {0: "done", 1: None}
    assert get_history().get(result.run_id)["status"] == "failed"


@pytest.mark.parametrize("prompt, code", [("break", 1), ("go on", 0)])
def test_templates_run_reports_a_failed_task(make_recipe, broken_model, capsys, prompt, code):
    from praisonai.cli.features.templates import TemplatesHandler

    folder = make_recipe(TASKS.replace("description: break", f"description: {prompt}"))
    with open(f"{folder}/TEMPLATE.yaml", "w") as f:
        f.write('name: demo\nversion: "1.0.0"\nworkflow: agents.yaml\n')

    assert TemplatesHandler().cmd_run([folder]) == code
    assert ("completed successfully" in capsys.readouterr().out) == (code == 0)


@pytest.mark.parametrize("given, text", [(7, "7"), (["a", "b"], "['a', 'b']"), (None, "")])
def test_an_input_that_is_not_text_reaches_a_steps_recipe_as_text(make_recipe, chats, given, text):
    result = recipe.run(make_recipe(STEPS), input={"input": given})

    assert result.ok, result.error
    assert chats[0][1].rstrip() == f"Process the input: {text}".rstrip()




@pytest.mark.parametrize("tools", ["[read_file]", "read_file"])
def test_a_single_agent_gets_its_model_tools_and_instructions(make_recipe, chats, tools):
    text = SINGLE + f"llm: gpt-4o-mini\ninstructions: Answer in rhymes\ntools: {tools}\n"

    assert recipe.run(make_recipe(text), input="hi").ok

    agent = chats[0][0]
    assert agent.llm == "gpt-4o-mini"
    assert agent.instructions == "Answer in rhymes"
    assert [tool.__name__ for tool in agent.tools] == ["read_file"]
    assert (agent.name, agent.role) == ("Solo", "Poet")


@pytest.mark.parametrize("permissions", ["", "tools: {deny: [read_file]}\n"])
def test_a_single_agent_without_them_runs_as_before(make_recipe, chats, permissions):
    assert recipe.run(make_recipe(SINGLE + permissions), input="hi").ok
    assert not chats[0][0].tools


def test_a_single_agent_may_not_use_a_denied_tool(make_recipe, chats):
    result = recipe.run(make_recipe(SINGLE + "tools: [execute_command]\n"), input="hi")

    assert result.status == "policy_denied"
    assert "execute_command" in result.error
    assert chats == []
