"""``guardrails:`` and ``guardrail:`` in a team YAML file reach the agent or the task."""

import pytest

from praisonai.agents_generator import AgentsGenerator

TEXT = "must mention Paris"
YAML = """
framework: praisonai
topic: x
roles:
  writer:
    role: Writer
    goal: Write
    backstory: You write.
{agent}
    tasks:
      line:
        description: Write a line
        expected_output: A line
{task}
"""


def build(agent="", task="", cli_config=None):
    generator = AgentsGenerator(
        "", "praisonai", [{"model": "gpt-4o-mini"}],
        agent_yaml=YAML.format(agent=agent and f"    {agent}", task=task and f"        {task}"),
        cli_config=cli_config or {},
    )
    config = generator._load_config()
    generator._merge_cli_config(config, generator.cli_config or {})
    prep = generator._prepare_for_run(config)
    agents, tasks = prep["adapter"]._build_agents_and_tasks(
        prep["config"], prep["topic"], prep["tools_dict"], None, None, "gpt-4o-mini")
    return agents["writer"], tasks[0]


@pytest.mark.parametrize("key", ["guardrail", "guardrails"])
def test_text_guardrail_of_an_agent(key, caplog):
    agent, task = build(agent=f"{key}: {TEXT}")
    assert (agent.guardrail, task.guardrail) == (TEXT, None)
    assert agent._guardrail_fn is not None
    assert "Unknown field" not in caplog.text


@pytest.mark.parametrize("key", ["guardrail", "guardrails"])
def test_text_guardrail_of_a_task(key):
    agent, task = build(task=f"{key}: {TEXT}")
    assert (agent.guardrail, task.guardrail) == (None, TEXT)


def test_guardrails_wins_over_guardrail_and_says_so(caplog):
    agent, _ = build(agent=f"guardrail: other\n    guardrails: {TEXT}")
    assert agent.guardrail == TEXT
    assert "'guardrail' is ignored" in caplog.text


def test_cli_guardrail():
    agent, _ = build(cli_config={"guardrail": TEXT})
    assert agent.guardrail == TEXT


@pytest.mark.parametrize("where", ["agent", "task"])
def test_false_means_no_guardrail(where):
    agent, task = build(**{where: "guardrails: false"})
    assert (agent.guardrail, task.guardrail) == (None, None)


@pytest.mark.parametrize("where", ["agent", "task"])
def test_true_is_refused(where):
    with pytest.raises(ValueError, match="guardrails"):
        build(**{where: "guardrails: true"})


def test_false_wins_over_the_older_key_for_every_framework():
    from praisonai.framework_adapters.base import dropped_safety_fields

    assert dropped_safety_fields({"guardrail": TEXT, "guardrails": False}, frozenset({"role"})) == []


def test_an_adapter_that_declares_nothing_cannot_drop_a_task_guardrail(monkeypatch):
    class Undeclared:
        name = "langgraph"
        SUPPORTED_YAML_FIELDS = frozenset()

    from praisonai.framework_adapters import validators

    monkeypatch.setattr(validators, "assert_framework_available", lambda *a, **k: None)
    generator = AgentsGenerator(
        "", "langgraph", [{"model": "gpt-4o-mini"}],
        agent_yaml=YAML.format(agent="", task=f"        guardrails: {TEXT}"), cli_config={},
    )
    monkeypatch.setattr(generator, "_select_framework", lambda name, config: Undeclared())
    monkeypatch.setattr(generator._adapter_registry, "resolve_or_default", lambda name: "langgraph")
    with pytest.raises(ValueError, match="guardrails"):
        generator._prepare_for_run(generator._load_config())
