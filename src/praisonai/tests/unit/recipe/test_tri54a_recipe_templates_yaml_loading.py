"""Regression tests for TRI-54a: 5 faults in recipe & template YAML loading."""

import pytest
from pydantic import BaseModel

from praisonaiagents import Agent, AgentTeam

from praisonai import recipe
from praisonai.cli.features.templates import TemplatesHandler
from praisonai.recipe import core


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("PRAISONAI_RECIPE_HISTORY", "false")
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "demo"
    path.mkdir()
    return path


@pytest.fixture
def chats(monkeypatch):
    seen = []

    def chat(self, prompt, *args, **kwargs):
        seen.append((self, str(prompt), kwargs))
        return "done"

    monkeypatch.setattr(Agent, "chat", chat)
    return seen


@pytest.fixture
def teams(monkeypatch):
    seen = []

    def start(self):
        seen.append(self)
        return "done"

    monkeypatch.setattr(AgentTeam, "start", start)
    return seen


@pytest.fixture
def shout(folder, monkeypatch):
    monkeypatch.setenv("PRAISONAI_ALLOW_TEMPLATE_TOOLS", "1")
    (folder / "tools.py").write_text(
        'def shout(text: str) -> str:\n    """Shout."""\n    return text.upper()\n'
    )


def _tool_names(tools):
    return [getattr(t, "__name__", str(t)) for t in (tools or [])]


# ---------------------------------------------------------------------------
# Fault 1: recipe/core.py ignores custom `agents:` path in recipe metadata
# ---------------------------------------------------------------------------


def test_fault1_recipe_uses_custom_agents_path(folder, chats):
    (folder / "TEMPLATE.yaml").write_text(
        'name: demo\nversion: "1.0.0"\nagents: team/custom_agents.yaml\n'
    )
    (folder / "team").mkdir()
    (folder / "team" / "custom_agents.yaml").write_text(
        "agents:\n"
        "  - {name: custom_worker, role: Worker, goal: Work}\n"
        "tasks:\n"
        "  - {name: work, agent: custom_worker, description: Do custom work}\n"
    )

    result = recipe.run(str(folder))

    assert result.ok, result.error
    assert [agent.name for agent, _, _ in chats] == ["custom_worker"]


def test_fault1_recipe_prefers_custom_agents_path_over_default_agents_yaml(folder, chats):
    (folder / "TEMPLATE.yaml").write_text(
        'name: demo\nversion: "1.0.0"\nagents: custom.yaml\n'
    )
    (folder / "agents.yaml").write_text(
        "agents: [{name: wrong_agent, role: Wrong}]\n"
        "tasks: [{name: t, agent: wrong_agent, description: wrong}]\n"
    )
    (folder / "custom.yaml").write_text(
        "agents: [{name: right_agent, role: Right}]\n"
        "tasks: [{name: t, agent: right_agent, description: right}]\n"
    )

    result = recipe.run(str(folder))

    assert result.ok, result.error
    assert [agent.name for agent, _, _ in chats] == ["right_agent"]


def test_fault1_tool_policy_reads_custom_agents_path(folder):
    (folder / "TEMPLATE.yaml").write_text(
        'name: demo\nversion: "1.0.0"\nagents: custom.yaml\n'
    )
    (folder / "custom.yaml").write_text(
        "agents: [{name: a, role: A, tools: [execute_command]}]\n"
        "tasks: [{name: t, agent: a, description: run}]\n"
    )

    cfg = recipe.describe(str(folder))
    assert cfg is not None
    assert "execute_command" in core._collect_workflow_declared_tools(cfg)


def test_fault1_custom_agents_path_cannot_escape_recipe_dir(folder, tmp_path):
    (tmp_path / "outside.yaml").write_text(
        "agents: [{name: leaked, role: Bad}]\n"
        "tasks: [{name: t, agent: leaked, description: nope}]\n"
    )
    (folder / "TEMPLATE.yaml").write_text(
        'name: demo\nversion: "1.0.0"\nagents: ../outside.yaml\n'
    )

    result = recipe.run(str(folder))
    assert not result.ok


# ---------------------------------------------------------------------------
# Fault 2: recipe/core.py & templates/loader.py drop YAML Agent & Task fields
# ---------------------------------------------------------------------------


class _ReportSchema(BaseModel):
    summary: str


@pytest.mark.parametrize("command", ["recipe", "templates"])
@pytest.mark.parametrize("layout", ["lists", "nested"])
def test_fault2_agent_and_task_yaml_fields_are_preserved(folder, teams, command, layout):
    if layout == "lists":
        yaml_text = (
            'metadata: {name: demo, version: "1.0.0"}\n'
            "agents:\n"
            "  - name: analyst\n"
            "    role: Analyst\n"
            "    goal: Analyze\n"
            "    backstory: Senior analyst\n"
            "    instructions: Be concise and precise\n"
            "    memory: true\n"
            "    guardrail: Must cite facts\n"
            "    max_iter: 7\n"
            "    cache: false\n"
            "    self_reflect: true\n"
            "    allow_delegation: true\n"
            "tasks:\n"
            "  - name: research\n"
            "    agent: analyst\n"
            "    description: Gather facts\n"
            "    expected_output: Facts\n"
            "  - name: report\n"
            "    agent: analyst\n"
            "    description: Write report\n"
            "    expected_output: Report\n"
            "    context: [research]\n"
            "    output_file: out/report.md\n"
            "    async_execution: true\n"
            "    guardrail: Must include summary\n"
        )
    else:
        yaml_text = (
            'metadata: {name: demo, version: "1.0.0"}\n'
            "agents:\n"
            "  analyst:\n"
            "    role: Analyst\n"
            "    goal: Analyze\n"
            "    backstory: Senior analyst\n"
            "    instructions: Be concise and precise\n"
            "    memory: true\n"
            "    guardrail: Must cite facts\n"
            "    max_iter: 7\n"
            "    cache: false\n"
            "    self_reflect: true\n"
            "    allow_delegation: true\n"
            "    tasks:\n"
            "      research:\n"
            "        description: Gather facts\n"
            "        expected_output: Facts\n"
            "      report:\n"
            "        description: Write report\n"
            "        expected_output: Report\n"
            "        context: [research]\n"
            "        output_file: out/report.md\n"
            "        async_execution: true\n"
            "        guardrail: Must include summary\n"
        )

    (folder / "agents.yaml").write_text(yaml_text)

    if command == "recipe":
        res = recipe.run(str(folder))
        assert res.ok, res.error
    else:
        assert TemplatesHandler().cmd_run([str(folder)]) == 0

    [team] = teams
    [agent] = team.agents
    assert agent.instructions == "Be concise and precise"
    assert agent._memory_config is not None
    assert agent.guardrail == "Must cite facts"
    assert agent.max_iter == 7
    assert agent.cache is False
    assert agent.self_reflect is True
    assert agent.allow_delegation is True

    by_name = {t.name: t for t in team.tasks.values()}
    research_task = by_name["research"]
    report_task = by_name["report"]
    assert report_task.context == [research_task]
    assert report_task.output_file == "out/report.md"
    assert report_task.create_directory is True
    assert report_task.async_execution is True
    assert report_task.guardrail == "Must include summary"


def test_fault2_output_json_output_pydantic_and_knowledge_forwarded():
    workflow_config = {
        "agents": [
            {
                "name": "a",
                "role": "A",
                "instructions": "Follow schema",
                "knowledge": False,
            }
        ],
        "tasks": [
            {
                "name": "t1",
                "agent": "a",
                "description": "Produce JSON",
                "output_json": _ReportSchema,
            },
            {
                "name": "t2",
                "agent": "a",
                "description": "Produce Pydantic",
                "output_pydantic": _ReportSchema,
            },
        ],
    }

    team, tasks = core._build_agents_team(
        workflow_config, {}, agent_output=lambda _: "silent"
    )
    assert team.agents[0].instructions == "Follow schema"
    assert tasks[0].output_json is _ReportSchema
    assert tasks[1].output_pydantic is _ReportSchema


# ---------------------------------------------------------------------------
# Fault 3: Unknown task agent raises instead of falling back to agents[0]
# ---------------------------------------------------------------------------


def test_fault3_unknown_task_agent_raises_error(folder, chats, capsys):
    (folder / "agents.yaml").write_text(
        'metadata: {name: demo, version: "1.0.0"}\n'
        "agents:\n"
        "  - {name: writer, role: Writer}\n"
        "tasks:\n"
        "  - {name: draft, agent: nonexistent_agent, description: Write}\n"
    )

    with pytest.raises(ValueError, match="nonexistent_agent"):
        core._build_agents_team(
            {
                "agents": [{"name": "writer", "role": "Writer"}],
                "tasks": [{"name": "draft", "agent": "nonexistent_agent", "description": "Write"}],
            },
            {},
            agent_output=lambda _: "silent",
        )

    res = recipe.run(str(folder))
    assert not res.ok
    assert "nonexistent_agent" in (res.error or "")
    assert chats == []

    rc = TemplatesHandler().cmd_run([str(folder)])
    assert rc == 1
    assert "nonexistent_agent" in capsys.readouterr().out
    assert chats == []


# ---------------------------------------------------------------------------
# Fault 4: templates run bypasses YAMLWorkflowParser for steps & rejects single-agent
# ---------------------------------------------------------------------------


def test_fault4_templates_run_steps_uses_yaml_workflow_parser(folder, shout, chats, capsys):
    (folder / "TEMPLATE.yaml").write_text(
        'name: demo\nversion: "1.0.0"\nworkflow: workflow.yaml\n'
    )
    (folder / "workflow.yaml").write_text(
        "name: Research Flow\n"
        "variables:\n"
        "  topic: Birds\n"
        "agents:\n"
        "  researcher:\n"
        "    name: Researcher\n"
        "    role: Research Analyst\n"
        "    tools: [shout]\n"
        "steps:\n"
        "  - agent: researcher\n"
        '    action: "Research {{topic}}"\n'
    )

    rc = TemplatesHandler().cmd_run([str(folder), "--topic", "Fish"])
    out = capsys.readouterr().out

    assert rc == 0, out
    assert len(chats) == 1
    agent, prompt, _ = chats[0]
    assert agent.name == "Researcher"
    assert _tool_names(agent.tools) == ["shout"]
    assert "Research Fish" in prompt


def test_fault4_templates_run_executes_single_agent_yaml(folder, chats, capsys):
    (folder / "agents.yaml").write_text(
        'metadata: {name: demo, version: "1.0.0"}\n'
        "name: Solo\n"
        "role: Poet\n"
        "instructions: Answer in rhymes\n"
        "tools: [read_file]\n"
    )

    rc = TemplatesHandler().cmd_run([str(folder), "--input", "hello"])
    out = capsys.readouterr().out

    assert rc == 0, out
    assert len(chats) == 1
    agent, prompt, _ = chats[0]
    assert (agent.name, agent.role) == ("Solo", "Poet")
    assert agent.instructions == "Answer in rhymes"
    assert _tool_names(agent.tools) == ["read_file"]
    assert prompt == "hello"


# ---------------------------------------------------------------------------
# Fault 5: recipe/core.py inline-steps fallback resolves tools and agents
# ---------------------------------------------------------------------------


def test_fault5_recipe_inline_steps_in_template_yaml_resolves_agents_and_tools(
    folder, shout, chats
):
    (folder / "TEMPLATE.yaml").write_text(
        'name: demo\nversion: "1.0.0"\n'
        "workflow:\n"
        "  name: Inline Steps\n"
        "  agents:\n"
        "    helper:\n"
        "      name: Helper\n"
        "      role: Helper\n"
        "      tools: [shout]\n"
        "  steps:\n"
        "    - agent: helper\n"
        '      action: "Help with {{input}}"\n'
    )

    result = recipe.run(str(folder), input="trees")

    assert result.ok, result.error
    assert len(chats) == 1
    agent, prompt, _ = chats[0]
    assert agent.name == "Helper"
    assert _tool_names(agent.tools) == ["shout"]
    assert "Help with trees" in prompt


def test_fault5_execute_steps_workflow_fallback_resolves_inline_step_agent_and_tools(
    folder, shout, chats
):
    from praisonai.templates.tool_override import create_tool_registry_with_overrides

    registry = create_tool_registry_with_overrides(
        include_defaults=True, template_dir=str(folder)
    )
    workflow_config = {
        "name": "Inline Step Agent",
        "steps": [
            {
                "name": "one",
                "agent": {
                    "name": "StepHelper",
                    "role": "Helper",
                    "tools": ["shout"],
                },
                "action": "Assist with {{input}}",
            }
        ],
    }

    core._execute_steps_workflow(workflow_config, {"input": "oceans"}, registry, {})

    assert len(chats) == 1
    agent, prompt, _ = chats[0]
    assert agent.name == "StepHelper"
    assert _tool_names(agent.tools) == ["shout"]
    assert "Assist with oceans" in prompt


# ---------------------------------------------------------------------------
# Review hardening: relative include in templates run, duplicate agents, unknown context
# ---------------------------------------------------------------------------


def test_templates_run_resolves_relative_include_step(folder, chats, capsys):
    """templates run sets _workflow_file so relative include: resolves against template dir."""
    (folder / "TEMPLATE.yaml").write_text(
        'name: demo\nversion: "1.0.0"\nworkflow: workflow.yaml\n'
    )
    (folder / "workflow.yaml").write_text(
        "name: Parent Flow\n"
        "steps:\n"
        "  - include: ./sub\n"
    )
    sub = folder / "sub"
    sub.mkdir()
    (sub / "agents.yaml").write_text(
        "name: Included Sub\n"
        "agents:\n"
        "  helper:\n"
        "    name: IncludedHelper\n"
        "    role: Helper\n"
        "steps:\n"
        "  - agent: helper\n"
        '    action: "Handle {{input}}"\n'
    )

    # Note: cwd is tmp_path (parent of folder), NOT folder itself.
    rc = TemplatesHandler().cmd_run([str(folder), "--input", "widgets"])
    out = capsys.readouterr().out

    assert rc == 0, out
    assert len(chats) == 1
    agent, prompt, _ = chats[0]
    assert agent.name == "IncludedHelper"
    assert "Handle widgets" in prompt


@pytest.mark.parametrize("field", ["context", "depends_on"])
def test_unknown_task_in_context_or_depends_on_raises_value_error(folder, chats, capsys, field):
    (folder / "agents.yaml").write_text(
        'metadata: {name: demo, version: "1.0.0"}\n'
        "agents:\n"
        "  - {name: writer, role: Writer}\n"
        "tasks:\n"
        "  - {name: draft, agent: writer, description: Write}\n"
        f"  - {{name: review, agent: writer, description: Review, {field}: [missing_task]}}\n"
    )

    with pytest.raises(ValueError, match="missing_task"):
        core._build_agents_team(
            {
                "agents": [{"name": "writer", "role": "Writer"}],
                "tasks": [
                    {"name": "draft", "agent": "writer", "description": "Write"},
                    {
                        "name": "review",
                        "agent": "writer",
                        "description": "Review",
                        field: ["missing_task"],
                    },
                ],
            },
            {},
            agent_output=lambda _: "silent",
        )

    res = recipe.run(str(folder))
    assert not res.ok
    assert "missing_task" in (res.error or "")
    assert chats == []

    rc = TemplatesHandler().cmd_run([str(folder)])
    assert rc == 1
    assert "missing_task" in capsys.readouterr().out
    assert chats == []
