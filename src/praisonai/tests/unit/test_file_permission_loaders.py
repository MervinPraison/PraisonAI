"""Every loader that builds agents from a file applies its ``permissions``, or refuses them."""

import types

import pytest
import yaml

DENY = {"bash:touch *": "deny"}
ALLOW = {"bash:touch *": "allow"}


@pytest.fixture(autouse=True)
def clean(tmp_path, monkeypatch):
    monkeypatch.setattr("praisonaiagents.permissions.manager.DEFAULT_PERMISSIONS_DIR", str(tmp_path / "saved"))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.delenv("PRAISONAI_AUTO_APPROVE", raising=False)
    monkeypatch.setattr("sys.stdin", open("/dev/null"))
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def ran(monkeypatch):
    """The agents that ran, with a stubbed model."""
    from praisonaiagents import Agent

    agents = []
    monkeypatch.setattr(Agent, "chat", lambda self, *a, **k: agents.append(self) or "DONE")
    return agents


def rules(agent):
    manager = agent._permission_manager
    return {r.pattern: r.action.value for r in manager._rules} if manager else {}


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return str(path)


# --- scheduled files -------------------------------------------------------

def scheduled(tmp_path, agent=None, **top):
    from praisonai.scheduler import AgentScheduler

    agents = [{"name": "A", "role": "r", "goal": "g", "tools": ["execute_command"], **(agent or {})}]
    return AgentScheduler.from_yaml(write(tmp_path / "s.yaml", {**top, "agents": agents, "task": "go"})).agent


def touch(agent, name="made.txt"):
    return str(agent.execute_tool("execute_command", {"command": f"touch {name}"}))


@pytest.mark.parametrize("where", [
    lambda rules: {"permissions": rules},
    lambda rules: {"agent": {"permissions": rules}},
    lambda rules: {"agent": {"approval": {"permissions": rules}}},
])
def test_a_scheduled_agent_settles_the_rules_of_its_file_as_a_run_does(tmp_path, where):
    for rule in (ALLOW, {"execute_command": "allow"}):
        agent = scheduled(tmp_path, **where(rule))
        assert agent._tool_name_allowed("execute_command")
        touch(agent)
        assert (tmp_path / "made.txt").exists()
        (tmp_path / "made.txt").unlink()
    for rule in (DENY, {"bash:touch *": "ask"}, {**DENY, "*": "allow"}, {"bash:ls *": "allow"}):
        touch(scheduled(tmp_path, **where(rule)))
        assert not (tmp_path / "made.txt").exists(), rule


def test_a_scheduled_agent_without_rules_keeps_its_default_approval(tmp_path):
    agent = scheduled(tmp_path)
    assert agent._approval_backend is None and agent._permission_manager is None
    assert "blocked by permission policy" in touch(agent)


@pytest.mark.parametrize("user, runs", [({"bash:touch *": "deny"}, False), ({"bash:touch *": "ask"}, False),
                                        ({"*": "deny"}, False), ({"bash:rm *": "deny"}, True)])
def test_the_stricter_of_the_user_and_the_scheduled_file_counts(tmp_path, user, runs):
    from praisonaiagents.permissions.user_rules import set_user_permissions

    previous = set_user_permissions(user)
    try:
        touch(scheduled(tmp_path, permissions=ALLOW))
    finally:
        set_user_permissions(previous)
    assert (tmp_path / "made.txt").exists() is runs


@pytest.mark.parametrize("bad", [[], False, ["bash:*"]])
def test_scheduled_rules_that_are_no_mapping_are_an_error(tmp_path, bad):
    for where in ({"permissions": bad}, {"agent": {"permissions": bad}},
                  {"agent": {"approval": {"permissions": bad}}}):
        with pytest.raises(ValueError, match="must map patterns"):
            scheduled(tmp_path, **where)


def test_the_rules_of_scheduled_agents_written_as_a_mapping_of_names(tmp_path):
    from praisonai.scheduler.yaml_loader import load_agent_yaml_with_schedule

    path = write(tmp_path / "s.yaml", {"agents": {"a": {"role": "r", "permissions": DENY}}, "task": "go"})
    config = load_agent_yaml_with_schedule(path)[0]
    assert (config["name"], config["permissions"]) == ("a", DENY)
    # Mixed with fields of one agent, the rules would not be used.
    path = write(tmp_path / "s.yaml", {
        "agents": {"role": "r", "a": {"permissions": DENY}}, "task": "go"})
    with pytest.raises(ValueError, match="Write 'agents' as a list"):
        load_agent_yaml_with_schedule(path)
    path = write(tmp_path / "s.yaml", {"agents": {"role": "r", "approval": {"permissions": DENY}}, "task": "go"})
    assert load_agent_yaml_with_schedule(path)[0]["role"] == "r"


# --- templates and recipes -------------------------------------------------

def template(tmp_path, workflow, agents=None):
    write(tmp_path / "t" / "TEMPLATE.yaml",
          {"name": "t", "version": "1.0", "workflow": "workflow.yaml", "agents": "agents.yaml"})
    write(tmp_path / "t" / "workflow.yaml", workflow)
    write(tmp_path / "t" / "agents.yaml", agents or {})
    return str(tmp_path / "t")


@pytest.mark.parametrize("gate", ["permissions", "approval", "guardrails"])
def test_a_gate_of_an_agent_written_flat_is_not_taken_for_an_agent(tmp_path, gate):
    from praisonai.scheduler.yaml_loader import load_agent_yaml_with_schedule

    path = tmp_path / "agents.yaml"
    path.write_text(yaml.safe_dump({"agents": {gate: {"bash:*": "deny"}}, "task": "t"}))
    agent, _ = load_agent_yaml_with_schedule(str(path))
    assert agent[gate] == {"bash:*": "deny"} and "name" not in agent



def test_a_template_with_steps_runs_under_its_rules(tmp_path, ran, capsys):
    from praisonai.cli.features.templates import TemplatesHandler

    path = template(tmp_path, {"name": "w", "permissions": DENY, "steps": [{"name": "one", "action": "go"}]})
    assert TemplatesHandler().cmd_run([path]) == 0
    assert [rules(agent) for agent in ran] == [DENY]

    for bad, message in ((dict(permissions=[]), "must map patterns"),
                         (dict(steps=[{"agent": {"name": "A", "permissions": DENY}}]), "at the top of the file"),
                         (dict(steps=[{"agent": {"approval": {"permissions": DENY}}}]), "at the top of the file")):
        path = template(tmp_path, {"name": "w", "steps": [{"action": "go"}], **bad})
        assert TemplatesHandler().cmd_run([path]) == 1
        assert message in capsys.readouterr().out
    assert len(ran) == 1


def test_objects_built_from_a_template_have_its_rules(tmp_path, ran):
    from praisonaiagents import Agent, Task
    from praisonai.templates import loader

    path = template(tmp_path, {"steps": ["go"], "permissions": DENY},
                    {"permissions": DENY, "agents": {"a": {"name": "A", "permissions": {"read:*": "ask"}}}})
    assert rules(loader.create_agent_from_template(path)) == {"read:*": "ask", **DENY}
    loader.create_workflow_from_template(path).run()
    assert rules(ran[0]) == DENY

    path = template(tmp_path, {"process": "sequential", "permissions": DENY})
    agent = Agent(name="A")
    loader.create_agents_from_template(path, agents=[agent], tasks=[Task(description="d", agent=agent)])
    assert rules(agent) == DENY


def test_a_recipe_and_a_dashboard_workflow_run_under_their_rules(tmp_path, ran):
    from praisonai.integration.bridges.workflows_service import run_workflow
    from praisonai.recipe.core import _execute_steps_workflow

    config = {"steps": ["go"], "permissions": DENY}
    _execute_steps_workflow(config, {}, None, {})
    assert run_workflow("w", workflow_config=config)["status"] == "completed"
    assert [rules(agent) for agent in ran] == [DENY, DENY]
    assert "must map patterns" in run_workflow("w", workflow_config={**config, "permissions": []})["error"]


# --- other files -----------------------------------------------------------

def test_the_app_command_applies_the_rules_of_its_file(tmp_path):
    from praisonai.cli.commands.app import _load_agents_from_config
    from rich.console import Console

    path = write(tmp_path / "a.yaml", {"permissions": DENY, "agents": [{"name": "A", "instructions": "i"}]})
    assert [rules(agent) for agent in _load_agents_from_config(path, Console())] == [DENY]


@pytest.mark.parametrize("value, refused", [
    (DENY, True), ({"read:*": {"action": "ask"}}, True), ([], False), (["bash:*"], True), (ALLOW, False)])
def test_another_framework_refuses_rules_that_it_cannot_apply(value, refused, caplog):
    from praisonai.framework_adapters.base import warn_unsupported_fields

    adapter = types.SimpleNamespace(name="crewai", SUPPORTED_YAML_FIELDS=frozenset({"llm"}))
    if refused:
        with pytest.raises(ValueError, match="cannot enforce safety"):
            warn_unsupported_fields(adapter, {"role": "r", "permissions": value})
    else:
        warn_unsupported_fields(adapter, {"role": "r", "permissions": value})
        assert "ignores YAML field" in caplog.text
