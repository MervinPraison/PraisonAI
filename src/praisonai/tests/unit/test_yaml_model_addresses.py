"""Agents, workflow, recipe and template files follow ``llm.trusted_hosts``."""

import json

import pytest
import yaml

from praisonai._approval_spec import workflow_with_permissions
from praisonai.agents_generator import AgentsGenerator
from praisonai.framework_adapters.base import BaseFrameworkAdapter

URL = "https://models.example/v1"


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-user")
    (tmp_path / "home").mkdir()
    for name in ("chat", "achat"):  # a run that goes on ends here, without a request
        monkeypatch.setattr(f"praisonaiagents.Agent.{name}", lambda *a, **k: pytest.fail("the model was asked"))
    return tmp_path / "home"


def _generator(tmp_path, llm, as_file=True, **top):
    text = yaml.safe_dump({"topic": "t", "roles": {"a": {
        "role": "A", "goal": "g", "backstory": "b", "llm": llm,
        "tasks": {"t": {"description": "d", "expected_output": "e"}}}}, **top})
    path = tmp_path / "agents.yaml"
    path.write_text(text)
    source = {"agent_file": str(path)} if as_file else {"agent_file": None, "agent_yaml": text}
    return AgentsGenerator(framework=top.get("framework", "praisonai"),
                           config_list=[{"model": "gpt-4o-mini", "api_key": "sk-user"}], **source)


@pytest.mark.parametrize("framework", ["praisonai", "crewai", "autogen"])
@pytest.mark.parametrize("as_file", [True, False])
def test_run_stops_before_any_framework_starts(home, tmp_path, framework, as_file):
    generator = _generator(tmp_path, {"model": "m", "base_url": URL}, as_file, framework=framework)
    with pytest.raises(ValueError, match=r"roles\.a\.llm\.base_url.*trusted_hosts"):
        generator.generate_crew_and_kickoff()


@pytest.mark.parametrize("name", ["manager_llm", "planning_llm", "embedder"])
def test_top_level_blocks_are_read(home, tmp_path, name):
    generator = _generator(tmp_path, "gpt-4o-mini", **{name: {"config": {"api_base": URL}}})
    with pytest.raises(ValueError, match="trusted_hosts"):
        generator._load_config()


def test_workflow_and_build_route(home, tmp_path):
    generator = _generator(tmp_path, {"model": "m", "base_url": URL}, process="workflow")
    for route in (generator.generate_crew_and_kickoff, generator.build_agents):
        with pytest.raises(ValueError, match="trusted_hosts"):
            route()


def test_listed_host_gets_the_users_key(home, tmp_path):
    (home / "config.yaml").write_text(json.dumps({"llm": {"trusted_hosts": ["models.example"]}}))
    llm = {"model": "m", "base_url": URL}
    generator = _generator(tmp_path, llm)
    assert generator._load_config()["roles"]["a"]["llm"] == llm
    assert BaseFrameworkAdapter()._llm_settings(llm, generator.config_list) == ("m", URL, "sk-user")


@pytest.mark.parametrize("llm", [
    {"model": "m", "base_url": URL, "api_key": "sk-file"},
    {"model": "m", "base_url": "http://localhost:8000/v1"},
    "gpt-4o-mini",
])
def test_own_key_and_local_server_need_no_setting(home, tmp_path, llm):
    assert _generator(tmp_path, llm)._load_config()["roles"]["a"]["llm"] == llm


def test_recipe_steps_follow_the_rule(home):
    steps = [{"name": "s", "action": "x", "agent_config": {"llm": {"model": "m", "base_url": URL}}}]
    with pytest.raises(ValueError, match="trusted_hosts"):
        workflow_with_permissions(name="w", steps=steps)


def _recipe_team(config, path):
    from praisonai.recipe.core import _execute_praisonai_workflow
    _execute_praisonai_workflow({**config, "tasks": [{"name": "t", "description": "d", "agent": "A"}]}, {}, None, {})


def _schedule(config, path):
    from praisonai.scheduler.yaml_loader import create_agent_from_config, load_agent_yaml_with_schedule
    create_agent_from_config(load_agent_yaml_with_schedule(str(path))[0])


def _serve(config, path):
    from praisonai_code.cli.commands.serve import _load_gateway_agents
    _load_gateway_agents(str(path), None)


def _job_step(config, path):
    from praisonai_code.cli.features.job_workflow import JobWorkflowExecutor
    step = {"agent": config["agents"][0]}
    raise ValueError(JobWorkflowExecutor({"steps": [step]}, str(path))._exec_agent_step(step["agent"], step, {})["error"])


def _workflow_service(config, path):
    from praisonai.integration.bridges.workflows_service import run_workflow
    record = run_workflow("w", workflow_config={"model": config["agents"][0]["llm"], "steps": ["say hi"]})
    assert record["status"] == "failed"
    raise ValueError(record["error"])


@pytest.mark.parametrize("read", [_recipe_team, _schedule, _serve, _job_step, _workflow_service])
def test_other_readers_follow_the_rule(home, tmp_path, read):
    llm = {"model": "m", "base_url": URL}
    config = {"task": "go", "agents": [{"name": "A", "role": "R", "goal": "g", "instructions": "i", "llm": llm, "model": llm}]}
    path = tmp_path / "file.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match=r"base_url: .*llm\.trusted_hosts"):
        read(config, path)


def test_team_template_follows_the_rule(home, tmp_path):
    from praisonai.templates.loader import create_agents_from_template
    from praisonaiagents import Agent, Task

    (tmp_path / "TEMPLATE.yaml").write_text("name: t\nversion: 1.0.0\nworkflow: workflow.yaml\n")
    (tmp_path / "workflow.yaml").write_text(yaml.safe_dump(
        {"process": "hierarchical", "manager_llm": {"model": "m", "base_url": URL}}))
    agent = Agent(name="a", instructions="i", llm="m")
    with pytest.raises(ValueError, match="manager_llm.base_url.*trusted_hosts"):
        create_agents_from_template(str(tmp_path), agents=[agent], tasks=[Task(description="d", agent=agent)])


@pytest.mark.parametrize("kind", ["job", "hybrid"])
def test_job_file_is_checked_before_its_first_step(home, tmp_path, monkeypatch, capsys, kind):
    from praisonai.cli.features.workflow import WorkflowHandler

    monkeypatch.setenv("PRAISONAI_ALLOW_JOB_WORKFLOWS", "true")
    path = tmp_path / "job.yaml"
    first = {"python": "first.py", "env": {"APP_BASE_URL": URL}}
    (tmp_path / "first.py").write_text("open('ran', 'w').close()")
    path.write_text(yaml.safe_dump({"type": kind, "name": "w", "steps": [
        first, {"agent": {"name": "A", "model": {"model": "m", "base_url": URL}}}]}))
    assert WorkflowHandler().action_run([str(path)]) is None
    assert "llm.trusted_hosts" in capsys.readouterr().out.replace("\n", "")
    assert not (tmp_path / "ran").exists()
    path.write_text(yaml.safe_dump({"type": kind, "name": "w", "steps": [first]}))
    assert WorkflowHandler().action_run([str(path)])["ok"] is True
    assert (tmp_path / "ran").exists()
