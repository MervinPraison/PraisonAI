"""Offline check of examples/release_brief through Python, the YAML loader and its CLI."""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import wraps
from pathlib import Path

import pytest

pytest.importorskip("praisonaiagents")

EXAMPLE_DIR = Path(__file__).resolve().parents[4] / "examples" / "release_brief"
if not EXAMPLE_DIR.is_dir():
    pytest.skip("examples/release_brief is not in this checkout", allow_module_level=True)


@pytest.fixture(scope="module")
def example():
    name = "release_brief_example"
    spec = importlib.util.spec_from_file_location(name, EXAMPLE_DIR / "release_brief.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.modules.pop(name, None)


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "user"))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.chdir(tmp_path)
    dest = tmp_path / "project"
    shutil.copytree(EXAMPLE_DIR, dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    return dest


def _edit_strategy(project, **changes):
    path = project / "sources" / "strategy.json"
    data = json.loads(path.read_text())
    for key, value in changes.items():
        if value is None:
            data.pop(key, None)
        else:
            data[key] = value
    path.write_text(json.dumps(data))


def test_python_agent_follows_owner_change_in_one_conversation(example, project):
    model = example.offline_model()
    agent = example.build_python_agent(project, model)

    reply, result = example.run_job(agent, project)
    assert result.passed, result.problems
    brief = example.parse_brief(reply)
    assert brief == {
        "product_sku": "LUM-100",
        "product_name": "Lumen Desk Lamp",
        "playbook": "soft-launch",
        "owner": "Avery Chen",
        "release_date": "2026-12-01",
        "source_revision": "2026-11-02",
        "missing_facts": [],
    }
    first = model.requests[0]
    assert "release-brief" in first.system_prompt
    assert "source_revision" not in first.system_prompt
    assert first.tool_names == ("read_project_source",)
    assert any("source_revision" in str(item["content"]) for item in model.requests[1].tool_results)

    _edit_strategy(project, owner="Jordan Patel", revision="2026-11-09")
    model.extend(example.job_script())
    reply, result = example.run_job(agent, project)
    assert result.passed, result.problems
    brief = example.parse_brief(reply)
    assert (brief["owner"], brief["source_revision"]) == ("Jordan Patel", "2026-11-09")


def test_yaml_loader_builds_the_agent_with_skill_and_scoped_tool(example, project):
    pytest.importorskip("litellm")
    pytest.importorskip("yaml")
    model = example.offline_model()
    agent = example.build_yaml_agent(project, model)

    assert agent.role == "Release Writer"
    reply, result = example.run_job(agent, project)
    assert result.passed, result.problems
    assert example.parse_brief(reply)["product_name"] == "Lumen Desk Lamp"
    assert "release-brief" in model.requests[0].system_prompt
    assert model.requests[0].tool_names == ("read_project_source",)


@pytest.mark.parametrize("via", ["yaml", "python"])
def test_cli_passes_then_fails_when_a_fact_is_missing(project, via):
    if via == "yaml":
        pytest.importorskip("litellm")
        pytest.importorskip("yaml")
    root = EXAMPLE_DIR.parents[1]
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            str(root / "src" / package)
            for package in ("praisonai", "praisonai-code", "praisonai-agents")
        ),
    }
    cmd = [sys.executable, str(project / "release_brief.py"), "--via", via]
    success = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=60)
    assert success.returncode == 0, success.stderr
    assert "CHECK PASSED" in success.stdout

    _edit_strategy(project, release_date=None)
    failure = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=60)
    assert failure.returncode == 1, failure.stderr
    out = failure.stdout
    assert "CHECK FAILED" in out
    assert "sources are missing release_date" in out
    assert "brief does not flag" not in out  # the brief named the gap itself
    assert '"release_date"' in out.split('"missing_facts"', 1)[1]


def test_praisonai_run_uses_release_brief_yaml(example, project, monkeypatch):
    pytest.importorskip("litellm")
    pytest.importorskip("yaml")

    from typer.testing import CliRunner
    from praisonaiagents import Agent
    from praisonaiagents.model_harness import no_model_requests
    from praisonai_code.cli.commands.run import app
    from praisonai_code.tool_resolver import ToolResolver, scoped_resolver
    from praisonai.tool_registry import ToolRegistry

    monkeypatch.chdir(project)
    monkeypatch.setenv("PRAISONAI_DISABLE_SKILL_TOOLS", "1")
    model = example.offline_model()
    initialize = Agent.__init__

    @wraps(initialize)
    def use_scripted_model(self, *args, **kwargs):
        kwargs.pop("llm", None)
        kwargs["model"] = model
        initialize(self, *args, **kwargs)

    monkeypatch.setattr(Agent, "__init__", use_scripted_model)
    registry = ToolRegistry()
    registry.register_function("read_project_source", example.make_source_reader(project))

    with scoped_resolver(ToolResolver(registry=registry)), no_model_requests():
        result = CliRunner().invoke(app, ["--no-save", "--no-checkpoint", "--output", "json", "agents.yaml"])

    assert result.exit_code == 0, (result.output, result.exception)
    assert "release-brief" in model.requests[0].system_prompt
    assert model.requests[0].tool_names == ("read_project_source",)
    outcome = json.loads(result.stdout.strip().splitlines()[-1])
    assert outcome["status"] == "ok"
    assert example.check_brief(outcome["result"], project).passed


def test_stale_brief_fails_the_check_after_the_owner_changes(example, project):
    model = example.offline_model()
    reply, result = example.run_job(example.build_python_agent(project, model), project)
    assert result.passed

    _edit_strategy(project, owner="Jordan Patel", revision="2026-11-09")
    stale = example.check_brief(reply, project)
    assert not stale.passed
    assert any(p.startswith("owner is 'Avery Chen'") for p in stale.problems)
    assert not example.check_brief("no brief here", project).passed


def test_reader_only_offers_the_two_sources_and_playbook(example, project):
    read = example.make_source_reader(project)
    assert json.loads(read("strategy.json"))["data"]["owner"] == "Avery Chen"
    assert "missing_facts" in json.loads(read("release-brief"))["data"]
    assert "error" in json.loads(read("../agents.yaml"))
    assert "error" in json.loads(read(str(project / "agents.yaml")))


def test_concurrent_agents_keep_project_reads_separate(example, project, tmp_path):
    other = tmp_path / "other"
    shutil.copytree(project, other)
    projects = (project, other)
    models = [example.offline_model() for _ in projects]
    agents = []
    for index, (directory, model) in enumerate(zip(projects, models)):
        (directory / "AGENTS.md").write_text(f"Project rules marker {index}", encoding="utf-8")
        skill = directory / example.TEMPLATE
        skill.write_text(skill.read_text(encoding="utf-8").replace(
            "Write a release brief from", f"Project playbook marker {index}. Write a release brief from",
        ), encoding="utf-8")
        agents.append(example.build_python_agent(directory, model))

    with ThreadPoolExecutor(max_workers=2) as pool:
        runs = [pool.submit(example.run_job, agent, directory) for agent, directory in zip(agents, projects)]
        assert all(run.result(timeout=15)[1].passed for run in runs)
    for index, model in enumerate(models):
        prompt = model.requests[0].system_prompt
        assert f"Project rules marker {index}" in prompt
        assert f"Project playbook marker {index}" in prompt
        assert f"Project rules marker {1 - index}" not in prompt
        assert f"Project playbook marker {1 - index}" not in prompt


def test_checker_rejects_an_incorrect_missing_facts_report(example, project):
    reply, result = example.run_job(example.build_python_agent(project, example.offline_model()), project)
    assert result.passed
    brief = example.parse_brief(reply)
    brief["missing_facts"] = ["owner"]
    assert not example.check_brief(json.dumps(brief), project).passed
