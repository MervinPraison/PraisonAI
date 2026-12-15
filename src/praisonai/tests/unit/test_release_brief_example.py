"""Offline check of examples/release_brief through Python, the YAML loader and its CLI."""

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest

pytest.importorskip("praisonaiagents")
pytest.importorskip("litellm")
pytest.importorskip("yaml")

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
    assert "missing_facts" in first.last_user_message  # skill template reached the model
    assert "read_project_source" in first.tool_names

    _edit_strategy(project, owner="Jordan Patel", revision="2026-11-09")
    model.extend(example.job_script())
    reply, result = example.run_job(agent, project)
    assert result.passed, result.problems
    brief = example.parse_brief(reply)
    assert (brief["owner"], brief["source_revision"]) == ("Jordan Patel", "2026-11-09")


def test_yaml_loader_builds_the_agent_with_skill_and_scoped_tool(example, project):
    model = example.offline_model()
    agent = example.build_yaml_agent(project, model)

    assert agent.role == "Release Writer"
    reply, result = example.run_job(agent, project)
    assert result.passed, result.problems
    assert example.parse_brief(reply)["product_name"] == "Lumen Desk Lamp"
    assert "missing_facts" in model.requests[0].last_user_message


@pytest.mark.parametrize("via", ["yaml", "python"])
def test_cli_passes_then_fails_when_a_fact_is_missing(example, project, capsys, via):
    assert example.main(["--project", str(project), "--via", via]) == 0
    assert "CHECK PASSED" in capsys.readouterr().out

    _edit_strategy(project, release_date=None)
    assert example.main(["--project", str(project), "--via", via]) == 1
    out = capsys.readouterr().out
    assert "CHECK FAILED" in out
    assert "sources are missing release_date" in out
    assert "brief does not flag" not in out  # the brief named the gap itself
    assert '"release_date"' in out.split('"missing_facts"', 1)[1]


def test_stale_brief_fails_the_check_after_the_owner_changes(example, project):
    model = example.offline_model()
    reply, result = example.run_job(example.build_python_agent(project, model), project)
    assert result.passed

    _edit_strategy(project, owner="Jordan Patel", revision="2026-11-09")
    stale = example.check_brief(reply, project)
    assert not stale.passed
    assert any(p.startswith("owner is 'Avery Chen'") for p in stale.problems)
    assert not example.check_brief("no brief here", project).passed


def test_source_reader_is_limited_to_the_sources_folder(example, project):
    read = example.make_source_reader(project)
    assert json.loads(read("strategy.json"))["data"]["owner"] == "Avery Chen"
    assert "error" in json.loads(read("../agents.yaml"))
    assert "error" in json.loads(read(str(project / "agents.yaml")))
