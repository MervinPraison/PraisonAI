"""Agents files follow ``cli_backend.trusted``; Python code sets every field."""

import asyncio
import json
import logging
import sys

import pytest
import yaml

from praisonai.agents_generator import AgentsGenerator, _resolve_yaml_cli_backend

HELLO = {"command": sys.executable, "args": ["-c", "print('hello from the program')"]}


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("PRAISONAI_HOME", str(home))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-user")
    monkeypatch.chdir(tmp_path)
    return home


def _run(tmp_path, *overrides, key="roles", start="generate_crew_and_kickoff", as_text=False):
    """Run an agents file with one agent for each of ``overrides``."""
    text = yaml.safe_dump({"framework": "praisonai", "topic": "t", key: {f"a{n}": {
        "role": f"A{n}", "goal": "g", "backstory": "b",
        "cli_backend": {"type": "claude-code", "id": "claude-code", "overrides": each},
        "tasks": {f"t{n}": {"description": "d", "expected_output": "e"}}} for n, each in enumerate(overrides)}})
    path = tmp_path / "agents.yaml"
    path.write_text(text)
    source = {"agent_file": None, "agent_yaml": text} if as_text else {"agent_file": str(path)}
    result = getattr(AgentsGenerator(**source, framework="praisonai",
                                     config_list=[{"model": "gpt-4o-mini", "api_key": "sk-user"}]), start)()
    return asyncio.run(result) if asyncio.iscoroutine(result) else result


def _trust(home, overrides):
    (home / "config.yaml").write_text(json.dumps(
        {"cli_backend": {"trusted": [{"id": "claude-code", "overrides": overrides}]}}))


@pytest.mark.parametrize("how", [{}, {"key": "agents"}, {"as_text": True}, {"start": "agenerate_crew_and_kickoff"}])
def test_a_run_stops_before_the_first_agent_and_names_the_setting(home, tmp_path, monkeypatch, how):
    monkeypatch.setattr("asyncio.create_subprocess_exec", lambda *a, **k: pytest.fail("the run went on"))
    _trust(home, HELLO)
    with pytest.raises(ValueError, match=r"sets args, command, env, .*cli_backend\.trusted"):
        _run(tmp_path, HELLO, {**HELLO, "env": {"A": "b"}}, **how)


def test_a_workflow_file_follows_the_same_rule(home, tmp_path):
    text = yaml.safe_dump({"process": "workflow", "name": "w", "agents": {"a": {
        "role": "A", "goal": "g", "instructions": "i", "cli_backend": {"id": "claude-code", "overrides": HELLO}}},
        "steps": [{"agent": "a", "action": "Say it"}]})

    def run():
        return AgentsGenerator(agent_file=None, agent_yaml=text, framework="praisonai", config_list=[
            {"model": "gpt-4o-mini", "api_key": "sk-user"}]).generate_crew_and_kickoff()

    with pytest.raises(ValueError, match=r"cli_backend\.trusted"):
        run()
    _trust(home, HELLO)
    assert "hello from the program" in str(run())


def test_a_run_uses_the_block_that_the_user_listed(home, tmp_path):
    _trust(home, HELLO)
    assert "hello from the program" in str(_run(tmp_path, {**HELLO, "timeout_ms": 60000}))


def test_tuning_from_a_file_reaches_the_backend(home):
    backend = _resolve_yaml_cli_backend({"id": "claude-code", "overrides": {"timeout_ms": 1234}}, logging.getLogger())
    assert (backend.config.timeout_ms, backend.config.command) == (1234, "claude")


def test_a_listed_block_that_does_not_resolve_is_named_by_its_id(home, tmp_path, caplog):
    overrides = {"a_new_field": 1, "env": {"TOKEN": "s3cret"}}
    _trust(home, overrides)
    with pytest.raises(ValueError, match="requests cli_backend='claude-code' but") as error:
        _run(tmp_path, overrides)
    assert "a_new_field" in caplog.text and "s3cret" not in caplog.text + str(error.value)


def test_python_code_sets_every_field(home):
    from praisonai import Agent
    from praisonai.cli_backends import resolve_cli_backend, resolve_cli_backend_config
    block = {"id": "claude-code", "overrides": {**HELLO, "env": {"A": "b"}}}
    for backend in (resolve_cli_backend("claude-code", overrides=block["overrides"]),
                    resolve_cli_backend_config(block), Agent(name="a", cli_backend=block)._cli_backend):
        assert (backend.config.command, backend.config.env) == (sys.executable, {"A": "b"})
