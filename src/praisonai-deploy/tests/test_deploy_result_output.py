"""What compose up, compose down, create and helm print for a result."""
import io
import json
from argparse import Namespace

import pytest
from rich.console import Console

from praisonai_deploy.cli.features import deploy as deploy_mod
from praisonai_deploy.models import DeployResult

COMMANDS = {
    "compose_up": ("praisonai_deploy.compose.compose_up", {"file": "agents.yaml"}),
    "compose_down": ("praisonai_deploy.compose.compose_down", {"file": "agents.yaml"}),
    "create": ("praisonai_deploy.starters.create_from_template", {"template": "demo"}),
    "helm": ("praisonai_deploy.helm.helm_upgrade_install", {"chart": "gateway"}),
}
NEXT_STEPS = """\
A demo project

Next steps:
  1. cd into the project directory
  2. Set OPENAI_API_KEY (and other secrets)
  3. praisonai deploy compose up  OR  praisonai deploy run
"""
TEMPLATES = "Available templates: fly, render\n"


@pytest.fixture
def run(monkeypatch, capsys):
    def _run(command, outcome, as_json=False):
        """(printed text, exit code or None) of one command whose work gives ``outcome``."""
        target, options = COMMANDS[command]

        def work(*args, **kwargs):
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        monkeypatch.setattr(target, work)
        monkeypatch.setattr("praisonai_deploy.starters.list_templates",
                            lambda: [{"name": "fly"}, {"name": "render"}])
        console = Console(file=io.StringIO(), width=200)
        monkeypatch.setattr(deploy_mod, "console", console)
        code = None
        try:
            getattr(deploy_mod.DeployHandler(), f"handle_{command}")(
                Namespace(json=as_json, **options))
        except SystemExit as exc:
            code = exc.code
        return console.file.getvalue() + capsys.readouterr().out, code

    return _run


@pytest.mark.parametrize("command,extra", [
    ("compose_up", "🔗 URL: http://localhost:8005\n"), ("compose_down", ""),
    ("create", NEXT_STEPS), ("helm", "")])
def test_success_text(run, command, extra):
    result = DeployResult(
        success=True, message="Done", metadata={"description": "A demo project"},
        url="http://localhost:8005" if command == "compose_up" else None)
    assert run(command, result) == ("✅ Done\n" + extra, None)


@pytest.mark.parametrize("command", COMMANDS)
def test_failure_text(run, command):
    result = DeployResult(success=False, message="Failed", error="no docker")
    extra = TEMPLATES if command == "create" else ""
    assert run(command, result) == ("❌ Failed\nno docker\n" + extra, 1)
    assert run(command, DeployResult(success=False, message="Failed")) == ("❌ Failed\n", 1)


@pytest.mark.parametrize("command", COMMANDS)
@pytest.mark.parametrize("success", [True, False])
def test_json_is_the_whole_result_and_does_not_set_the_exit_code(run, command, success):
    result = DeployResult(success=success, message="Said", error="why", metadata={"a": 1})
    text, code = run(command, result, as_json=True)
    assert json.loads(text) == result.model_dump()
    assert code is None


@pytest.mark.parametrize("command", COMMANDS)
def test_unexpected_error(run, command):
    assert run(command, RuntimeError("boom")) == ("❌ boom\n", 1)
    text, code = run(command, RuntimeError("boom"), as_json=True)
    assert json.loads(text) == {"success": False, "error": "boom"} and code == 1
